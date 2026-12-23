"""End-to-end checks on CartPole: training, checkpoint restore (optimizer state), export.

They start Ray and train for real (about a minute in total); the learner uses the GPU when there is one,
which is where restoring the optimizer state used to crash (see patches/).
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import ray
import ray.cloudpickle
import torch
from ray.rllib.algorithms.callbacks import DefaultCallbacks

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.environments.register_environments import register_environments
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import (
    build_algorithm_configuration,
    report_checkpoint_score,
)
from maxalaar_reinforcement_learning.training.run_training import create_training_version, start_training
from maxalaar_reinforcement_learning.utilities.initialize_ray import initialize_ray
from maxalaar_reinforcement_learning.utilities.machine import machine_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GPUS = 1 if torch.cuda.is_available() else 0

# Small and fast settings, written into the configuration files of the script test too. As in real trainings, the
# learner and the environment runner are separate Ray actors (the learner on the GPU). The architecture is
# one of this package.
SMALL_SETTINGS = f"""
from maxalaar_reinforcement_learning.architectures.dense_ppo import DensePPO
configuration.reinforcement_learning_configuration.architecture = DensePPO
configuration.reinforcement_learning_configuration.architecture_configuration = {{'configuration_hidden_layers': [32, 32]}}
configuration.reinforcement_learning_configuration.number_environment_runners = 1
configuration.reinforcement_learning_configuration.number_learners = 1
configuration.reinforcement_learning_configuration.number_gpus_per_learner = {GPUS}
configuration.reinforcement_learning_configuration.train_batch_size = 400
configuration.reinforcement_learning_configuration.minibatch_size = 100
configuration.reinforcement_learning_configuration.number_epochs = 1
configuration.reinforcement_learning_configuration.evaluation_interval = 1
configuration.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
configuration.reinforcement_learning_configuration.evaluation_duration = 2
configuration.reinforcement_learning_configuration.checkpoint_frequency = 1
configuration.reinforcement_learning_configuration.stopping_criterion = {{'training_iteration': 2}}
"""


def small_configuration(name: str) -> ExperimentationConfiguration:
    namespace = {"configuration": ExperimentationConfiguration(experimentation_name=name, environment_name="CartPoleRllib")}
    exec(SMALL_SETTINGS, namespace)
    return namespace["configuration"]


def train_save_restore_train(configuration: ExperimentationConfiguration, checkpoint: Path) -> dict:
    initialize_ray(configuration)
    try:
        register_environments()
        _, algorithm_configuration = build_algorithm_configuration(configuration)
        algorithm = algorithm_configuration.build_algo()
        algorithm.train()
        algorithm.save_to_path(str(checkpoint))
        algorithm.stop()

        restored = algorithm_configuration.build_algo()
        restored.restore_from_path(str(checkpoint))
        result = restored.train()  # steps the restored optimizer: crashed on GPU without the patch
        restored.stop()
        return result
    finally:
        ray.shutdown()


def test_training_resumes_from_a_checkpoint(tmp_path: Path):
    result = train_save_restore_train(small_configuration("restore_test"), tmp_path / "checkpoint")
    assert result["training_iteration"] == 2


# After a restore, the local runner's weights are on the CPU: the module puts its inputs where its weights are
# (its device property), not on a device chosen at setup (inputs on the GPU, weights on the CPU until 2026-12-03).
def test_dense_ppo_resumes_with_evaluation_on_the_local_runner(tmp_path: Path):
    configuration = small_configuration("restore_local_evaluation_test")
    configuration.reinforcement_learning_configuration.evaluation_num_environment_runners = 0
    train_save_restore_train(configuration, tmp_path / "checkpoint")


class FailsOnceAtTheSecondIteration(DefaultCallbacks):
    """Makes the trial fail once, after its second iteration (the marker file of FAILURE_MARKER tells it has)."""

    def on_train_result(self, *, algorithm, result, **kwargs):
        marker = Path(os.environ["FAILURE_MARKER"])
        if result["training_iteration"] == 2 and not marker.exists():
            marker.touch()
            raise RuntimeError("the failure of the test")


def test_a_failed_trial_resumes_from_its_last_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    configuration = small_configuration("failure_test")
    configuration.experimentation_storage_path = tmp_path / "failure_test"
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.callback = FailsOnceAtTheSecondIteration
    reinforcement_learning.maximum_trial_failures = 1
    reinforcement_learning.stopping_criterion = {"training_iteration": 3}
    configuration.ray_environment_variables = {"FAILURE_MARKER": str(tmp_path / "failed")}
    configuration.ray_memory_usage_threshold = 0.9
    # The callback class is defined here: its workers get it by value.
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
    initialize_ray(configuration)
    try:
        assert os.environ["RAY_memory_usage_threshold"] == "0.9"
        register_environments()
        outcome = start_training(configuration, create_training_version(configuration))
    finally:
        ray.shutdown()
        ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])
    assert (tmp_path / "failed").exists(), "the trial did not fail"
    assert outcome.error is None
    assert outcome.last_result["training_iteration"] == 3


def test_the_checkpoint_score_is_reported_at_the_top_level():
    result = {"evaluation": {"env_runners": {"episode_return_mean": 3.0}}}
    report_checkpoint_score("evaluation/env_runners/episode_return_mean", result)
    assert result["evaluation/env_runners/episode_return_mean"] == 3.0
    before_the_first_evaluation = {"env_runners": {}}
    report_checkpoint_score("evaluation/env_runners/episode_return_mean", before_the_first_evaluation)
    assert before_the_first_evaluation == {"env_runners": {}}


# Tune looks the checkpoint score up at the top level of the result, unflattened: without report_checkpoint_score,
# it silently kept the last checkpoints instead of the best ones (2026-12-23).
def test_the_best_checkpoints_are_kept(tmp_path: Path):
    configuration = small_configuration("best_checkpoints_test")
    configuration.experimentation_storage_path = tmp_path / "best_checkpoints_test"
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.number_checkpoint_to_keep = 2
    reinforcement_learning.stopping_criterion = {"training_iteration": 6}
    initialize_ray(configuration)
    try:
        register_environments()
        outcome = start_training(configuration, create_training_version(configuration))
    finally:
        ray.shutdown()
    assert outcome.error is None
    (trial,) = outcome.version_path.glob("PPO_*")
    results = [json.loads(line) for line in (trial / "result.json").read_text().splitlines()]
    scores = [result["evaluation"]["env_runners"]["episode_return_mean"] for result in results]
    # checkpoint_00000k: iteration k + 1. The two best are kept, and the last one too.
    best = sorted(range(len(scores)), key=lambda index: scores[index])[-2:]
    expected = {f"checkpoint_{index:06d}" for index in [*best, len(scores) - 1]}
    assert {path.name for path in trial.glob("checkpoint_*")} == expected


def run_script(name: str, *arguments: str, working_directory: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / name), *arguments],
        cwd=working_directory,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_training_script_then_export(tmp_path: Path):
    # Configuration files define a variable named like the file.
    configuration_file = tmp_path / "script_test.py"
    configuration_file.write_text(
        textwrap.dedent("""
            from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration

            configuration = ExperimentationConfiguration(experimentation_name='script_test', environment_name='CartPoleRllib')
        """)
        + SMALL_SETTINGS
        + "configuration.reinforcement_learning_configuration.export_policies_at_checkpoint = True\n"
        + "script_test = configuration\n"
    )

    training = run_script(
        "train.py",
        "--experimentation_configuration_file",
        str(configuration_file),
        working_directory=tmp_path,
    )
    assert training.returncode == 0, training.stderr[-3000:]
    checkpoints = list((tmp_path / "experiments" / machine_name() / "script_test").rglob("checkpoint_*"))
    assert checkpoints, "the training wrote no checkpoint"
    # Each checkpoint has its policy exported beside it, during the training (export_policies_at_checkpoint).
    unexported = [path for path in checkpoints if not (path / "policies" / "default_policy" / "policy.onnx").is_file()]
    assert not unexported, f"checkpoints without their exported policy: {unexported}"

    # Exported again afterwards, in both formats.
    export = run_script(
        "export_policies.py",
        str(tmp_path / "experiments" / machine_name() / "script_test"),
        "--formats",
        "onnx",
        "ncnn",
        working_directory=tmp_path,
    )
    assert export.returncode == 0, export.stderr[-3000:]
    unexported = [path for path in checkpoints if not (path / "policies" / "default_policy" / "policy.ncnn.param").is_file()]
    assert not unexported, f"checkpoints without their ncnn policy: {unexported}"


@pytest.mark.parametrize("path", sorted((PROJECT_ROOT / "configurations").rglob("*.py")), ids=lambda path: path.stem)
def test_experiment_configurations_load(path: Path):
    from maxalaar_reinforcement_learning.configuration.curriculum_configuration import CurriculumConfiguration
    from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

    assert isinstance(get_configuration_class(str(path)), (ExperimentationConfiguration, CurriculumConfiguration))
