"""Several policies and one critic (configuration.group_critic_architecture): the same advantage whatever the policy of
each member, the minibatches, then trainings of the small game of two teams: a policy for the first agent of each team,
another for the second, both started from a checkpoint of one policy."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import ray
import ray.cloudpickle
import test_league
import torch
import tree
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.postprocessing.episodes import add_one_ts_to_episodes_and_truncate
from test_group_critic import GAMMA, LAMBDA, ValueInObservation, estimated, two_groups_episode
from test_league import FailsOnceAtTheSeventhIteration, TwoTeams, two_teams_configuration

from maxalaar_reinforcement_learning.architectures.dense_ppo import DensePPO
from maxalaar_reinforcement_learning.export.policy_export import export_checkpoint_policies
from maxalaar_reinforcement_learning.group_critic.critic_module import SHARED_CRITIC_MODULE, GroupCriticModule
from maxalaar_reinforcement_learning.group_critic.group_advantage_estimation import GroupAdvantageEstimation
from maxalaar_reinforcement_learning.group_critic.group_critic_table import CRITIC_INDEX_COLUMN, GroupCriticTable
from maxalaar_reinforcement_learning.group_critic.shared_critic_minibatches import SharedCriticMinibatches
from maxalaar_reinforcement_learning.league.league import League
from maxalaar_reinforcement_learning.league.league_environment import policy_weights
from maxalaar_reinforcement_learning.monitoring.curves import common_curves
from maxalaar_reinforcement_learning.neural_network.create_dense_architecture import create_dense_architecture
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import build_algorithm_configuration
from maxalaar_reinforcement_learning.training.run_training import create_training_version, start_training
from maxalaar_reinforcement_learning.utilities.initialize_ray import initialize_ray

POLICIES = {"first", "second"}
OBSERVATION_SPACE = gym.spaces.Box(0.0, 1.0, (1,), np.float32)


def policy_of(agent: str) -> str:
    return "first" if agent.endswith("1") else "second"


# ── The advantages ────────────────────────────────────────────────────────────


def estimated_together(episodes: list) -> tuple[dict, dict[str, list]]:
    """The batch of two policies and their critic after GroupCriticTable and GroupAdvantageEstimation, and which (agent,
    row of its episode) each row of each policy is."""
    connector = GroupCriticTable(shared_critic=SHARED_CRITIC_MODULE)
    single_agent_episodes = list(connector.single_agent_episode_iterator(episodes, agents_that_stepped_only=False))
    add_one_ts_to_episodes_and_truncate(single_agent_episodes)
    columns, rows = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for single in single_agent_episodes:
        length = len(single)
        columns[single.module_id][Columns.OBS] += list(single.get_observations(slice(0, length)))
        columns[single.module_id][Columns.REWARDS] += list(single.get_rewards(slice(0, length)))
        rows[single.module_id] += [(single.agent_id, row) for row in range(length)]
    batch = {
        module: {column: np.array(values, dtype=np.float32) for column, values in module_columns.items()}
        for module, module_columns in columns.items()
    }
    connector(rl_module=None, episodes=episodes, batch=batch)
    batch = tree.map_structure(torch.as_tensor, batch)
    ValueInObservation.rows_valued = 0
    GroupAdvantageEstimation(gamma=GAMMA, lambda_=LAMBDA, shared_critic=SHARED_CRITIC_MODULE)(
        rl_module={SHARED_CRITIC_MODULE: ValueInObservation()}, episodes=episodes, batch=batch
    )
    return batch, rows


@pytest.mark.parametrize("steps", [3, 2], ids=["ended", "cut"])
def test_the_advantages_are_those_of_a_single_policy(steps: int):
    def episode(**options):
        played = two_groups_episode(steps=steps, **options)
        if steps == 2:
            played.cut()
        return played

    alone, alone_rows = estimated([episode()])
    rows_valued = ValueInObservation.rows_valued
    batch, rows = estimated_together([episode(policy_of=policy_of)])
    assert ValueInObservation.rows_valued == rows_valued  # one value per group and time step, whatever the policies
    assert set(batch) == {"first", "second", SHARED_CRITIC_MODULE}
    for policy in POLICIES:
        for position, row in enumerate(rows[policy]):
            for column in (Postprocessing.ADVANTAGES, Postprocessing.VALUE_TARGETS):
                expected = float(alone[column][alone_rows.index(row)])
                assert float(batch[policy][column][position]) == pytest.approx(expected, abs=1e-6)
    # a1 and a2, of two policies, acted together at time 0: the same advantage.
    first, second = (batch[policy][Postprocessing.ADVANTAGES] for policy in ("first", "second"))
    assert first[rows["first"].index(("a1", 0))] == second[rows["second"].index(("a2", 0))]
    # The critic learns each group and time step once, no bootstrap.
    critic = batch[SHARED_CRITIC_MODULE]
    assert set(critic) == {CRITIC_INDEX_COLUMN, Postprocessing.VALUE_TARGETS}
    assert len(critic[CRITIC_INDEX_COLUMN]) == len(set(critic[CRITIC_INDEX_COLUMN].tolist())) == 2 * steps


# ── The minibatches ───────────────────────────────────────────────────────────


def test_each_policy_sees_its_rows_the_number_of_epochs_whatever_its_size():
    sizes = {"first": 37, "second": 963, SHARED_CRITIC_MODULE: 80}
    batch = MultiAgentBatch(
        {name: SampleBatch({"row": torch.arange(size), "nested": {"row": torch.arange(size)}}) for name, size in sizes.items()}, 500
    )
    minibatches = list(SharedCriticMinibatches(batch, critic=SHARED_CRITIC_MODULE, num_epochs=3, minibatch_size=50))
    assert len(minibatches) == 3 * 1000 / 50
    for policy in ("first", "second"):
        parts = [minibatch.policy_batches[policy] for minibatch in minibatches]
        assert all(torch.equal(part["row"], part["nested"]["row"]) for part in parts)
        assert torch.bincount(torch.cat([part["row"] for part in parts])).tolist() == [3] * sizes[policy]
    assert {len(minibatch.policy_batches[SHARED_CRITIC_MODULE]) for minibatch in minibatches} == {50}
    seen = torch.bincount(torch.cat([minibatch.policy_batches[SHARED_CRITIC_MODULE]["row"] for minibatch in minibatches]))
    assert seen.min() >= seen.max() - 1  # every entry as often


# ── Trainings ─────────────────────────────────────────────────────────────────


class DenseCritic(GroupCriticModule):
    """DensePPO's critic, under the same names: it can start from a DensePPO's weights."""

    def setup(self):
        self.critic_layers = create_dense_architecture(
            1, self.model_config["configuration_hidden_layers"], 1, torch.nn.ReLU
        )

    def compute_values(self, batch, embeddings=None):
        return self.critic_layers(batch[Columns.OBS]).squeeze(-1)


@pytest.fixture
def two_teams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    builder = "maxalaar_reinforcement_learning.training.build_algorithm_configuration"
    monkeypatch.setattr(
        f"{builder}.environment_creator", lambda name: lambda configuration: TwoTeams(configuration)
    )
    modules = [sys.modules[__name__], test_league]
    for module in modules:
        ray.cloudpickle.register_pickle_by_value(module)
    yield tmp_path
    ray.shutdown()
    for module in modules:
        ray.cloudpickle.unregister_pickle_by_value(module)


def two_policies_configuration(directory: Path):
    configuration = two_teams_configuration(directory, "PPO", group_critic=True)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.policies = POLICIES
    reinforcement_learning.policy_mapping_function = lambda agent_id, episode, **kwargs: policy_of(agent_id)
    reinforcement_learning.group_critic_architecture = DenseCritic
    reinforcement_learning.group_critic_architecture_configuration = {"configuration_hidden_layers": [16]}
    reinforcement_learning.group_critic_observation_space = OBSERVATION_SPACE
    return configuration


def weights(algorithm) -> dict[str, dict[str, np.ndarray]]:
    modules = algorithm.learner_group.get_state()["learner"]["rl_module"]
    return {name: {key: np.array(value) for key, value in state.items()} for name, state in modules.items()}


def same(first: dict, second: dict) -> bool:
    return all(np.array_equal(first[name], second[name]) for name in first.keys() | second.keys())


def actor(state: dict) -> dict:
    return {name: value for name, value in state.items() if name.startswith("actor")}


def critic(state: dict) -> dict:
    return {name: value for name, value in state.items() if name.startswith("critic")}


def build(configuration, version: Path):
    return build_algorithm_configuration(configuration, version)[1].build_algo()


def test_two_policies_and_their_critic_from_the_checkpoint_of_one_policy(two_teams: Path):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=True)
    initialize_ray(configuration)
    algorithm = build(configuration, two_teams / "version_0")
    try:
        algorithm.train()
        start = weights(algorithm)["policy"]
        checkpoint = Path(algorithm.save_to_path(two_teams / "one_policy"))
    finally:
        algorithm.stop()

    configuration = two_policies_configuration(two_teams)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.initialization_checkpoint_path = checkpoint
    reinforcement_learning.number_critic_only_iterations = 1
    reinforcement_learning.league.number_checkpoints_to_keep = 100
    algorithm = build(configuration, two_teams / "version_1")
    try:
        # 1. Three copies of the one policy, on the learner and on the runners (which have no critic).
        copies = weights(algorithm)
        assert set(copies) == {"first", "second", SHARED_CRITIC_MODULE}
        assert same(actor(copies["first"]), actor(start)) and same(actor(copies["second"]), actor(start))
        assert same(copies[SHARED_CRITIC_MODULE], critic(start)) and critic(start)
        for modules in algorithm.env_runner_group.foreach_env_runner(
            lambda runner: {name: runner.module[name].get_state() for name in runner.module.keys()}, local_env_runner=False
        ):
            assert set(modules) == POLICIES
            assert all(same(actor(state), actor(start)) for state in modules.values())

        # 2. The critic alone at first, then all three; the results, and the curves, of each.
        algorithm.train()
        first = weights(algorithm)
        assert same(first["first"], copies["first"]) and same(first["second"], copies["second"])
        assert not same(first[SHARED_CRITIC_MODULE], copies[SHARED_CRITIC_MODULE])
        for _ in range(5):
            result = algorithm.train()
        trained = weights(algorithm)
        assert all(not same(actor(trained[name]), actor(first[name])) for name in POLICIES)
        assert not same(actor(trained["first"]), actor(trained["second"]))
        assert same(critic(trained["first"]), critic(start))  # a policy's own critic: unused
        as_saved = json.dumps(  # in result.json
            {"learners": result["learners"]},
            default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
        )
        curves = common_curves(json.loads(as_saved))
        assert {f"learning/entropy_{name}" for name in POLICIES} <= set(curves)
        assert {"learning/critic_loss", "learning/critic_explained_variance"} <= set(curves)
        assert "learning/entropy" not in curves and curves["learning/invalid_gradients"] == 0

        # 3. A checkpoint of the league holds both policies of one iteration, and its opponents play them.
        saved = [dict(np.load(path)) for path in (two_teams / "version_1" / "league").glob("*.npz")]
        assert len(saved) == 4  # iterations 1, 2, 4, 6
        opponents = algorithm.env_runner_group.foreach_env_runner(
            lambda runner: [
                {name: environment.unwrapped._opponent._module[name].get_state() for name in environment.unwrapped._opponent._module.keys()}
                for environment in runner.env.envs
                if environment.unwrapped._opponent is not None
            ],
            local_env_runner=False,
        )
        opponents = [opponent for runner in opponents for opponent in runner]
        assert opponents
        for opponent in opponents:
            assert set(opponent) == POLICIES
            assert any(all(same(opponent[name], policy_weights(file, name)) for name in POLICIES) for file in saved)

        # 4. Everything saved together, and exported without the critic.
        checkpoint = Path(algorithm.save_to_path(two_teams / "two_policies"))
        saved_weights = weights(algorithm)
    finally:
        algorithm.stop()
    assert {path.name for path in export_checkpoint_policies(checkpoint)} == POLICIES

    algorithm = build(configuration, two_teams / "version_1")
    try:
        algorithm.restore_from_path(str(checkpoint))
        restored = weights(algorithm)
        assert all(same(restored[name], saved_weights[name]) for name in saved_weights)
        for modules in algorithm.env_runner_group.foreach_env_runner(
            lambda runner: {name: runner.module[name].get_state() for name in runner.module.keys()}, local_env_runner=False
        ):
            assert all(same(actor(modules[name]), actor(saved_weights[name])) for name in POLICIES)
    finally:
        algorithm.stop()

    # 5. A training that starts from it: each module its own weights.
    reinforcement_learning.initialization_checkpoint_path = checkpoint
    algorithm = build(configuration, two_teams / "version_2")
    try:
        started = weights(algorithm)
        assert all(same(started[name], saved_weights[name]) for name in saved_weights)
    finally:
        algorithm.stop()


@pytest.mark.parametrize("learning", sorted(POLICIES))
def test_what_a_policy_learns_does_not_change_the_other(two_teams: Path, learning: str):
    configuration = two_policies_configuration(two_teams)
    initialize_ray(configuration)
    algorithm = build(configuration, two_teams / "version_0")
    try:
        learner = algorithm.learner_group._learner
        loss = learner.compute_loss_for_module

        def loss_of_one(*, module_id, **arguments):
            return loss(module_id=module_id, **arguments) * float(module_id == learning)

        learner.compute_loss_for_module = loss_of_one
        before = weights(algorithm)
        algorithm.train()
        after = weights(algorithm)
        changed = {name for name in before if not same(before[name], after[name])}
        assert changed == {learning}
    finally:
        algorithm.stop()


def test_a_training_of_two_policies_resumes_after_a_failure(two_teams: Path):
    configuration = two_policies_configuration(two_teams)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.stopping_criterion = {"training_iteration": 9}
    reinforcement_learning.maximum_trial_failures = 1
    reinforcement_learning.callback = FailsOnceAtTheSeventhIteration
    configuration.ray_environment_variables = {"FAILURE_MARKER": str(two_teams / "failed")}
    initialize_ray(configuration)
    version = create_training_version(configuration)
    outcome = start_training(configuration, version)
    assert (two_teams / "failed").exists(), "the trial did not fail"
    assert outcome.error is None
    assert outcome.last_result["training_iteration"] == 9
    assert {"iteration_000006", "iteration_000008"} <= {checkpoint.name for checkpoint in League(version / "league").checkpoints}
    saved = outcome.last_checkpoint_path / "learner_group" / "learner" / "rl_module"
    assert {path.name for path in saved.iterdir() if path.is_dir()} == {*POLICIES, SHARED_CRITIC_MODULE}


def test_the_start_of_an_ambiguous_checkpoint_is_refused(tmp_path: Path):
    from maxalaar_reinforcement_learning.training.build_algorithm_configuration import module_to_start_from

    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    assert module_to_start_from(tmp_path, "one") == tmp_path / "one"
    with pytest.raises(FileNotFoundError, match="'one', 'two'"):
        module_to_start_from(tmp_path, "first")


@pytest.mark.parametrize(
    "option, value, message",
    [
        ("group_critic_architecture", DensePPO, "GroupCriticModule"),
        ("group_critic", False, "group_critic"),
        ("algorithm_name", "APPO", "PPO"),
        ("policies", {SHARED_CRITIC_MODULE}, "no policy"),
        ("group_critic_observation_space", None, "group_critic_observation_space"),
    ],
)
def test_what_the_critic_of_several_policies_needs(two_teams: Path, option: str, value, message: str):
    configuration = two_policies_configuration(two_teams)
    setattr(configuration.reinforcement_learning_configuration, option, value)
    with pytest.raises(ValueError, match=message):
        build_algorithm_configuration(configuration, two_teams / "version_0")
