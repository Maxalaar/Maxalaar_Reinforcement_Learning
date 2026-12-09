"""A policy exported to be played without its code: the network in ONNX and a description of what it expects.

An RLlib checkpoint needs the module's class, under its import path, to load: renaming, moving or changing the class
breaks every checkpoint made before. The exported policy needs none of it:

    <checkpoint>/policies/<policy>/policy.onnx   the actor: observation -> deterministic action (forward_inference,
                                                 then the module's action distribution's to_deterministic, its Box
                                                 actions clipped to their bounds); free batch size
    <checkpoint>/policies/<policy>/policy.json   what goes with it: the ONNX inputs (one per leaf of the observation
                                                 space) and outputs (one per leaf of the action space), the spaces,
                                                 the environment configuration, the module's class and the commits of
                                                 the code

The action distribution is inside the ONNX (decided with Beyond_All_Reason_Reinforcement_Learning's user,
2026-12-09): the code that plays needs none of it, and a distribution changed later breaks no exported policy. No
exploration: the most likely action (a categorical's argmax, a Gaussian's mean...). The observation is built by the
code that plays: the environment configuration of policy.json says which one the policy was trained on. Recurrent
modules are not supported.
"""

import dataclasses
import enum
import json
import logging
import multiprocessing
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module import RLModule
from ray.rllib.utils.serialization import gym_space_to_dict
from ray.tune import Callback

from maxalaar_reinforcement_learning.export.export_reinforcement_learning_module import _load_policy_modules

POLICIES_DIRECTORY_NAME = 'policies'
ONNX_FILE_NAME = 'policy.onnx'
DESCRIPTION_FILE_NAME = 'policy.json'
# The outputs: 'action' for an action space that is not a Dict, else 'action.<key>' per leaf (no clash with an
# input's name).
ACTION_OUTPUT_NAME = 'action'
# The input of a policy whose observation space is not a Dict.
OBSERVATION_INPUT_NAME = 'observation'

logger = logging.getLogger(__name__)
# PolicyExportCallback: how long the end of an experiment waits for an export still running.
EXPORT_TIMEOUT_SECONDS = 300


def observation_paths(space: gym.Space) -> list[tuple[str, ...]]:
    """The path of every leaf of an observation space, in the order of the ONNX inputs (Dict keys sorted)."""
    if isinstance(space, gym.spaces.Dict):
        return [(key, *path) for key in sorted(space.spaces) for path in observation_paths(space.spaces[key])]
    return [()]


def input_name(path: tuple[str, ...]) -> str:
    return '.'.join(path) or OBSERVATION_INPUT_NAME


def output_name(path: tuple[str, ...]) -> str:
    return '.'.join((ACTION_OUTPUT_NAME, *path))


def _leaf(space: gym.Space, path: tuple[str, ...]) -> gym.Space:
    for key in path:
        space = space.spaces[key]
    return space


def _nest(paths: list[tuple[str, ...]], tensors) -> Any:
    if paths == [()]:
        return tensors[0]
    observation: dict = {}
    for path, tensor in zip(paths, tensors):
        node = observation
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = tensor
    return observation


class _DeterministicAction(torch.nn.Module):
    """The module's deterministic action, with the observation's leaves as separate inputs and the action's leaves as
    separate outputs (in the order of observation_paths of each space)."""

    def __init__(self, module: RLModule, paths: list[tuple[str, ...]]):
        super().__init__()
        self.module = module
        self.paths = paths
        self.action_paths = observation_paths(module.action_space)
        self.distribution_class = module.get_inference_action_dist_cls()

    def forward(self, *leaves: torch.Tensor) -> tuple[torch.Tensor, ...]:
        inputs = self.module.forward_inference({Columns.OBS: _nest(self.paths, leaves)})[Columns.ACTION_DIST_INPUTS]
        action = self.distribution_class.from_logits(inputs).to_deterministic().sample()
        outputs = []
        for path in self.action_paths:
            value = action
            for key in path:
                value = value[key]
            space = _leaf(self.module.action_space, path)
            if isinstance(space, gym.spaces.Box) and np.issubdtype(space.dtype, np.floating) and space.is_bounded():
                # A Gaussian's mean can leave the space; RLlib clips an action to it only on the way to the environment.
                value = torch.clamp(value, torch.from_numpy(space.low), torch.from_numpy(space.high))
            outputs.append(value)
        return tuple(outputs)


def sample_observations(space: gym.Space, batch_size: int, seed: int) -> dict[str, np.ndarray]:
    """``batch_size`` observations drawn from ``space``, by ONNX input name."""
    space.seed(seed)
    samples = [space.sample() for _ in range(batch_size)]
    observations = {}
    for path in observation_paths(space):
        leaves = []
        for sample in samples:
            for key in path:
                sample = sample[key]
            leaves.append(np.asarray(sample, dtype=_leaf(space, path).dtype))
        observations[input_name(path)] = np.stack(leaves)
    return observations


def _check_onnx_outputs(onnx_file_path: Path, network: _DeterministicAction, space: gym.Space) -> None:
    """The ONNX actions equal PyTorch's: the integer ones exactly, the others within 1e-3 of the largest."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_file_path), providers=['CPUExecutionProvider'])
    paths = observation_paths(space)
    names = [output_name(path) for path in network.action_paths]
    for batch_size, seed in ((1, 1), (33, 2)):
        observations = sample_observations(space, batch_size, seed)
        with torch.no_grad():
            expected = network(*(torch.from_numpy(observations[input_name(path)]) for path in paths))
        for name, wanted, obtained in zip(names, expected, session.run(names, observations)):
            wanted = wanted.numpy()
            if np.issubdtype(wanted.dtype, np.integer) or wanted.dtype == np.bool_:
                same = np.array_equal(wanted, obtained)
            else:
                tolerance = 1e-3 * max(1.0, float(np.abs(wanted).max(initial=0.0)))
                same = wanted.shape == obtained.shape and np.abs(wanted - obtained).max(initial=0.0) <= tolerance
            if not same:
                raise ValueError(f'{onnx_file_path}: the ONNX output {name} differs from PyTorch\'s (batch of {batch_size})')


def source_commits(paths: list[Path]) -> dict[str, dict]:
    """The git commit of each repository holding one of ``paths``, by repository root, and whether it had changes not
    committed (the exported policy may then come from code no commit has)."""
    commits = {}
    for path in paths:
        directory = path if path.is_dir() else path.parent

        def git(*arguments: str) -> str:
            return subprocess.run(
                ['git', '-C', str(directory), *arguments], capture_output=True, text=True, check=True
            ).stdout.strip()

        try:
            root = git('rev-parse', '--show-toplevel')
            if root not in commits:
                commits[root] = {'commit': git('rev-parse', 'HEAD'), 'uncommitted_changes': bool(git('status', '--porcelain'))}
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
    return commits


def to_json(value: Any) -> Any:
    """``value`` as JSON data, for reading only: a dataclass as its class and fields, a class as its import path,
    anything else unknown as its repr."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return to_json(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, type):
        return value.__module__ + '.' + value.__qualname__
    if dataclasses.is_dataclass(value):
        return {
            'class': to_json(type(value)),
            **{field.name: to_json(getattr(value, field.name)) for field in dataclasses.fields(value)},
        }
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return repr(value)


def export_policy(module: RLModule, directory: Path, information: Optional[dict] = None) -> Path:
    """Write ``directory``/policy.onnx and policy.json for ``module`` (put on the CPU, in evaluation mode), the ONNX
    checked against PyTorch; ``information`` is added to policy.json as JSON data (to_json). Returns the directory."""
    if module.is_stateful():
        raise ValueError(f'{type(module).__qualname__}: the export of a recurrent policy is not supported')
    module = module.cpu().eval()
    space = module.observation_space
    paths = observation_paths(space)
    network = _DeterministicAction(module, paths).eval()

    directory.mkdir(parents=True, exist_ok=True)
    onnx_file_path = directory / ONNX_FILE_NAME
    example = sample_observations(space, batch_size=4, seed=0)
    batch_size = torch.export.Dim('batch_size', min=1, max=1 << 20)
    names = [input_name(path) for path in paths]
    with torch.no_grad():
        program = torch.onnx.export(
            network,
            tuple(torch.from_numpy(example[name]) for name in names),
            input_names=names,
            output_names=[output_name(path) for path in network.action_paths],
            dynamic_shapes=(tuple({0: batch_size} for _ in names),),
            dynamo=True,
            verbose=False,
        )
    program.save(str(onnx_file_path))
    _check_onnx_outputs(onnx_file_path, network, space)

    module_class = type(module)
    module_file = Path(__import__(module_class.__module__, fromlist=['_']).__file__)
    description = {
        'onnx_file': ONNX_FILE_NAME,
        'inputs': [
            {
                'name': input_name(path),
                'observation_path': list(path),
                'shape': list(_leaf(space, path).shape),
                'dtype': str(_leaf(space, path).dtype),
            }
            for path in paths
        ],
        'outputs': [
            {
                'name': output_name(path),
                'action_path': list(path),
                'shape': list(output.shape[1:]),
                'dtype': str(output.numpy().dtype),
            }
            for path, output in zip(network.action_paths, example_outputs(network, example, names))
        ],
        'observation_space': gym_space_to_dict(space),
        'action_space': gym_space_to_dict(module.action_space),
        'module_class': to_json(module_class),
        'source_commits': source_commits([Path.cwd(), Path(__file__), module_file]),
        'exported_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        **to_json(information or {}),
    }
    with open(directory / DESCRIPTION_FILE_NAME, 'w') as file:
        json.dump(description, file, indent=2)
    return directory


def example_outputs(network: torch.nn.Module, example: dict[str, np.ndarray], names: list[str]) -> tuple:
    with torch.no_grad():
        return network(*(torch.from_numpy(example[name]) for name in names))


def export_checkpoint_policies(checkpoint_path: Path, information: Optional[dict] = None) -> list[Path]:
    """Export every policy of an algorithm checkpoint to <checkpoint>/policies/<policy>/."""
    checkpoint_path = Path(checkpoint_path).resolve()
    return [
        export_policy(
            module,
            checkpoint_path / POLICIES_DIRECTORY_NAME / policy_name,
            {**(information or {}), 'policy': policy_name, 'checkpoint': str(checkpoint_path)},
        )
        for policy_name, module in _load_policy_modules(checkpoint_path).items()
    ]


def _export_in_process(checkpoint_path: Path, information: dict) -> None:
    """PolicyExportCallback's export, in its own process."""
    try:
        export_checkpoint_policies(checkpoint_path, information)
    except Exception:
        logger.exception('The policies of the checkpoint %s were not exported', checkpoint_path)
        raise


class PolicyExportCallback(Callback):
    """Exports the policies of every checkpoint Tune saves, with the environment configuration they were trained on.

    Each export runs in a process of its own (spawned), not waited for: an export keeps ~7 MB in the process that runs
    it, which no cache reset nor malloc_trim gives back (torch 2.x, measured 2026-11-29); one per checkpoint in the
    driver made ~0.2 GB/h. Its own process gives everything back when it ends, and the driver does not wait the ~7 s
    of an export. The exports still running at the end of the experiment are waited for.

    A failed export is logged (in the training's output) and the training goes on: losing hours of training to an
    export would be worse than a checkpoint without its exported policy (scripts/export_policies.py exports it
    afterwards).
    """

    def __init__(self, environment_configuration: Any):
        self.environment_configuration = environment_configuration
        self._processes: list = []

    def __setstate__(self, state: dict) -> None:
        # A resumed experiment unpickles the callback of its first start, which may predate _processes; the processes
        # of an export do not survive a pickle anyway.
        self.__dict__.update(state)
        self._processes = []

    def __getstate__(self) -> dict:
        return {key: value for key, value in self.__dict__.items() if key != '_processes'}

    def on_checkpoint(self, iteration: int, trials: list, trial, checkpoint, **info) -> None:
        self._processes = [process for process in self._processes if process.is_alive()]
        information = {
            'environment_configuration': self.environment_configuration,
            'training_iteration': (trial.last_result or {}).get('training_iteration'),
        }
        try:
            process = multiprocessing.get_context('spawn').Process(
                target=_export_in_process, args=(Path(checkpoint.path), information), daemon=False
            )
            process.start()
            self._processes.append(process)
        except Exception:
            logger.exception('The export of the policies of the checkpoint %s did not start', checkpoint.path)

    def on_experiment_end(self, trials: list, **info) -> None:
        for process in self._processes:
            process.join(timeout=EXPORT_TIMEOUT_SECONDS)
            if process.is_alive():
                logger.error('An export of policies still running after %d s: stopped', EXPORT_TIMEOUT_SECONDS)
                process.terminate()
        self._processes = []
