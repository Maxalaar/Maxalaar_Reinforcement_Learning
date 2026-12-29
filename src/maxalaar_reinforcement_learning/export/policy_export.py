"""A policy exported to be played without its code: its network in ONNX (and ncnn if asked) and a description of what it
expects.

An RLlib checkpoint needs the module's class, under its import path, to load: renaming, moving or changing the class
breaks every checkpoint made before. The exported policy needs none of it:

    <checkpoint>/policies/<policy>/policy.json   what goes with it: the inputs (one per leaf of the observation space,
                                                 then one per leaf of a recurrent module's state) and the ONNX outputs
                                                 (one per leaf of the action space, then the state), the spaces, the
                                                 files of each format, the environment configuration, the module's
                                                 class and the commits of the code
    <checkpoint>/policies/<policy>/policy.onnx   observation -> deterministic action (export/onnx_format.py)
    <checkpoint>/policies/<policy>/policy.ncnn.* observation -> the action distribution's inputs, decoded with
                                                 policy.ncnn.json; batch of 1 (export/ncnn_format.py)

The action distribution is inside the ONNX (decided with Beyond_All_Reason_Reinforcement_Learning's user,
2026-12-09): the code that plays needs none of it, and a distribution changed later breaks no exported policy. No
exploration: the most likely action (a categorical's argmax, a Gaussian's mean...). ncnn cannot do it (pnnx has no
argmax): its graph ends at the distribution's inputs. The observation is built by the code that plays: the environment
configuration of policy.json says which one the policy was trained on.

A recurrent module (is_stateful) takes its state as inputs and gives the next one as outputs (state_in.<path>,
state_out.<path>, the leaves of get_initial_state()): the code that plays feeds the outputs back at the next step and
starts each episode from the initial state.
"""

import dataclasses
import enum
import json
import logging
import multiprocessing
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
from ray import cloudpickle
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module import MultiRLModule, RLModule
from ray.rllib.utils.serialization import gym_space_to_dict
from ray.tune import Callback

from maxalaar_reinforcement_learning.group_critic.critic_module import GroupCriticModule

POLICIES_DIRECTORY_NAME = 'policies'
DESCRIPTION_FILE_NAME = 'policy.json'
ONNX_FILE_NAME = 'policy.onnx'
FORMATS = ('onnx', 'ncnn')
# The outputs: 'action' for an action space that is not a Dict, else 'action.<key>' per leaf (no clash with an
# input's name).
ACTION_OUTPUT_NAME = 'action'
# The input of a policy whose observation space is not a Dict.
OBSERVATION_INPUT_NAME = 'observation'
STATE_INPUT_PREFIX = 'state_in'
STATE_OUTPUT_PREFIX = 'state_out'
# The output of a network that ends at the action distribution's inputs (ncnn).
DISTRIBUTION_INPUTS_OUTPUT_NAME = 'action_distribution_inputs'
# The module inside an algorithm checkpoint.
MODULE_CHECKPOINT_SUBPATH = Path('learner_group') / 'learner' / 'rl_module'

logger = logging.getLogger(__name__)
# PolicyExportCallback: how long the end of an experiment waits for an export still running.
EXPORT_TIMEOUT_SECONDS = 300


def observation_paths(space: gym.Space) -> list[tuple[str, ...]]:
    """The path of every leaf of a space, in the order of the inputs or outputs (Dict keys sorted)."""
    if isinstance(space, gym.spaces.Dict):
        return [(key, *path) for key in sorted(space.spaces) for path in observation_paths(space.spaces[key])]
    return [()]


def state_paths(state: Any) -> list[tuple[str, ...]]:
    """The path of every leaf of a module's state (nested dicts of arrays), keys sorted."""
    if isinstance(state, dict):
        return [(key, *path) for key in sorted(state) for path in state_paths(state[key])]
    return [()]


def input_name(path: tuple[str, ...]) -> str:
    return '.'.join(path) or OBSERVATION_INPUT_NAME


def output_name(path: tuple[str, ...]) -> str:
    return '.'.join((ACTION_OUTPUT_NAME, *path))


def state_name(prefix: str, path: tuple[str, ...]) -> str:
    return '.'.join((prefix, *path))


def leaf(tree: Any, path: tuple[str, ...]) -> Any:
    """The leaf of a space (gym Dict) or of a nested dict at ``path``."""
    for key in path:
        tree = tree.spaces[key] if isinstance(tree, gym.spaces.Dict) else tree[key]
    return tree


def _nest(paths: list[tuple[str, ...]], tensors) -> Any:
    if paths == [()]:
        return tensors[0]
    nested: dict = {}
    for path, tensor in zip(paths, tensors):
        node = nested
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = tensor
    return nested


def _initial_leaf(initial_state: dict, path: tuple[str, ...]) -> torch.Tensor:
    return torch.from_numpy(np.asarray(leaf(initial_state, path), dtype=np.float32))[None]


class PolicyNetwork(torch.nn.Module):
    """The module's actor as exported: the observation's leaves, then the state's (a recurrent module), as separate
    inputs; as outputs, the deterministic action's leaves (``deterministic_action``) or the action distribution's
    inputs, then the next state's leaves. All in the order of the paths above.

    ``kept_state_paths``: the state's leaves that are inputs and outputs (all by default); the others start from the
    initial state at each call (ncnn keeps only those the action depends on)."""

    def __init__(
        self, module: RLModule, deterministic_action: bool = True, kept_state_paths: Optional[list[tuple[str, ...]]] = None
    ):
        super().__init__()
        self.module = module
        self.deterministic_action = deterministic_action
        self.observation_paths = observation_paths(module.observation_space)
        self.action_paths = observation_paths(module.action_space)
        self.initial_state = module.get_initial_state() if module.is_stateful() else {}
        self.all_state_paths = state_paths(self.initial_state) if module.is_stateful() else []
        self.state_paths = self.all_state_paths if kept_state_paths is None else list(kept_state_paths)
        self.distribution_class = module.get_inference_action_dist_cls()

    @property
    def input_names(self) -> list[str]:
        return [input_name(path) for path in self.observation_paths] + [
            state_name(STATE_INPUT_PREFIX, path) for path in self.state_paths
        ]

    @property
    def output_names(self) -> list[str]:
        actions = [output_name(path) for path in self.action_paths] if self.deterministic_action else [
            DISTRIBUTION_INPUTS_OUTPUT_NAME
        ]
        return actions + [state_name(STATE_OUTPUT_PREFIX, path) for path in self.state_paths]

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        observation = inputs[: len(self.observation_paths)]
        given_state = dict(zip(self.state_paths, inputs[len(self.observation_paths) :]))
        stateful = bool(self.all_state_paths)
        if stateful:
            # A recurrent module takes a time dimension: one step.
            observation = [tensor.unsqueeze(1) for tensor in observation]
        batch = {Columns.OBS: _nest(self.observation_paths, observation)}
        if stateful:
            batch_size = observation[0].shape[0]
            state = [
                given_state[path] if path in given_state
                else _initial_leaf(self.initial_state, path).expand(batch_size, *np.shape(leaf(self.initial_state, path)))
                for path in self.all_state_paths
            ]
            batch[Columns.STATE_IN] = _nest(self.all_state_paths, state)
        output = self.module.forward_inference(batch)
        distribution_inputs = output[Columns.ACTION_DIST_INPUTS]
        if stateful:
            distribution_inputs = distribution_inputs.squeeze(1)
        actions = self._action(distribution_inputs) if self.deterministic_action else [distribution_inputs]
        return (*actions, *(leaf(output[Columns.STATE_OUT], path) for path in self.state_paths))

    def _action(self, distribution_inputs: torch.Tensor) -> list[torch.Tensor]:
        action = self.distribution_class.from_logits(distribution_inputs).to_deterministic().sample()
        leaves = []
        for path in self.action_paths:
            value = leaf(action, path)
            space = leaf(self.module.action_space, path)
            if isinstance(space, gym.spaces.Box) and np.issubdtype(space.dtype, np.floating) and space.is_bounded():
                # A Gaussian's mean can leave the space; RLlib clips an action to it only on the way to the environment.
                value = torch.clamp(value, torch.from_numpy(space.low), torch.from_numpy(space.high))
            leaves.append(value)
        return leaves

    def example_inputs(self, batch_size: int, seed: int) -> dict[str, np.ndarray]:
        """``batch_size`` observations drawn from the observation space and the initial state, by input name."""
        inputs = sample_observations(self.module.observation_space, batch_size, seed)
        for path in self.state_paths:
            initial = np.asarray(leaf(self.initial_state, path), dtype=np.float32)
            inputs[state_name(STATE_INPUT_PREFIX, path)] = np.repeat(initial[None], batch_size, axis=0)
        return inputs

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The outputs by name, from inputs by name (numpy)."""
        with torch.no_grad():
            outputs = self(*(torch.from_numpy(inputs[name]) for name in self.input_names))
        return {name: output.numpy() for name, output in zip(self.output_names, outputs)}

    def next_inputs(self, inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
        """The inputs of the next step: new observations, the state the outputs give."""
        batch_size = len(next(iter(inputs.values())))
        following = sample_observations(self.module.observation_space, batch_size, seed)
        for path in self.state_paths:
            following[state_name(STATE_INPUT_PREFIX, path)] = outputs[state_name(STATE_OUTPUT_PREFIX, path)]
        return following


def sample_observations(space: gym.Space, batch_size: int, seed: int) -> dict[str, np.ndarray]:
    """``batch_size`` observations drawn from ``space``, by input name."""
    space.seed(seed)
    samples = [space.sample() for _ in range(batch_size)]
    return {
        input_name(path): np.stack([np.asarray(leaf(sample, path), dtype=leaf(space, path).dtype) for sample in samples])
        for path in observation_paths(space)
    }


def same_outputs(wanted: np.ndarray, obtained: np.ndarray) -> bool:
    """The integer ones exactly, the others within 1e-3 of the largest (the same infinities: masked logits)."""
    wanted, obtained = np.asarray(wanted), np.asarray(obtained)
    if wanted.size != obtained.size:
        return False
    wanted, obtained = wanted.reshape(-1), obtained.reshape(-1)
    if np.issubdtype(wanted.dtype, np.integer) or wanted.dtype == np.bool_:
        return np.array_equal(wanted, obtained.astype(wanted.dtype))
    finite = np.isfinite(wanted)
    if not np.array_equal(wanted[~finite], obtained[~finite]):
        return False
    tolerance = 1e-3 * max(1.0, float(np.abs(wanted[finite]).max(initial=0.0)))
    return float(np.abs(wanted[finite] - obtained[finite]).max(initial=0.0)) <= tolerance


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


def _description(network: PolicyNetwork, files: dict[str, list[str]], information: Optional[dict]) -> dict:
    space = network.module.observation_space
    example = network.example_inputs(batch_size=2, seed=0)
    outputs = network.run(example)
    module_class = type(network.module)
    module_file = Path(__import__(module_class.__module__, fromlist=['_']).__file__)

    def state_entries(prefix: str, values: dict[str, np.ndarray]) -> list[dict]:
        return [
            {'name': name, 'state_path': list(path), 'shape': list(values[name].shape[1:]), 'dtype': str(values[name].dtype)}
            for path in network.state_paths
            for name in [state_name(prefix, path)]
        ]

    return {
        'files': files,
        'onnx_file': ONNX_FILE_NAME if 'onnx' in files else None,
        'inputs': [
            {
                'name': input_name(path),
                'observation_path': list(path),
                'shape': list(leaf(space, path).shape),
                'dtype': str(leaf(space, path).dtype),
            }
            for path in network.observation_paths
        ]
        + state_entries(STATE_INPUT_PREFIX, example),
        'outputs': [
            {
                'name': output_name(path),
                'action_path': list(path),
                'shape': list(outputs[output_name(path)].shape[1:]),
                'dtype': str(outputs[output_name(path)].dtype),
            }
            for path in network.action_paths
        ]
        + state_entries(STATE_OUTPUT_PREFIX, outputs),
        'is_stateful': bool(network.state_paths),
        'observation_space': gym_space_to_dict(space),
        'action_space': gym_space_to_dict(network.module.action_space),
        'module_class': to_json(module_class),
        'source_commits': source_commits([Path.cwd(), Path(__file__), module_file]),
        'exported_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        **to_json(information or {}),
    }


def export_policy(
    module: RLModule, directory: Path, information: Optional[dict] = None, formats: tuple[str, ...] = ('onnx',)
) -> Path:
    """Write ``directory``/policy.json and the files of each format for ``module`` (put on the CPU, in evaluation
    mode), each checked against PyTorch; ``information`` is added to policy.json as JSON data (to_json). Returns the
    directory."""
    unknown = set(formats) - set(FORMATS)
    if unknown:
        raise ValueError(f'Unknown export formats {sorted(unknown)}: {FORMATS} only')
    module = module.cpu().eval()
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    if 'onnx' in formats:
        from maxalaar_reinforcement_learning.export.onnx_format import write_onnx

        files['onnx'] = write_onnx(PolicyNetwork(module).eval(), directory / ONNX_FILE_NAME)
    if 'ncnn' in formats:
        from maxalaar_reinforcement_learning.export.ncnn_format import write_ncnn

        files['ncnn'] = write_ncnn(module, directory)
    description = _description(PolicyNetwork(module).eval(), files, information)
    with open(directory / DESCRIPTION_FILE_NAME, 'w') as file:
        json.dump(description, file, indent=2)
    return directory


def load_policy_modules(checkpoint_path: Path) -> dict[str, RLModule]:
    """The module of each policy of an algorithm checkpoint, on the CPU, in evaluation mode. Only the module: no
    environment (it could launch a game), no Ray cluster. The critic of several policies (group_critic/critic_module.py)
    is no policy: left out."""
    module_checkpoint_path = Path(checkpoint_path).resolve() / MODULE_CHECKPOINT_SUBPATH
    if not module_checkpoint_path.is_dir():
        raise ValueError('No module checkpoint in ' + str(module_checkpoint_path))
    module = RLModule.from_checkpoint(str(module_checkpoint_path))
    modules = {name: module[name] for name in module.keys()} if isinstance(module, MultiRLModule) else {DEFAULT_MODULE_ID: module}
    return {name: policy.cpu().eval() for name, policy in modules.items() if not isinstance(policy, GroupCriticModule)}


def export_checkpoint_policies(
    checkpoint_path: Path, information: Optional[dict] = None, formats: tuple[str, ...] = ('onnx',)
) -> list[Path]:
    """Export every policy of an algorithm checkpoint to <checkpoint>/policies/<policy>/."""
    checkpoint_path = Path(checkpoint_path).resolve()
    return [
        export_policy(
            module,
            checkpoint_path / POLICIES_DIRECTORY_NAME / policy_name,
            {**(information or {}), 'policy': policy_name, 'checkpoint': str(checkpoint_path)},
            formats,
        )
        for policy_name, module in load_policy_modules(checkpoint_path).items()
    ]


def _export_in_process(checkpoint_path: Path, information: dict, formats: tuple[str, ...]) -> None:
    """PolicyExportCallback's export, in its own process."""
    try:
        export_checkpoint_policies(checkpoint_path, information, formats)
    except Exception:
        logger.exception('The policies of the checkpoint %s were not exported', checkpoint_path)
        raise


def export_weights_in_background(
    module_specification,
    weights: dict[str, dict[str, np.ndarray]],
    directory: Path,
    information: Optional[dict] = None,
    formats: tuple[str, ...] = ('onnx',),
):
    """Export policies known by their weights ({policy: state}) to <directory>/policies/<policy>/, in a process of its
    own (see PolicyExportCallback), returned without being waited for. ``module_specification``: the MultiRLModuleSpec
    they are built from. ``directory`` can then be played as a checkpoint."""
    # cloudpickle: the specification can hold classes that a plain pickle refuses.
    arguments = cloudpickle.dumps((module_specification, weights, Path(directory), information or {}, tuple(formats)))
    process = multiprocessing.get_context('spawn').Process(target=_export_weights, args=(arguments,), daemon=False)
    process.start()
    return process


def _export_weights(arguments: bytes) -> None:
    """export_weights_in_background's export, in its own process."""
    # A module moves to the GPU when it sees one: the training needs it.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    module_specification, weights, directory, information, formats = cloudpickle.loads(arguments)
    try:
        module = module_specification.build()
        for policy, state in weights.items():
            module[policy].set_state(state)
            export_policy(
                module[policy],
                directory / POLICIES_DIRECTORY_NAME / policy,
                {**information, 'policy': policy, 'checkpoint': str(directory)},
                formats,
            )
    except Exception:
        logger.exception('The policies of %s were not exported', directory)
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

    def __init__(self, environment_configuration: Any, formats: tuple[str, ...] = ('onnx',)):
        self.environment_configuration = environment_configuration
        self.formats = tuple(formats)
        self._processes: list = []

    def __setstate__(self, state: dict) -> None:
        # A resumed experiment unpickles the callback of its first start, which may predate _processes and formats;
        # the processes of an export do not survive a pickle anyway.
        self.__dict__.update(state)
        self.__dict__.setdefault('formats', ('onnx',))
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
                target=_export_in_process, args=(Path(checkpoint.path), information, self.formats), daemon=False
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
