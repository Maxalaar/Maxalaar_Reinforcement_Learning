"""The ncnn files of an exported policy (export/policy_export.py), for inference on small devices: batch of 1, inputs
and outputs in float32.

    policy.ncnn.param, policy.ncnn.bin   the graph and its weights (PyTorch -> pnnx -> ncnn)
    policy.ncnn.json                     its blobs (in<i>, out<i>: the i-th input and output, by name), how to decode
                                         the action (actions), and the graph described for a display of the network
                                         (layers with their output shapes; weights: where each InnerProduct's are in
                                         the .bin, and its strongest connections)

The inputs are in float32, whatever their type in the observation space. A module whose network uses operations ncnn
has not (a mask by torch.eq and masked_fill, for one) is refused.

An input marked variable_size takes any number of rows (its shape gives the training's), the same for a group of entities
and its mask: a module says which ones with variable_size_inputs() (TransformerPPO). Checked with several numbers.

The graph ends at the action distribution's inputs (pnnx has no argmax): out0 is them, then the next state of a
recurrent module (out1...), only the leaves of the state the action depends on (action_state_paths: an actor-critic's
critic state is of no use to play). The action is decoded with actions: a discrete action is the argmax of its logits
(plus its start), a Box action the first half of its inputs (a diagonal Gaussian's mean) clipped to its bounds. Other
distributions cannot be decoded so: the export checks the decoded action against the module's deterministic one and
refuses them.
"""

import copy
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from ray.rllib.core.rl_module import RLModule

from maxalaar_reinforcement_learning.export.policy_export import (
    DISTRIBUTION_INPUTS_OUTPUT_NAME,
    STATE_INPUT_PREFIX,
    PolicyNetwork,
    same_outputs,
    state_name,
)

PARAMETERS_FILE_NAME = 'policy.ncnn.param'
WEIGHTS_FILE_NAME = 'policy.ncnn.bin'
DESCRIPTION_FILE_NAME = 'policy.ncnn.json'


def action_layout(action_space: gym.Space) -> List[dict]:
    """Position of each action in the flat logits.
    discrete: `size` logits, action = start + argmax. box: [loc, log_std], action = loc."""
    if isinstance(action_space, gym.spaces.Dict):
        named_spaces = sorted(action_space.spaces.items())
    else:
        named_spaces = [('output', action_space)]

    layout = []
    offset = 0
    for name, space in named_spaces:
        if isinstance(space, gym.spaces.Discrete):
            size = int(space.n)
            length = size
            entry = {'name': name, 'type': 'discrete', 'size': size, 'start': int(space.start)}
        elif isinstance(space, gym.spaces.Box):
            size = int(np.prod(space.shape))
            length = 2 * size
            entry = {
                'name': name,
                'type': 'box',
                'size': size,
                'low': np.asarray(space.low, dtype=np.float64).reshape(-1).tolist(),
                'high': np.asarray(space.high, dtype=np.float64).reshape(-1).tolist(),
            }
        else:
            raise NotImplementedError(
                'ncnn export: unsupported action space "' + str(name) + '": ' + str(space)
            )
        entry['offset'] = offset
        entry['length'] = length
        layout.append(entry)
        offset += length

    return layout


def decode_actions(logits: np.ndarray, layout: List[dict]) -> Dict[str, np.ndarray]:
    actions = {}
    for entry in layout:
        action_logits = logits[entry['offset']: entry['offset'] + entry['length']]
        if entry['type'] == 'discrete':
            actions[entry['name']] = np.asarray(entry['start'] + int(np.argmax(action_logits)))
        else:
            # Clipped to its bounds, as the ONNX's action.
            actions[entry['name']] = np.clip(action_logits[:entry['size']], entry['low'], entry['high'])
    return actions


# Layer types with no weights in the .bin. Any other unknown type stops the weight description.
_WEIGHTLESS_LAYER_TYPES = {
    'Input', 'Split', 'Concat', 'Slice', 'Reshape', 'Flatten', 'Permute', 'Squeeze', 'ExpandDims',
    'Crop', 'Noop', 'Dropout', 'BinaryOp', 'UnaryOp', 'Eltwise', 'ReLU', 'Sigmoid', 'TanH', 'Softmax',
    'Swish', 'GELU', 'Clip', 'Mish', 'HardSwish', 'HardSigmoid', 'ELU', 'SELU',
}

# `9=` of the layers with a fused activation (InnerProduct, Convolution...).
_FUSED_ACTIVATIONS = {0: None, 1: 'relu', 2: 'leaky_relu', 3: 'clip', 4: 'sigmoid', 5: 'mish', 6: 'hard_swish'}


def _parse_ncnn_param(ncnn_param_path: Path) -> List[dict]:
    """One dict per layer: type, name, input/output blobs and the raw `key=value` parameters."""
    lines = ncnn_param_path.read_text().splitlines()
    layers = []
    for line in lines[2:]:
        tokens = line.split()
        if not tokens:
            continue
        number_inputs, number_outputs = int(tokens[2]), int(tokens[3])
        blobs = tokens[4:4 + number_inputs + number_outputs]
        layers.append({
            'type': tokens[0],
            'name': tokens[1],
            'inputs': blobs[:number_inputs],
            'outputs': blobs[number_inputs:],
            'params': dict(token.split('=', 1) for token in tokens[4 + number_inputs + number_outputs:]),
        })
    return layers


def _fused_activation(params: Dict[str, str]) -> Optional[dict]:
    activation = _FUSED_ACTIVATIONS.get(int(params.get('9', 0)), 'unknown')
    if activation is None:
        return None
    # `-23310=count,value,...`: the activation parameters (leaky_relu: slope, clip: min,max).
    values = [float(value) for value in params.get('-23310', '0').split(',')[1:]]
    return {'type': activation, 'params': values}


def _apply_fused_activation(x: np.ndarray, activation: Optional[dict]) -> np.ndarray:
    if activation is None:
        return x
    if activation['type'] == 'relu':
        return np.maximum(x, 0.0)
    if activation['type'] == 'leaky_relu':
        return np.where(x > 0.0, x, x * activation['params'][0])
    if activation['type'] == 'clip':
        return np.clip(x, activation['params'][0], activation['params'][1])
    if activation['type'] == 'sigmoid':
        return 1.0 / (1.0 + np.exp(-x))
    raise NotImplementedError('activation ' + activation['type'])


# Strongest connections kept per InnerProduct, for the in-game display.
NUMBER_DISPLAYED_CONNECTIONS = 512


def _strongest_connections(weight: np.ndarray, count: int = NUMBER_DISPLAYED_CONNECTIONS) -> dict:
    """The `count` strongest weights, strongest first, spread over the output neurons."""
    num_output = weight.shape[0]
    per_target = min(weight.shape[1], max(1, -(-count // num_output)))
    sources = np.argpartition(-np.abs(weight), per_target - 1, axis=1)[:, :per_target]
    targets = np.repeat(np.arange(num_output), per_target)
    sources = sources.reshape(-1)
    values = weight[targets, sources]
    order = np.argsort(-np.abs(values))[:count]
    return {
        'source': sources[order].tolist(),
        'target': targets[order].tolist(),
        'weight': [round(float(value), 6) for value in values[order]],
    }


def describe_ncnn_graph(ncnn_param_path: Path, ncnn_bin_path: Path, input_shapes: Dict[str, list]) -> Tuple[List[dict], List[dict]]:
    """Layers with their output shapes, and InnerProduct weight offsets in the .ncnn.bin with their
    strongest connections. Each located weight is checked by recomputing its layer."""
    import ncnn

    layers = _parse_ncnn_param(ncnn_param_path)

    net = ncnn.Net()
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.lightmode = False
    net.load_param(str(ncnn_param_path))
    net.load_model(str(ncnn_bin_path))
    extractor = net.create_extractor()
    for blob, shape in input_shapes.items():
        extractor.input(blob, ncnn.Mat(np.random.randn(*shape).astype(np.float32)).clone())
    blob_values = {}
    for layer in layers:
        for blob in layer['outputs']:
            _, mat = extractor.extract(blob)
            blob_values[blob] = np.array(mat)

    raw = ncnn_bin_path.read_bytes()
    offset = 0
    weights = []
    weights_located = True
    for layer in layers:
        if not weights_located or layer['type'] in _WEIGHTLESS_LAYER_TYPES:
            continue
        if layer['type'] == 'LSTM':
            # Skipped, not described, so the layers after it are still located.
            # Each blob: 4 bytes tag + float32 data (weight_xc, bias_c, weight_hc, optional weight_hr).
            num_output = int(layer['params']['0'])
            hidden_size = int(layer['params'].get('3', num_output))
            num_directions = 2 if int(layer['params'].get('2', 0)) == 2 else 1
            sizes = [int(layer['params']['1']), 4 * hidden_size * num_directions, 4 * hidden_size * num_output * num_directions]
            if num_output != hidden_size:
                sizes.append(hidden_size * num_output * num_directions)
            for size in sizes:
                if int.from_bytes(raw[offset:offset + 4], 'little') != 0:
                    print('ncnn export: non float32 weights in layer "' + layer['name'] + '", no weight description from it on')
                    weights_located = False
                    break
                offset += 4 + size * 4
            continue
        if layer['type'] != 'InnerProduct' or int(layer['params'].get('8', 0)) != 0:
            print('ncnn export: no weight description from layer "' + layer['name'] + '" (' + layer['type'] + ') on')
            weights_located = False
            continue

        num_output = int(layer['params']['0'])
        weight_size = int(layer['params']['2'])
        # Weight: 4 bytes tag (0 = float32) then data. Bias: raw float32.
        tag = int.from_bytes(raw[offset:offset + 4], 'little')
        if tag != 0:
            print('ncnn export: non float32 weights (tag ' + hex(tag) + ') in layer "' + layer['name'] + '", no weight description from it on')
            weights_located = False
            continue
        weight_offset = offset + 4
        offset = weight_offset + weight_size * 4
        bias_offset = None
        if int(layer['params'].get('1', 0)):
            bias_offset = offset
            offset += num_output * 4

        weight = np.frombuffer(raw, np.float32, weight_size, weight_offset).reshape(num_output, -1)
        bias = np.zeros(num_output, np.float32) if bias_offset is None else np.frombuffer(raw, np.float32, num_output, bias_offset)
        activation = _fused_activation(layer['params'])
        expected = blob_values[layer['outputs'][0]].reshape(-1)
        recomputed = _apply_fused_activation(weight @ blob_values[layer['inputs'][0]].reshape(-1) + bias, activation)
        relative_error = float(np.max(np.abs(recomputed - expected)) / max(1.0, float(np.max(np.abs(expected)))))
        if relative_error > 1e-3:
            raise RuntimeError('ncnn export: weights located for "' + layer['name'] + '" do not reproduce its output '
                               '(relative error ' + str(relative_error) + ')')

        weights.append({
            'layer': layer['name'],
            'num_input': weight.shape[1],
            'num_output': num_output,
            'weight_offset': weight_offset,
            'bias_offset': bias_offset,
            'connections': _strongest_connections(weight),
        })
    if weights_located and offset != len(raw):
        raise RuntimeError('ncnn export: ' + str(len(raw) - offset) + ' bytes of ' + str(ncnn_bin_path) + ' not accounted for')

    layer_descriptions = []
    for layer in layers:
        description = {
            'name': layer['name'],
            'type': layer['type'],
            'inputs': layer['inputs'],
            'outputs': [{'blob': blob, 'shape': list(blob_values[blob].shape)} for blob in layer['outputs']],
        }
        activation = _fused_activation(layer['params'])
        if activation is not None:
            description['activation'] = activation
        layer_descriptions.append(description)

    return layer_descriptions, weights


def _unconverted_operations(ncnn_param_path: Path) -> list[str]:
    """The operations pnnx left as they are (pnnx.Expression, torch.eq, Tensor.masked_fill...): ncnn has no layer for
    them (it would crash on them)."""
    return sorted({layer['type'] for layer in _parse_ncnn_param(ncnn_param_path) if '.' in layer['type'] or '::' in layer['type']})


def _net(ncnn_param_path: Path, ncnn_bin_path: Path):
    import ncnn

    net = ncnn.Net()
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.load_param(str(ncnn_param_path))
    net.load_model(str(ncnn_bin_path))
    return net


def _run_ncnn(net, inputs: dict[str, np.ndarray], network: PolicyNetwork) -> dict[str, np.ndarray]:
    """One step of batch 1: the outputs by name, flat."""
    import ncnn

    extractor = net.create_extractor()
    for index, name in enumerate(network.input_names):
        extractor.input('in' + str(index), ncnn.Mat(np.ascontiguousarray(inputs[name][0], dtype=np.float32)).clone())
    return {
        name: np.array(extractor.extract('out' + str(index))[1]).reshape(-1)
        for index, name in enumerate(network.output_names)
    }


def action_state_paths(module: RLModule) -> list[tuple[str, ...]]:
    """The leaves of a recurrent module's state the action depends on: changing one changes the action distribution's
    inputs. The ncnn graph carries only them (an actor-critic's critic state, for one, is of no use to play)."""
    network = PolicyNetwork(module, deterministic_action=False).eval()
    inputs = network.example_inputs(batch_size=1, seed=0)
    generator = np.random.default_rng(0)
    for path in network.state_paths:
        name = state_name(STATE_INPUT_PREFIX, path)
        inputs[name] = generator.normal(size=inputs[name].shape).astype(np.float32)
    reference = network.run(inputs)[DISTRIBUTION_INPUTS_OUTPUT_NAME]
    kept = []
    for path in network.state_paths:
        name = state_name(STATE_INPUT_PREFIX, path)
        changed = network.run({**inputs, name: inputs[name] + 1.0})[DISTRIBUTION_INPUTS_OUTPUT_NAME]
        if not np.array_equal(changed, reference):
            kept.append(path)
    return kept


def verify_ncnn(
    ncnn_param_path: Path, ncnn_bin_path: Path, module: RLModule, kept_state_paths: list, number_steps: int = 64
) -> None:
    """Over consecutive steps, each side feeding back its own state: ncnn's outputs equal PyTorch's, and the action
    decoded from them is the module's deterministic action."""
    net = _net(ncnn_param_path, ncnn_bin_path)
    network = PolicyNetwork(module, deterministic_action=False, kept_state_paths=kept_state_paths).eval()
    deterministic = PolicyNetwork(module, kept_state_paths=kept_state_paths).eval()
    layout = action_layout(module.action_space)
    pytorch_inputs = network.example_inputs(batch_size=1, seed=1)
    ncnn_inputs = dict(pytorch_inputs)
    for step in range(number_steps):
        expected = network.run(pytorch_inputs)
        obtained = _run_ncnn(net, ncnn_inputs, network)
        for name in network.output_names:
            if not same_outputs(expected[name], obtained[name]):
                raise ValueError(f"{ncnn_param_path}: the ncnn output {name} differs from PyTorch's (step {step})")
        actions = deterministic.run(pytorch_inputs)
        decoded = decode_actions(obtained[network.output_names[0]], layout)
        # The layout's actions in the order of the action outputs (Dict keys sorted), before the state's.
        for name, entry in zip(deterministic.output_names, layout):
            if not same_outputs(actions[name], decoded[entry['name']]):
                raise ValueError(
                    f'{ncnn_param_path}: the action {entry["name"]} decoded from ncnn is not the module\'s deterministic '
                    f'action: policy.ncnn.json decodes only a categorical (argmax) and a diagonal Gaussian (mean), '
                    f'not {module.get_inference_action_dist_cls()}'
                )
        pytorch_inputs = network.next_inputs(pytorch_inputs, expected, 100 + step)
        ncnn_inputs = network.next_inputs(ncnn_inputs, {name: value[None] for name, value in obtained.items()}, 100 + step)


def variable_size_inputs(module: RLModule) -> list[tuple[str, ...]]:
    """The inputs whose first dimension is free, by name, those of the same size together; none for a module that does
    not say."""
    names = getattr(module, 'variable_size_inputs', None)
    return names() if names is not None else []


def verify_variable_sizes(
    ncnn_param_path: Path, ncnn_bin_path: Path, module: RLModule, numbers_of_rows: tuple[int, ...] = (1, 2, 5, 12)
) -> None:
    """The same graph equals PyTorch whatever the number of rows of its variable inputs, another one in each group."""
    groups = variable_size_inputs(module)
    net = _net(ncnn_param_path, ncnn_bin_path)
    network = PolicyNetwork(module, deterministic_action=False, kept_state_paths=action_state_paths(module)).eval()
    for number_of_rows in numbers_of_rows:
        for seed in range(8):
            inputs = network.example_inputs(batch_size=1, seed=seed)
            generator = np.random.default_rng(seed)
            for position, group in enumerate(groups):
                for name in group:
                    shape = (1, number_of_rows + (position + seed) % 3, *inputs[name].shape[2:])
                    values = generator.normal(size=shape) if len(shape) > 2 else generator.integers(0, 2, size=shape)
                    inputs[name] = values.astype(inputs[name].dtype)
            expected, obtained = network.run(inputs), _run_ncnn(net, inputs, network)
            for name in network.output_names:
                if not same_outputs(expected[name], obtained[name]):
                    raise ValueError(
                        f"{ncnn_param_path}: with about {number_of_rows} rows in {groups}, the ncnn output {name} differs from "
                        f"PyTorch's: the graph keeps the size of its example"
                    )


def _used_inputs(traced: torch.jit.ScriptModule, number_of_inputs: int) -> list[int]:
    """The inputs the outputs depend on, by position."""
    graph = traced.inlined_graph
    reached, waiting = set(), list(graph.outputs())
    while waiting:
        value = waiting.pop()
        if value.debugName() not in reached:
            reached.add(value.debugName())
            waiting.extend(value.node().inputs())
    inputs = list(graph.inputs())[-number_of_inputs:]  # the module itself comes first
    return [index for index, value in enumerate(inputs) if value.debugName() in reached]


def _restore_unused_inputs(ncnn_param_path: Path, used: list[int], number_of_inputs: int) -> None:
    """pnnx can drop the inputs the network does not use (an observation's key the policy ignores) and numbers the others
    anew: give every input its blob in<position> back, the unused ones read by no layer."""
    lines = ncnn_param_path.read_text().splitlines()
    present = [line.split()[4] for line in lines[2:] if line.split()[:1] == ['Input']]
    if sorted(present) == sorted(f'in{index}' for index in range(number_of_inputs)):
        return  # all there (some pnnx builds keep the unused ones)
    if sorted(present) != sorted(f'in{index}' for index in range(len(used))):
        raise RuntimeError(f'ncnn export: the inputs {present} in {ncnn_param_path}, {len(used)} expected')
    names = {f'in{index}': f'in{position}' for index, position in enumerate(used)}
    layers = []
    for line in lines[2:]:
        tokens = line.split()
        if tokens:
            last_blob = 4 + int(tokens[2]) + int(tokens[3])
            tokens[4:last_blob] = [names.get(blob, blob) for blob in tokens[4:last_blob]]
            if tokens[0] == 'Input':
                tokens[1] = tokens[4]
            layers.append(' '.join(tokens))
    unused = [f'in{position}' for position in range(number_of_inputs) if position not in used]
    number_layers, number_blobs = (int(count) + len(unused) for count in lines[1].split())
    added = [f'Input {blob} 0 1 {blob}' for blob in unused]
    ncnn_param_path.write_text('\n'.join([lines[0], f'{number_layers} {number_blobs}', *added, *layers]) + '\n')


def _pnnx_shapes(shapes: list[tuple[int, ...]]) -> str:
    return ','.join('[' + ','.join(str(size) for size in shape) + ']f32' for shape in shapes)


def _convert(network: PolicyNetwork, arguments: tuple, ncnn_param_path: Path, ncnn_bin_path: Path) -> None:
    """PyTorch -> TorchScript -> the pnnx program -> ncnn. The program is run here rather than by pnnx.export, which
    imports the Python file the program writes: when the program crashes, that file is cut short and the error says
    nothing of the crash."""
    import pnnx

    # The program runs in a temporary folder: absolute paths.
    ncnn_param_path, ncnn_bin_path = ncnn_param_path.resolve(), ncnn_bin_path.resolve()
    shapes = [tuple(tensor.shape) for tensor in arguments]
    pnnx_shapes = ['inputshape=' + _pnnx_shapes(shapes)]
    variable = {name for group in variable_size_inputs(network.module) for name in group}
    if variable:
        # A second example of another size: pnnx keeps free the dimensions that differ, else it writes the first
        # example's in the graph (even where the network says -1).
        other_shapes = [
            (shape[0], shape[1] + 1, *shape[2:]) if name in variable else shape
            for name, shape in zip(network.input_names, shapes, strict=True)
        ]
        pnnx_shapes.append('inputshape2=' + _pnnx_shapes(other_shapes))
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary = Path(temporary_directory)
        with torch.no_grad():
            traced = torch.jit.trace(network, arguments)
            traced.save(str(temporary / 'policy.pt'))
        completed = subprocess.run(
            [
                pnnx.EXEC_PATH, str(temporary / 'policy.pt'), *pnnx_shapes, 'device=cpu', 'fp16=0',
                'pnnxparam=' + str(temporary / 'policy.pnnx.param'), 'pnnxbin=' + str(temporary / 'policy.pnnx.bin'),
                'pnnxpy=' + str(temporary / 'policy_pnnx.py'), 'pnnxonnx=' + str(temporary / 'policy.pnnx.onnx'),
                'ncnnparam=' + str(ncnn_param_path), 'ncnnbin=' + str(ncnn_bin_path),
                'ncnnpy=' + str(temporary / 'policy_ncnn.py'),
            ],
            cwd=temporary,
            capture_output=True,
            text=True,
        )
    if completed.returncode != 0 or not ncnn_param_path.is_file() or not ncnn_bin_path.is_file():
        last_lines = '\n'.join((completed.stdout + completed.stderr).strip().splitlines()[-5:])
        raise ValueError(
            f'ncnn export of {type(network.module).__qualname__}: pnnx failed (exit code {completed.returncode}), '
            f'its last lines:\n{last_lines}'
        )
    _restore_unused_inputs(ncnn_param_path, _used_inputs(traced, len(arguments)), len(arguments))


def write_ncnn(module: RLModule, directory: Path) -> list[str]:
    """Write the ncnn files of ``module`` into ``directory``, check them; returns their names."""
    # pip pnnx is CPU only.
    module = copy.deepcopy(module).cpu().eval()
    kept_state_paths = action_state_paths(module)
    network = PolicyNetwork(module, deterministic_action=False, kept_state_paths=kept_state_paths).eval()
    example = network.example_inputs(batch_size=1, seed=0)
    # In float32, whatever their type: ncnn has nothing else (a cast back would be a layer ncnn has not).
    arguments = tuple(torch.from_numpy(example[name]).float() for name in network.input_names)
    ncnn_param_path = directory / PARAMETERS_FILE_NAME
    ncnn_bin_path = directory / WEIGHTS_FILE_NAME
    _convert(network, arguments, ncnn_param_path, ncnn_bin_path)
    unconverted = _unconverted_operations(ncnn_param_path)
    if unconverted:
        raise ValueError(f'ncnn export of {type(module).__qualname__}: no ncnn layer for {unconverted}')
    blobs = set(ncnn_param_path.read_text().split())
    inputs = [
        {'blob': 'in' + str(index), 'name': name, 'shape': list(example[name].shape[1:])}
        for index, name in enumerate(network.input_names)
    ]
    outputs = [{'blob': 'out' + str(index), 'name': name} for index, name in enumerate(network.output_names)]
    for entry in inputs + outputs:
        if entry['blob'] not in blobs:
            raise RuntimeError(f'ncnn export: blob "{entry["blob"]}" ({entry["name"]}) missing from {ncnn_param_path}')
    verify_ncnn(ncnn_param_path, ncnn_bin_path, module, kept_state_paths)
    variable = variable_size_inputs(module)
    if variable:
        verify_variable_sizes(ncnn_param_path, ncnn_bin_path, module)
        for entry in inputs:
            if any(entry['name'] in group for group in variable):
                entry['variable_size'] = True
    layers, weights = describe_ncnn_graph(ncnn_param_path, ncnn_bin_path, {entry['blob']: entry['shape'] for entry in inputs})
    description = {
        'inputs': inputs,
        'outputs': outputs,
        'is_stateful': bool(network.state_paths),
        'actions': action_layout(module.action_space),
        'layers': layers,
        'weights': weights,
    }
    with open(directory / DESCRIPTION_FILE_NAME, 'w') as file:
        json.dump(description, file, indent=4)
    return [PARAMETERS_FILE_NAME, WEIGHTS_FILE_NAME, DESCRIPTION_FILE_NAME]
