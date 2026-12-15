"""The ONNX of an exported policy (export/policy_export.py): observation (and state) -> deterministic action (and next
state), free batch size, checked against PyTorch."""

from pathlib import Path

import torch

from maxalaar_reinforcement_learning.export.policy_export import PolicyNetwork, same_outputs


def write_onnx(network: PolicyNetwork, onnx_file_path: Path) -> list[str]:
    """Write ``network`` to ``onnx_file_path``, check it; returns its file name."""
    example = network.example_inputs(batch_size=4, seed=0)
    batch_size = torch.export.Dim('batch_size', min=1, max=1 << 20)
    with torch.no_grad():
        program = torch.onnx.export(
            network,
            tuple(torch.from_numpy(example[name]) for name in network.input_names),
            input_names=network.input_names,
            output_names=network.output_names,
            dynamic_shapes=(tuple({0: batch_size} for _ in network.input_names),),
            dynamo=True,
            verbose=False,
        )
    program.save(str(onnx_file_path))
    check_onnx(onnx_file_path, network)
    return [onnx_file_path.name]


def check_onnx(onnx_file_path: Path, network: PolicyNetwork, number_steps: int = 3) -> None:
    """The ONNX outputs equal PyTorch's, for batches of 1 and 33, over consecutive steps (each feeding back its own
    state, for a recurrent module)."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_file_path), providers=['CPUExecutionProvider'])
    for batch_size, seed in ((1, 1), (33, 2)):
        pytorch_inputs = network.example_inputs(batch_size, seed)
        onnx_inputs = dict(pytorch_inputs)
        for step in range(number_steps if network.state_paths else 1):
            expected = network.run(pytorch_inputs)
            obtained = dict(zip(network.output_names, session.run(network.output_names, onnx_inputs)))
            for name in network.output_names:
                if not same_outputs(expected[name], obtained[name]):
                    raise ValueError(
                        f"{onnx_file_path}: the ONNX output {name} differs from PyTorch's (batch of {batch_size}, step {step})"
                    )
            pytorch_inputs = network.next_inputs(pytorch_inputs, expected, seed + 100 + step)
            onnx_inputs = network.next_inputs(onnx_inputs, obtained, seed + 100 + step)
