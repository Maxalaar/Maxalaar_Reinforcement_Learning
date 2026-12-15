"""Export the policies of existing checkpoints, as a training does at each checkpoint with
export_policies_at_checkpoint: <checkpoint>/policies/<policy>/policy.json and the files of each format
(export/policy_export.py): policy.onnx (onnx, the default) and policy.ncnn.param, .bin, .json (ncnn).

    python scripts/export_policies.py experiments/<machine>/<experimentation> [--formats onnx ncnn]

To do while the code the checkpoints were made with still loads them. Every checkpoint below the given paths (a
folder with rllib_checkpoint.json and learner_group/) is exported, an already exported one again.
"""

import argparse
from pathlib import Path

from maxalaar_reinforcement_learning.checkpoints.get_checkpoint_algorithm_configuration import (
    get_checkpoint_algorithm_configuration,
)
from maxalaar_reinforcement_learning.export.policy_export import FORMATS, export_checkpoint_policies


def checkpoints_below(path: Path) -> list[Path]:
    found = path.rglob('rllib_checkpoint.json') if path.is_dir() else []
    return sorted(
        file.parent for file in [*found, path / 'rllib_checkpoint.json']
        if file.is_file() and (file.parent / 'learner_group').is_dir()
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', type=Path, nargs='+', help='Checkpoints, or folders searched for checkpoints.')
    parser.add_argument('--formats', nargs='+', choices=FORMATS, default=['onnx'], help='onnx by default')
    arguments = parser.parse_args()

    checkpoints = sorted({checkpoint for path in arguments.paths for checkpoint in checkpoints_below(path.resolve())})
    if not checkpoints:
        raise SystemExit('No checkpoint below ' + ', '.join(str(path) for path in arguments.paths))
    for checkpoint in checkpoints:
        environment_configuration = get_checkpoint_algorithm_configuration(checkpoint).env_config
        information = {'environment_configuration': environment_configuration}
        for directory in export_checkpoint_policies(checkpoint, information, tuple(arguments.formats)):
            print('Exported ' + str(directory))
