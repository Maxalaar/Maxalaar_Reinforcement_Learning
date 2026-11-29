"""Log into MLflow (experiments/mlflow.db) the iterations of trainings their run lacks: trainings made before MLflow,
or resumed (Tune restores a resumed training's callbacks from its first start). Safe to run again: only what is
missing is added (monitoring/mlflow_tracking.py).

From the repository whose experiments/ to read (the working directory):
    python ../Maxalaar_Reinforcement_Learning/scripts/synchronize_mlflow.py                  # every training
    python ../Maxalaar_Reinforcement_Learning/scripts/synchronize_mlflow.py experiments/<experimentation>
    python ../Maxalaar_Reinforcement_Learning/scripts/synchronize_mlflow.py experiments/.../base/version_4
"""

import argparse
from pathlib import Path

from maxalaar_reinforcement_learning.monitoring.mlflow_tracking import DEFAULT_STORE_PATH, synchronize_training


def versions_below(path: Path) -> list[Path]:
    """The training versions (folders version_N holding a trial's result.json) at or below ``path``."""
    found = [path] if path.name.startswith('version_') else sorted(path.rglob('version_*'))
    return [version for version in found if version.is_dir() and any(version.glob('*/result.json'))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', type=Path, nargs='*', default=[Path('experiments')], help='Trainings or folders of them')
    parser.add_argument('--store', type=Path, default=DEFAULT_STORE_PATH, help='The MLflow SQLite store')
    arguments = parser.parse_args()

    versions = sorted({version.resolve() for path in arguments.paths for version in versions_below(path)})
    if not versions:
        raise SystemExit('No training below ' + ', '.join(str(path) for path in arguments.paths))
    for version in versions:
        print(f'{version}: {synchronize_training(version, arguments.store)} iterations added', flush=True)
