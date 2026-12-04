"""Shares the results of experiments/ with the other machines, through a private Hugging Face dataset repository.

Run it from the folder of the project (the one holding experiments/), in an environment with the "synchronization"
extra (pip install -e ".[synchronization]"), once logged in (hf auth login, a token with write access):
    python ../Maxalaar_Reinforcement_Learning/scripts/synchronize_experiments.py
It sends what changed here and receives what changed elsewhere: curves, parameters, failures, exported policies and
evaluations, not the rest of the checkpoints (synchronization/experiments_synchronization.py). The repository has the
layout of experiments/, one folder per machine (experiments/<machine>/...): this machine's is sent, the others' received. The monitoring page (scripts/monitoring.py) then shows the trainings of every
machine.
"""

import argparse
import sys
from pathlib import Path

from maxalaar_reinforcement_learning.synchronization.experiments_synchronization import synchronize

EXPERIMENTS = Path('experiments')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--repository',
        default=None,
        help='the Hugging Face dataset repository, "namespace/name" or "name" in the account logged in; by default '
        '<account>/<project folder>_experiments',
    )
    parser.add_argument('--machine', default=None, help="this machine's folder in experiments/, its host name in lower case by default")
    parser.add_argument('--dry_run', action='store_true', help='only show what would be sent and received')
    arguments = parser.parse_args()
    if not EXPERIMENTS.is_dir():
        raise SystemExit(f'No experiments/ in {Path.cwd()}: run it from the folder of the project')

    plan = synchronize(EXPERIMENTS, arguments.repository, arguments.dry_run, arguments.machine)
    verb = 'would be ' if arguments.dry_run else ''
    for title, paths in (('sent', plan.send), ('received', plan.receive)):
        print(f'{len(paths)} files {verb}{title}')
        for path in paths:
            print(f'  {path}')
    if plan.collisions:
        print(f'{len(plan.collisions)} files changed on both sides, left as they are:')
        for path in plan.collisions:
            print(f'  {path}')
        sys.exit(1)
