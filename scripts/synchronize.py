"""Shares the results of experiments/: with the other machines through a private Hugging Face dataset repository, and
the curves of this machine's trainings online, on Weights & Biases. Again every --period_seconds, until Ctrl+C.

Run it from the folder of the project (the one holding experiments/), in an environment with the "synchronization"
extra (pip install -e ".[synchronization]"), once logged in on both (hf auth login, a token with write access; wandb
login):
    python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py           # every 10 minutes
    python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py --once    # one time
Left running without a screen: nohup python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py > <log> 2>&1 &

Each time:
    1. Hugging Face (synchronization/hugging_face.py): sends what changed here and receives what changed elsewhere:
       curves, parameters, failures, exported policies and evaluations, not the rest of the checkpoints. The repository
       has the layout of experiments/, one folder per machine (experiments/<machine>/...): this machine's is sent, the
       others' received. A copy of each machine: what is deleted here (Tune's purged checkpoints, a training version)
       is deleted there, and the others' deletions here. The page here (scripts/monitoring.py) then shows the trainings
       of every machine;
    2. Weights & Biases (synchronization/weights_and_biases.py): sends the new iterations of this machine's trainings to
       the project named like the project folder, the same curves as the page here, and deletes the runs of its
       training versions deleted here. Every machine can run it.
A failure (network, an account not logged in) is printed and tried again the next time; with --once, it ends the
script with an error.
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

from maxalaar_reinforcement_learning.synchronization import hugging_face, weights_and_biases

EXPERIMENTS = Path('experiments')


def _print(text: str) -> None:
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {text}', flush=True)


def synchronize_hugging_face(arguments) -> bool:
    """True when it went well."""
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()  # its bars would fill the log of a synchronization left running
    plan = hugging_face.synchronize(EXPERIMENTS, arguments.repository, arguments.dry_run, arguments.machine)
    verb = 'would be ' if arguments.dry_run else ''
    _print(
        f'Hugging Face: {len(plan.send)} files {verb}sent, {len(plan.receive)} {verb}received, '
        f'{len(plan.delete_there)} {verb}deleted there, {len(plan.delete_here)} {verb}deleted here'
    )
    if arguments.dry_run:
        for title, paths in (
            ('sent', plan.send),
            ('received', plan.receive),
            ('deleted there', plan.delete_there),
            ('deleted here', plan.delete_here),
        ):
            for path in paths:
                print(f'  {title}: {path}')
    return True


def synchronize_weights_and_biases(arguments) -> bool:
    sending = weights_and_biases.send(arguments.project, arguments.machine, arguments.dry_run)
    verb = 'would be ' if arguments.dry_run else ''
    if sending.deleted:
        _print(f'Weights & Biases: the curves changed, {len(sending.deleted)} runs {verb}deleted and sent again')
    if sending.removed:
        _print(f'Weights & Biases: {len(sending.removed)} runs {verb}deleted, their training no longer here:')
        for run in sending.removed:
            print(f'  {run}')
    _print(f'Weights & Biases: {sum(sending.sent.values())} iterations {verb}sent ({sending.page})')
    for run, iterations in sending.sent.items():
        print(f'  {run}: {iterations}')
    return True


def synchronize(arguments) -> bool:
    """Both, each whatever the other did; True when both went well."""
    succeeded = True
    for step in (synchronize_hugging_face, synchronize_weights_and_biases):
        try:
            succeeded &= step(arguments)
        except Exception:
            _print(f'{step.__name__} failed, tried again the next time:')
            traceback.print_exc()
            sys.stderr.flush()
            succeeded = False
    return succeeded


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--period_seconds', type=float, default=600.0, help='how often it synchronizes')
    parser.add_argument('--once', action='store_true', help='synchronize one time, then stop')
    parser.add_argument('--dry_run', action='store_true', help='only show what would be sent and received (one time)')
    parser.add_argument(
        '--repository',
        default=None,
        help='the Hugging Face dataset repository, "namespace/name" or "name" in the account logged in; by default '
        '<account>/<project folder>_experiments',
    )
    parser.add_argument('--project', default=None, help='the Weights & Biases project, the project folder by default')
    parser.add_argument('--machine', default=None, help="this machine's folder in experiments/, its host name in lower case by default")
    arguments = parser.parse_args()
    if not EXPERIMENTS.is_dir():
        raise SystemExit(f'No experiments/ in {Path.cwd()}: run it from the folder of the project')

    if arguments.once or arguments.dry_run:
        sys.exit(0 if synchronize(arguments) else 1)
    try:
        while True:
            started = time.monotonic()
            synchronize(arguments)
            time.sleep(max(0.0, arguments.period_seconds - (time.monotonic() - started)))
    except KeyboardInterrupt:
        _print('Stopped.')
