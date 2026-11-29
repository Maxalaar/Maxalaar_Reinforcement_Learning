"""The trainings' curves on one page, in the browser (Trackio, Hugging Face): a few chosen curves, every version of an
experimentation on each, light theme.

Run it with any python, from the repository whose experiments/ to show:
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring_v2.py                       # the one trained last
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring_v2.py one_versus_one_ppo    # another experimentation
It runs itself again in the conda environment Trackio_Interface when its python has no trackio (created once by
conda create -n Trackio_Interface python=3.13 && conda activate Trackio_Interface && pip install trackio==0.45.1).

What it does:
    1. reads the result.json of every training in experiments/ (only what changed since the last time) and writes the
       chosen curves (CURVES) into experiments/trackio/, one Trackio project per experimentation, one run per
       training version;
    2. starts the Trackio dashboard and opens it on that experimentation, light theme. Ctrl+C stops it.
"""

import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ENVIRONMENT = 'Trackio_Interface'
EXPERIMENTS = Path('experiments')
STORE = EXPERIMENTS / 'trackio'
STATE_FILE = STORE / 'imported.json'


def _python_with_trackio() -> str:
    """The python of the conda environment Trackio_Interface."""
    try:
        listing = json.loads(subprocess.run(['conda', 'env', 'list', '--json'], capture_output=True, text=True, check=True).stdout)
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f'trackio is not installed here and conda is not found ({error})')
    for environment in listing['envs']:
        python = Path(environment) / 'bin' / 'python'
        if Path(environment).name == ENVIRONMENT and python.exists():
            return str(python)
    raise SystemExit(
        f'No conda environment {ENVIRONMENT}: conda create -n {ENVIRONMENT} python=3.13 && conda activate {ENVIRONMENT} '
        f'&& pip install trackio==0.45.1'
    )


# Trackio keeps its data where TRACKIO_DIR says, read when it is imported.
os.environ['TRACKIO_DIR'] = str(STORE.resolve())
try:
    import trackio  # noqa: F401
except ImportError:
    python = _python_with_trackio()
    os.execv(python, [python, os.path.abspath(__file__), *sys.argv[1:]])


def _policy_metrics(result: dict) -> dict:
    """The learner metrics of the (first) policy."""
    learners = result.get('learners', {})
    for name, values in learners.items():
        if name != '__all_modules__' and isinstance(values, dict):
            return values
    return {}


def curves(result: dict) -> dict:
    """The chosen curves of a Tune result, named by section ('critic/explained_variance')."""
    policy = _policy_metrics(result)
    runners = result.get('env_runners', {})
    chosen = {
        'learning/entropy': policy.get('entropy'),
        'learning/policy_loss': policy.get('policy_loss'),
        'learning/kullback_leibler': policy.get('mean_kl_loss'),
        'critic/explained_variance': policy.get('vf_explained_var'),
        'critic/loss': policy.get('vf_loss'),
        'games/length': runners.get('episode_len_mean'),
        'games/victory_rate': runners.get('victory_rate'),
        'games/defeat_rate': runners.get('defeat_rate'),
        'speed/seconds_per_iteration': result.get('time_this_iter_s'),
    }
    victory, defeat = runners.get('victory_rate'), runners.get('defeat_rate')
    if isinstance(victory, (int, float)) and isinstance(defeat, (int, float)):
        chosen['games/draw_rate'] = 1.0 - victory - defeat
    for key, value in result.get('champion', {}).items():
        chosen[f'champion/{key}'] = value
    return {key: float(value) for key, value in chosen.items() if isinstance(value, (int, float)) and math.isfinite(value)}


def trainings() -> list[Path]:
    """Every training version of experiments/: experiments/<experimentation>/reinforcement_learning/<training>/version_N,
    curriculum stages included."""
    return sorted({result.parent.parent for result in EXPERIMENTS.rglob('result.json') if result.parent.parent.name.startswith('version_')})


def names(version: Path) -> tuple[str, str]:
    """(project, run) of a training version; a curriculum stage's run carries its curriculum version."""
    project = version.parents[2].name
    run = f'{version.parent.name}/{version.name}'
    if version.parents[3].name.startswith('version_'):
        run = f'{version.parents[3].name}/{run}'
    return project, run


def results(version: Path, after: int) -> list[dict]:
    """The results past iteration ``after``, the last report of each iteration kept (a resumed training reports again
    the iterations after its checkpoint)."""
    by_iteration = {}
    for result_file in sorted(version.glob('*/result.json')):
        with open(result_file) as file:
            for line in file:
                if line.strip():
                    result = json.loads(line)
                    if result['training_iteration'] > after:
                        by_iteration[int(result['training_iteration'])] = result
    return [by_iteration[iteration] for iteration in sorted(by_iteration)]


def synchronize() -> dict:
    """Writes what changed into Trackio; returns the state: version -> size of its result files, last iteration, project,
    time of its last result."""
    from trackio.sqlite_storage import SQLiteStorage

    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    for version in trainings():
        key = str(version.resolve())
        size = sum(path.stat().st_size for path in version.glob('*/result.json'))
        known = state.get(key, {})
        if known.get('size') == size:
            continue
        project, run = names(version)
        new = results(version, known.get('iteration', 0))
        if new:
            SQLiteStorage.bulk_log(
                project,
                run,
                [curves(result) for result in new],
                steps=[int(result['training_iteration']) for result in new],
                timestamps=[datetime.fromtimestamp(result.get('timestamp', 0), timezone.utc).isoformat() for result in new],
            )
            print(f'{project} {run}: {len(new)} iterations added', flush=True)
        state[key] = {
            'size': size,
            'iteration': new[-1]['training_iteration'] if new else known.get('iteration', 0),
            'project': project,
            'time': new[-1].get('timestamp', 0) if new else known.get('time', 0),
        }
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=1))
    return state


if __name__ == '__main__':
    import argparse
    import time
    import webbrowser

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experimentation', nargs='?', help='The experimentation to show (default: the one trained last)')
    arguments = parser.parse_args()
    os.environ.setdefault('DISPLAY', ':0')
    if not EXPERIMENTS.is_dir():
        raise SystemExit(f'No experiments/ in {Path.cwd()}: run it from the repository whose trainings to show')

    state = synchronize()
    projects = {entry['project'] for entry in state.values()}
    project = arguments.experimentation or max(state.values(), key=lambda entry: entry['time'])['project']
    if project not in projects:
        raise SystemExit(f'No experimentation {project!r}; there are: {", ".join(sorted(projects))}')

    server, local_url, _, _ = trackio.show(project=project, open_browser=False, block_thread=False)
    page = local_url.rstrip('/') + f'/?project={project}&__theme=light'
    webbrowser.open_new(page)
    print(f'\n{page}\nCtrl+C to stop.', flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.close(verbose=False)
        print('\nStopped.')
