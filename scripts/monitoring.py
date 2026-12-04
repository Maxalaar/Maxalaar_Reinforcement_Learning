"""Every training of a project on one page, in the browser (Trackio, Hugging Face), light theme.

Run it with any python, from the folder of the project whose trainings to show (the one holding experiments/):
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py
It runs itself again in the conda environment Trackio_Interface when its python has no trackio (created once by
conda create -n Trackio_Interface python=3.13 && conda activate Trackio_Interface && pip install trackio==0.45.1).

What it does:
    1. reads the result.json of every training in experiments/ (only what changed since the last time) and writes its
       curves into Trackio's cache, ~/.cache/trackio/<project folder>/: one Trackio project for the whole folder, one
       run per training version, named by its path in experiments/ (<experimentation>/<training>/version_N);
    2. starts the Trackio dashboard and opens it: every training on each curve, ticked or not in the list of runs.
       Ctrl+C stops it;
    3. reads experiments/ again every --refresh_seconds (60 by default): a running training's curves follow.
The trainings of other machines are there too once received by scripts/synchronize_experiments.py.
With --share, the dashboard also gets a public address (https://<random>.gradio.live, Trackio's tunnel through Hugging
Face's share servers, about a week long, a new one at each start): whoever has it sees the curves, from anywhere. The
address printed is the one without the write token.

The curves:
    - those of every reinforcement learning (common_curves()): sections learning, episode and performance;
    - those of the project, when it has a monitoring/curves.py: a variable curves, curve name -> function of a training
      iteration's result (a line of result.json) giving a number or None. The part of a name before "/" is its section
      of the page. Plain python: it runs here, without the project's packages.
"""

import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ENVIRONMENT = 'Trackio_Interface'
EXPERIMENTS = Path('experiments')
PROJECT_CURVES = Path('monitoring') / 'curves.py'
# Trackio's cache, out of experiments/ (which holds only results, shared by synchronize_experiments.py): rebuilt
# from the result.json files when missing.
STORE = Path.home() / '.cache' / 'trackio' / Path.cwd().name
STATE_FILE = STORE / 'imported.json'
# How the trainings are laid out in Trackio: changed, everything is read again (with the curves' definition).
LAYOUT = 'one project per folder, one run per training version named by its path in experiments/'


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
    for name, values in result.get('learners', {}).items():
        if name != '__all_modules__' and isinstance(values, dict):
            return values
    return {}


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def common_curves(result: dict) -> dict:
    """The curves of every reinforcement learning, from a training iteration's result, by section ('learning/entropy')."""
    policy = _policy_metrics(result)
    runners = result.get('env_runners', {})
    seconds = _number(result.get('time_this_iter_s'))
    steps = _number(runners.get('num_env_steps_sampled'))
    chosen = {
        'learning/entropy': policy.get('entropy'),
        'learning/policy_loss': policy.get('policy_loss'),
        'learning/kullback_leibler': policy.get('mean_kl_loss'),
        'learning/critic_explained_variance': policy.get('vf_explained_var'),
        'learning/critic_loss': policy.get('vf_loss'),
        'episode/score': runners.get('episode_return_mean'),
        'episode/length': runners.get('episode_len_mean'),
        'performance/seconds_per_iteration': seconds,
        'performance/environment_steps_per_second': steps / seconds if steps and seconds else None,
        # The machine's memory used, desktop included: Ray's memory monitor kills a worker beyond
        # ray_memory_usage_threshold.
        'performance/memory_used_percent': result.get('perf', {}).get('ram_util_percent'),
    }
    return {key: number for key, value in chosen.items() if (number := _number(value)) is not None}


def project_curves() -> dict:
    """The project's monitoring/curves.py (curve name -> function of a result), if it has one."""
    if not PROJECT_CURVES.exists():
        return {}
    namespace: dict = {}
    exec(compile(PROJECT_CURVES.read_text(), str(PROJECT_CURVES), 'exec'), namespace)
    return namespace['curves']


def all_curves(result: dict, extra: dict) -> dict:
    chosen = common_curves(result)
    for name, function in extra.items():
        number = _number(function(result))
        if number is not None:
            chosen[name] = number
    return chosen


def trainings() -> list[Path]:
    """Every training version of experiments/ (a folder version_N holding a trial's result.json), curriculum stages
    included."""
    return sorted({result.parent.parent for result in EXPERIMENTS.rglob('result.json') if result.parent.parent.name.startswith('version_')})


def run_name(version: Path) -> str:
    """A training version's path in experiments/, without the reinforcement_learning folders:
    combined_arms_self_play_ppo/base/version_4."""
    return '/'.join(part for part in version.relative_to(EXPERIMENTS).parts if part != 'reinforcement_learning')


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


def synchronize(project: str) -> list[str]:
    """Writes into Trackio what changed in experiments/; returns the runs."""
    from trackio.sqlite_storage import SQLiteStorage

    extra = project_curves()
    definition = hashlib.sha256(
        (LAYOUT + inspect.getsource(common_curves) + (PROJECT_CURVES.read_text() if PROJECT_CURVES.exists() else '')).encode()
    ).hexdigest()
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    if state.get('definition') != definition:
        shutil.rmtree(STORE, ignore_errors=True)
        state = {}
    state['definition'] = definition
    known_trainings = state.setdefault('trainings', {})
    runs = []
    for version in trainings():
        run = run_name(version)
        runs.append(run)
        size = sum(path.stat().st_size for path in version.glob('*/result.json'))
        known = known_trainings.get(run, {})
        if known.get('size') == size:
            continue
        new = results(version, known.get('iteration', 0))
        if new:
            SQLiteStorage.bulk_log(
                project,
                run,
                [all_curves(result, extra) for result in new],
                steps=[int(result['training_iteration']) for result in new],
                timestamps=[datetime.fromtimestamp(result.get('timestamp', 0), timezone.utc).isoformat() for result in new],
            )
            print(f'{run}: {len(new)} iterations added', flush=True)
        known_trainings[run] = {'size': size, 'iteration': new[-1]['training_iteration'] if new else known.get('iteration', 0)}
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=1))
    return runs


if __name__ == '__main__':
    import argparse
    import time
    import webbrowser

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--share', action='store_true', help='also a public address (gradio.live), for another computer')
    parser.add_argument('--refresh_seconds', type=float, default=60.0, help='how often experiments/ is read again')
    arguments = parser.parse_args()
    os.environ.setdefault('DISPLAY', ':0')
    if not EXPERIMENTS.is_dir():
        raise SystemExit(f'No experiments/ in {Path.cwd()}: run it from the folder of the project whose trainings to show')

    project = Path.cwd().name
    runs = synchronize(project)
    if not runs:
        raise SystemExit('No training in experiments/')
    print(f'{project}: {len(runs)} trainings\n  ' + '\n  '.join(runs), flush=True)

    server, local_url, share_url, _ = trackio.show(
        project=project, open_browser=False, block_thread=False, share=arguments.share
    )
    query = f'/?project={project}&__theme=light'
    page = local_url.rstrip('/') + query
    if arguments.share:
        if not share_url:
            server.close(verbose=False)
            raise SystemExit('No public address: Trackio could not open its tunnel')
        print(f'\nPublic address (whoever has it sees the curves):\n{share_url.rstrip("/")}{query}', flush=True)
    else:
        webbrowser.open_new(page)
    print(f'\n{page}\nCtrl+C to stop.', flush=True)
    try:
        last_read = time.monotonic()
        while True:
            time.sleep(1)
            if time.monotonic() - last_read >= arguments.refresh_seconds:
                synchronize(project)
                last_read = time.monotonic()
    except KeyboardInterrupt:
        server.close(verbose=False)
        print('\nStopped.', flush=True)
        # Without waiting for Trackio's threads, whose teardown at the interpreter's exit can crash (core dumped).
        os._exit(0)
