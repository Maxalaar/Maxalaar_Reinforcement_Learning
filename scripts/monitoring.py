"""The trainings' curves in the browser, in one command (MLflow; monitoring/mlflow_tracking.py).

    1. adds to experiments/mlflow.db the iterations of every training it lacks (scripts/synchronize_mlflow.py);
    2. starts the MLflow web interface from the conda environment MLflow_Interface (the full mlflow; created once by
       conda create -n MLflow_Interface python=3.13 && conda activate MLflow_Interface && pip install mlflow==3.17.2);
    3. opens the browser: the experiment's runs (one per training version), then one tab per curve of CURVES with every
       version of the experiment on it.
Ctrl+C stops the interface.

From the repository whose experiments/ to show, in its training environment (./run.sh activates it):
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py                    # the latest trained
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py combined_arms_self_play_ppo
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import quote

from maxalaar_reinforcement_learning.monitoring.mlflow_tracking import (
    DEFAULT_STORE_PATH,
    LAST_RESULT_TIME_TAG,
    synchronize_training,
    tracking_uri,
)

INTERFACE_ENVIRONMENT = 'MLflow_Interface'
# One tab each: the metrics to plot together, by the end of their name ('champion/': its start).
CURVES = [
    ('/entropy',),
    ('/vf_explained_var',),
    ('/vf_loss',),
    ('env_runners/episode_len_mean',),
    ('env_runners/victory_rate', 'env_runners/defeat_rate'),
    ('champion/',),
    ('time_this_iter_s',),
]


def matches(name: str, pattern: str) -> bool:
    return name.startswith(pattern) if pattern.endswith('/') else name.endswith(pattern)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.bind(('127.0.0.1', 0))
        return connection.getsockname()[1]


def interface_executable() -> Path:
    """The mlflow of the conda environment MLflow_Interface."""
    listing = json.loads(subprocess.run(['conda', 'env', 'list', '--json'], capture_output=True, text=True, check=True).stdout)
    for environment in listing['envs']:
        if Path(environment).name == INTERFACE_ENVIRONMENT and (Path(environment) / 'bin' / 'mlflow').exists():
            return Path(environment) / 'bin' / 'mlflow'
    raise SystemExit(
        f'No conda environment {INTERFACE_ENVIRONMENT} with mlflow: conda create -n {INTERFACE_ENVIRONMENT} python=3.13 '
        f'&& conda activate {INTERFACE_ENVIRONMENT} && pip install mlflow==3.17.2'
    )


def synchronize(experiments: Path, store: Path) -> None:
    versions = sorted({result.parent.parent for result in experiments.glob('*/reinforcement_learning/*/version_*/*/result.json')})
    for version in versions:
        added = synchronize_training(version, store)
        if added:
            print(f'MLflow: {added} iterations added from {version.relative_to(experiments)}', flush=True)


def wait_until_ready(port: int, process: subprocess.Popen, timeout: float = 120) -> None:
    start = time.time()
    while time.time() - start < timeout:
        if process.poll() is not None:
            raise SystemExit(f'The MLflow interface stopped (code {process.returncode})')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit(f'The MLflow interface did not answer within {timeout:.0f} s')


def metric_page(port: int, experiment_id: str, run_ids: list, keys: list) -> str:
    """The MLflow page plotting ``keys`` for ``run_ids`` against the training iteration."""
    parameters = {
        'runs': json.dumps(run_ids),
        'metric': quote(json.dumps(keys[0])),
        'experiments': json.dumps([experiment_id]),
        'plot_metric_keys': quote(json.dumps(keys)),
        'plot_layout': '{}',
        'x_axis': 'step',
        'y_axis_scale': 'linear',
        'line_smoothness': '1',
        'show_point': 'false',
        'deselected_curves': '[]',
        'last_linear_y_axis_range': '[]',
    }
    return f'http://127.0.0.1:{port}/#/metric?' + '&'.join(f'{key}={value}' for key, value in parameters.items())


def pages(port: int, store: Path, experimentation: str | None) -> list[str]:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri(store))
    experiments = [experiment for experiment in client.search_experiments() if experiment.name != 'Default']
    if experimentation is not None:
        experiments = [experiment for experiment in experiments if experiment.name == experimentation]
        if not experiments:
            raise SystemExit(f'No MLflow experiment {experimentation!r}')
    if not experiments:
        raise SystemExit('No training in MLflow yet')
    def latest_result(experiment) -> int:
        runs = client.search_runs([experiment.experiment_id])
        return max((int(run.data.tags.get(LAST_RESULT_TIME_TAG, 0)) for run in runs), default=0)

    experiment = max(experiments, key=latest_result)
    runs = client.search_runs([experiment.experiment_id], order_by=['attributes.run_name ASC'])
    print(f'Experiment {experiment.name}: {", ".join(run.info.run_name for run in runs)}', flush=True)
    run_ids = [run.info.run_id for run in runs]
    names = sorted({key for run in runs for key in run.data.metrics})
    opened = [f'http://127.0.0.1:{port}/#/experiments/{experiment.experiment_id}']
    for endings in CURVES:
        keys = [name for name in names if any(matches(name, pattern) for pattern in endings)]
        if keys:
            opened.append(metric_page(port, experiment.experiment_id, run_ids, keys))
    return opened


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experimentation', nargs='?', help='The experimentation to show (default: the one trained last)')
    parser.add_argument('--no_synchronization', action='store_true', help='Show the store as it is')
    arguments = parser.parse_args()
    os.environ.setdefault('DISPLAY', ':0')

    store = DEFAULT_STORE_PATH
    if not arguments.no_synchronization:
        synchronize(Path('experiments'), store)
    if not store.exists():
        raise SystemExit(f'No MLflow store at {store.resolve()}: no training found in experiments/')

    port = free_port()
    environment = {**os.environ, 'MLFLOW_DISABLE_AGENT_HINT': '1'}
    process = subprocess.Popen(
        [str(interface_executable()), 'ui', '--backend-store-uri', tracking_uri(store), '--host', '127.0.0.1', '--port', str(port)],
        env=environment,
        # Its own process group: Ctrl+C reaches this script only, which stops it.
        start_new_session=True,
    )
    try:
        wait_until_ready(port, process)
        urls = pages(port, store, arguments.experimentation)
        webbrowser.open_new(urls[0])
        for url in urls[1:]:
            webbrowser.open_new_tab(url)
        print(f'\nMLflow: http://127.0.0.1:{port}  ({len(urls)} tabs opened). Ctrl+C to stop.', flush=True)
        process.wait()
    except KeyboardInterrupt:
        print('\nStopping the MLflow interface.')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    sys.exit(0)
