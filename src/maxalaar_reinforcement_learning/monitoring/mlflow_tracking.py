"""The trainings' curves in MLflow: one MLflow experiment per experimentation, one run per training version.

A local SQLite store, experiments/mlflow.db (relative to the working directory, as experiments/), shown by
`mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db` (scripts/monitoring.py). Only the tracking client
is needed to write (mlflow-skinny, sqlalchemy, alembic: the "mlflow" extra); the web interface runs from an
environment of its own with the full mlflow package of the same version (its pyarrow pin would downgrade Ray's).

Two ways in, the same metrics:
    - MLflowCallback (configuration.use_mlflow): each result of a training started since, as it comes;
    - synchronize_training(version_path): what a training's result.json holds and the run lacks, for trainings started
      before or resumed (Tune restores a resumed training's callbacks from its first start: one added since is not
      there) — scripts/synchronize_mlflow.py.
The run of a version is found by its tag training_path: a training resumed any number of times stays one run.
"""

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Iterable, Optional

from ray.tune import Callback

logger = logging.getLogger(__name__)
# MLflow prints an advertisement for its tracing skill at each import.
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')

DEFAULT_STORE_PATH = Path('experiments') / 'mlflow.db'
TRAINING_PATH_TAG = 'training_path'
RESULT_SIZE_TAG = 'result_files_size'
# The time (ms) of the run's latest result: which training is the latest.
LAST_RESULT_TIME_TAG = 'last_result_time'
# Per-agent curves (one per unit of every team: hundreds) and bookkeeping: left out.
EXCLUDED_PARTS = ('agent_episode_returns_mean', 'agent_steps', 'agent_episode_return_mean', 'module_episode_returns_mean')
EXCLUDED_KEYS = {'pid', 'timestamp', 'training_iteration', 'done', 'config'}
BATCH_SIZE = 1000


def tracking_uri(store_path: Path = DEFAULT_STORE_PATH) -> str:
    return 'sqlite:///' + str(Path(store_path).resolve())


def metrics_of(result: dict) -> dict:
    """The finite numbers of a Tune result, flattened ('env_runners/episode_len_mean'), per-agent curves left out."""
    metrics = {}

    def walk(values: dict, prefix: str) -> None:
        for key, value in values.items():
            if not prefix and key in EXCLUDED_KEYS:
                continue
            if key in EXCLUDED_PARTS:
                continue
            if isinstance(value, dict):
                walk(value, prefix + key + '/')
            elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                metrics[prefix + key] = float(value)

    walk(result, '')
    return metrics


def _names(version_path: Path) -> tuple[str, str]:
    """(MLflow experiment, run name) of experiments/<experimentation>/reinforcement_learning/<training>/version_N; a
    stage of a curriculum (<curriculum>/version_M/<stage>/reinforcement_learning/...) is named after its version M."""
    version_path = Path(version_path)
    experimentation = version_path.parents[2].name
    run_name = f'{version_path.parent.name}/{version_path.name}'
    if version_path.parents[3].name.startswith('version_'):
        run_name = f'{version_path.parents[4].name}/{version_path.parents[3].name}/{run_name}'
    return experimentation, run_name


def training_run(client, version_path: Path) -> str:
    """The run id of a training version, created when missing."""
    version_path = Path(version_path).resolve()
    experiment_name, run_name = _names(version_path)
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    runs = client.search_runs(
        [experiment_id], filter_string=f"tags.{TRAINING_PATH_TAG} = '{version_path}'", max_results=1
    )
    if runs:
        if runs[0].info.run_name != run_name:
            client.update_run(runs[0].info.run_id, name=run_name)
        return runs[0].info.run_id
    run = client.create_run(experiment_id, run_name=run_name, tags={TRAINING_PATH_TAG: str(version_path)})
    return run.info.run_id


def log_results(client, run_id: str, results: Iterable[dict]) -> int:
    """Each result's metrics at its training_iteration; returns how many results were logged."""
    from mlflow.entities import Metric

    pending, count = [], 0
    for result in results:
        step = int(result['training_iteration'])
        timestamp = int(result.get('timestamp', time.time()) * 1000)
        pending += [Metric(key, value, timestamp, step) for key, value in metrics_of(result).items()]
        count += 1
        while len(pending) >= BATCH_SIZE:
            client.log_batch(run_id, metrics=pending[:BATCH_SIZE])
            pending = pending[BATCH_SIZE:]
    if pending:
        client.log_batch(run_id, metrics=pending)
    if count:
        client.set_tag(run_id, LAST_RESULT_TIME_TAG, str(timestamp))
    return count


def _logged_iterations(client, run_id: str) -> int:
    """The last training_iteration the run has (0 for none), from its time_this_iter_s curve."""
    history = client.get_metric_history(run_id, 'time_this_iter_s')
    return max((metric.step for metric in history), default=0)


def _results(version_path: Path) -> list[dict]:
    """The results of every trial of a version, by training_iteration, the last of each kept (a resumed training
    reports again the iterations after its checkpoint)."""
    by_iteration = {}
    for result_file in sorted(Path(version_path).glob('*/result.json')):
        with open(result_file) as file:
            for line in file:
                if line.strip():
                    result = json.loads(line)
                    by_iteration[int(result['training_iteration'])] = result
    return [by_iteration[iteration] for iteration in sorted(by_iteration)]


def synchronize_training(version_path: Path, store_path: Path = DEFAULT_STORE_PATH) -> int:
    """Log into MLflow the iterations of a training version its run lacks; returns how many."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri(store_path))
    run_id = training_run(client, version_path)
    # The sizes of the result files when last read: unchanged, nothing to read (they only grow).
    size = str(sum(path.stat().st_size for path in Path(version_path).glob('*/result.json')))
    tags = client.get_run(run_id).data.tags
    if tags.get(RESULT_SIZE_TAG) == size and LAST_RESULT_TIME_TAG in tags:
        return 0
    logged = _logged_iterations(client, run_id)
    results = _results(version_path)
    added = log_results(client, run_id, [result for result in results if result['training_iteration'] > logged])
    if results:
        client.set_tag(run_id, LAST_RESULT_TIME_TAG, str(int(results[-1].get('timestamp', 0) * 1000)))
    client.set_tag(run_id, RESULT_SIZE_TAG, size)
    return added


class MLflowCallback(Callback):
    """Logs each result of the training of ``version_path`` into its MLflow run. A failure is logged and the training
    goes on."""

    def __init__(self, version_path: Path, store_path: Path = DEFAULT_STORE_PATH):
        self.version_path = Path(version_path).resolve()
        self.store_path = Path(store_path).resolve()
        self._client = None
        self._run_id: Optional[str] = None

    def __getstate__(self) -> dict:
        return {'version_path': self.version_path, 'store_path': self.store_path}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._client, self._run_id = None, None

    def on_trial_result(self, iteration: int, trials: list, trial, result: dict, **info) -> None:
        try:
            if self._client is None:
                from mlflow.tracking import MlflowClient

                self._client = MlflowClient(tracking_uri(self.store_path))
                self._run_id = training_run(self._client, self.version_path)
            log_results(self._client, self._run_id, [result])
        except Exception:
            logger.exception('MLflow: the result of iteration %s was not logged', result.get('training_iteration'))
