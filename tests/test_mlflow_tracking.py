"""The trainings' curves into MLflow (monitoring/mlflow_tracking.py), on a SQLite store, without Ray training."""

import json
import math
from pathlib import Path

import pytest

pytest.importorskip('mlflow')
pytest.importorskip('sqlalchemy')

from maxalaar_reinforcement_learning.monitoring.mlflow_tracking import (  # noqa: E402
    metrics_of,
    synchronize_training,
    tracking_uri,
)


def result(iteration: int, entropy: float) -> dict:
    return {
        'training_iteration': iteration,
        'timestamp': 1795900000 + iteration,
        'time_this_iter_s': 25.0,
        'learners': {'shared_policy': {'entropy': entropy}},
        'env_runners': {'victory_rate_against_3': math.nan, 'agent_steps': {'team0_unit_0': 40}, 'episode_len_mean': 50},
        'config': {'lr': 0.1},
    }


def test_the_metrics_are_the_finite_numbers_without_the_per_agent_curves():
    assert metrics_of(result(1, 0.5)) == {
        'time_this_iter_s': 25.0,
        'learners/shared_policy/entropy': 0.5,
        'env_runners/episode_len_mean': 50.0,
    }


def test_a_training_is_synchronized_once_its_resumes_counted_once(tmp_path: Path):
    from mlflow.tracking import MlflowClient

    version = tmp_path / 'experiments' / 'arena' / 'reinforcement_learning' / 'base' / 'version_0'
    (version / 'PPO_trial').mkdir(parents=True)
    # Iteration 2 reported again after a resume: its last report counts.
    lines = [result(1, 1.0), result(2, 0.9), result(2, 0.8), result(3, 0.7)]
    (version / 'PPO_trial' / 'result.json').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    store = tmp_path / 'mlflow.db'

    assert synchronize_training(version, store) == 3
    assert synchronize_training(version, store) == 0
    with open(version / 'PPO_trial' / 'result.json', 'a') as file:
        file.write(json.dumps(result(4, 0.6)) + '\n')
    assert synchronize_training(version, store) == 1

    client = MlflowClient(tracking_uri(store))
    (run,) = client.search_runs([client.get_experiment_by_name('arena').experiment_id])
    assert run.info.run_name == 'base/version_0'
    history = sorted((metric.step, metric.value) for metric in client.get_metric_history(run.info.run_id, 'learners/shared_policy/entropy'))
    assert history == [(1, 1.0), (2, 0.8), (3, 0.7), (4, 0.6)]
