import ray

from maxalaar_reinforcement_learning.training.is_env_runner_process import is_env_runner_process


def test_out_of_ray_it_is_not_an_env_runner_and_starts_no_ray_cluster():
    """A module built from a checkpoint by another program (Maxalaar_Explainability) must not start Ray."""
    ray.shutdown()
    assert is_env_runner_process() is False
    assert not ray.is_initialized()
