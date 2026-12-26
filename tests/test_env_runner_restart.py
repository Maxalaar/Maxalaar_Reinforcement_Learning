"""patches/env_runner_restart.py: an env runner killed is restarted, its environment creator larger than 100 kB."""

import os
import signal
import time

import gymnasium as gym
import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.env_runner_group import EnvRunnerGroup
from ray.tune.registry import register_env


def test_a_killed_env_runner_is_restarted():
    assert getattr(EnvRunnerGroup, "_env_runner_restart_patched", False)
    large = np.zeros(10**6, np.uint8)

    def create(configuration):
        assert len(large) == 10**6
        return gym.make("CartPole-v1")

    ray.init(num_cpus=3, include_dashboard=False, object_store_memory=200 * 10**6, ignore_reinit_error=True)
    register_env("large_creator", create)
    algorithm = (
        PPOConfig()
        .environment("large_creator")
        .env_runners(num_env_runners=2)
        .learners(num_learners=0, num_gpus_per_learner=0)
        .training(train_batch_size=200, minibatch_size=100, num_epochs=1)
        .build_algo()
    )
    try:
        algorithm.train()
        group = algorithm.env_runner_group
        killed = group.foreach_env_runner(lambda runner: os.getpid(), local_env_runner=False)[0]
        time.sleep(2)  # Ray deletes the arguments once the actors are created
        os.kill(killed, signal.SIGKILL)
        for _ in range(10):
            algorithm.train()
            if group.num_healthy_remote_workers() == 2 and group.num_remote_worker_restarts() == 1:
                break
            time.sleep(1)
        assert group.num_healthy_remote_workers() == 2
        pids = group.foreach_env_runner(lambda runner: os.getpid(), local_env_runner=False)
        assert len(pids) == 2 and killed not in pids
    finally:
        algorithm.stop()
        ray.shutdown()
