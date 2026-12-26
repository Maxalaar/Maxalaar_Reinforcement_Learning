"""patches/ongoing_episode_chunks.py: a runner keeps no observation of the chunks it already returned."""

import gymnasium as gym
import numpy as np
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner

from maxalaar_reinforcement_learning.patches.ongoing_episode_chunks import ChunkSummary

LENGTH = 25
DEATH = 12


class FixedLengthEnvironment(MultiAgentEnv):
    """25 steps of two agents, one more until step 12; a reward of 1 per step and agent."""

    def __init__(self, configuration=None):
        super().__init__()
        self.possible_agents = self.agents = ["a", "b", "short"]
        self.observation_spaces = {agent: gym.spaces.Box(-1, 1, (3,), np.float32) for agent in self.agents}
        self.action_spaces = {agent: gym.spaces.Discrete(2) for agent in self.agents}

    def _playing(self):
        return self.possible_agents if self.time < DEATH else ["a", "b"]

    def reset(self, *, seed=None, options=None):
        self.time = 0
        return {agent: np.zeros(3, np.float32) for agent in self.possible_agents}, {}

    def step(self, actions):
        agents = self._playing()
        self.time += 1
        over = self.time == LENGTH
        terminations = {agent: over or (agent == "short" and self.time == DEATH) for agent in agents}
        terminations["__all__"] = over
        observations = {agent: np.zeros(3, np.float32) for agent in agents}
        return observations, dict.fromkeys(agents, 1.0), terminations, {"__all__": False}, {}


def make_runner() -> MultiAgentEnvRunner:
    configuration = (
        PPOConfig()
        .environment(FixedLengthEnvironment)
        .env_runners(num_env_runners=0, batch_mode="truncate_episodes")
        .multi_agent(policies={"shared"}, policy_mapping_fn=lambda agent, episode, **kwargs: "shared")
    )
    return MultiAgentEnvRunner(config=configuration)


def test_the_chunks_kept_are_summaries_and_the_metrics_the_same():
    runner = make_runner()
    returned = []
    for _ in range(2):  # 20 of the 25 steps: the episode is still running
        returned += runner.sample(num_timesteps=10)
        runner.get_metrics()
    kept = [chunk for chunks in runner._ongoing_episodes_for_metrics.values() for chunk in chunks]
    assert len(kept) == 2 and all(isinstance(chunk, ChunkSummary) for chunk in kept)
    # What goes to the learner keeps its data.
    assert [len(episode) for episode in returned] == [10, 10]
    assert len(returned[0].agent_episodes["a"].get_observations()) == 11

    runner.sample(num_timesteps=10)  # the end of the first episode, and the start of the next one
    metrics = runner.get_metrics()
    assert float(metrics["episode_len_mean"]) == LENGTH
    assert float(metrics["episode_return_mean"]) == 2 * LENGTH + DEATH
    returns = {agent: float(value) for agent, value in metrics["agent_episode_returns_mean"].items()}
    assert returns == {"a": LENGTH, "b": LENGTH, "short": DEATH}
    assert float(metrics["module_episode_returns_mean"]["shared"]) == 2 * LENGTH + DEATH
    # The finished episode is forgotten, the new one has one chunk.
    assert [len(chunks) for chunks in runner._ongoing_episodes_for_metrics.values()] == [1]
    runner.stop()


def test_the_patch_is_installed_with_the_other_one():
    # By the .pth of scripts/install_ray_patch.py, in every process.
    assert getattr(MultiAgentEnvRunner, "_ongoing_episode_chunks_patched", False)
    assert getattr(MultiAgentEnvRunner, "_agent_steps_without_sample_patched", False)
