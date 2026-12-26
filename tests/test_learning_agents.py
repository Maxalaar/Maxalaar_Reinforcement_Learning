"""configuration.learning_agent_share (training/learning_agents.py): a share of the agents goes to the learner."""

import functools
import sys

import gymnasium as gym
import numpy as np
import pytest
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.configuration.league_configuration import LeagueConfiguration
from maxalaar_reinforcement_learning.configuration.reinforcement_learning_configuration import (
    ReinforcementLearningConfiguration,
)
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_OBSERVATION_INFORMATION_KEY,
    GROUP_INFORMATION_KEY,
    TIME_INFORMATION_KEY,
)
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import (
    _use_learning_agent_share,
    build_algorithm_configuration,
)
from maxalaar_reinforcement_learning.training.learning_agents import is_drawn, keep_learning_agents
from maxalaar_reinforcement_learning.utilities.initialize_ray import initialize_ray

AGENTS = [f"{group}{number:02d}" for group in "AB" for number in range(20)]
LENGTH = 25
DEATH = 12  # of A00, the first carrier of A's critic input
SHARE = 0.2


class TwoGroupsEnvironment(MultiAgentEnv):
    """Two groups of 20 agents, 25 steps; the first living member carries its group's critic input."""

    def __init__(self, configuration=None):
        super().__init__()
        self.possible_agents = self.agents = list(AGENTS)
        self.observation_spaces = {agent: gym.spaces.Box(-1, 1, (3,), np.float32) for agent in self.agents}
        self.action_spaces = {agent: gym.spaces.Discrete(2) for agent in self.agents}

    def _infos(self, agents):
        infos, given = {}, set()
        for agent in agents:
            infos[agent] = {GROUP_INFORMATION_KEY: agent[0], TIME_INFORMATION_KEY: self.time}
            if agent[0] not in given and not (agent == "A00" and self.time >= DEATH):
                infos[agent][CRITIC_OBSERVATION_INFORMATION_KEY] = np.zeros(3, np.float32)  # as an observation
                given.add(agent[0])
        return infos

    def reset(self, *, seed=None, options=None):
        self.time = 0
        return {agent: np.zeros(3, np.float32) for agent in AGENTS}, self._infos(AGENTS)

    def step(self, actions):
        agents = AGENTS if self.time < DEATH else AGENTS[1:]
        self.time += 1
        over = self.time == LENGTH
        terminations = {agent: over or (agent == "A00" and self.time == DEATH) for agent in agents}
        terminations["__all__"] = over
        observations = {agent: np.zeros(3, np.float32) for agent in agents}
        return observations, dict.fromkeys(agents, 1.0), terminations, {"__all__": False}, self._infos(agents)


def make_runner(share: float | None) -> MultiAgentEnvRunner:
    configuration = (
        PPOConfig()
        .environment(TwoGroupsEnvironment)
        .env_runners(num_env_runners=0, batch_mode="truncate_episodes")
        .multi_agent(policies={"shared"}, policy_mapping_fn=lambda agent, episode, **kwargs: "shared")
    )
    if share is not None:
        configuration.callbacks(on_sample_end=functools.partial(keep_learning_agents, share=share))
    return MultiAgentEnvRunner(config=configuration)


def test_an_agent_is_drawn_once_for_its_episode_and_at_the_share_asked():
    assert is_drawn("episode", "a", SHARE) == is_drawn("episode", "a", SHARE)
    share = np.mean([is_drawn(f"episode_{index}", "a", SHARE) for index in range(20000)])
    assert share == pytest.approx(SHARE, abs=0.01)


def test_the_drawn_agents_and_the_carriers_of_the_critic_input_go_to_the_learner():
    runner = make_runner(SHARE)
    chunks = []
    for _ in range(3):
        samples = runner.sample(num_timesteps=8)
        metrics = runner.get_metrics()
        learned = sum(episode.agent_steps() for episode in samples)
        # What RLlib counts to fill the batch: the steps learned from.
        assert sum(float(count) for count in metrics["num_agent_steps_sampled"].values()) == learned
        assert float(metrics["num_module_steps_sampled"]["shared"]) == learned
        chunks += samples
    identifier = chunks[0].id_
    chunks = [chunk for chunk in chunks if chunk.id_ == identifier]
    assert len(chunks) == 3
    drawn = {agent for agent in AGENTS if is_drawn(identifier, agent, SHARE)}
    assert 0 < len(drawn) < 20
    # Time steps 0-8, 8-16 (A00 dies at 12: A01 carries A's input from then on) and 16-24.
    assert set(chunks[0].agent_episodes) == drawn | {"A00", "B00"}
    assert set(chunks[1].agent_episodes) == drawn | {"A00", "A01", "B00"}
    assert set(chunks[2].agent_episodes) == (drawn - {"A00"}) | {"A01", "B00"}
    for chunk in chunks:
        inputs = {
            (information[GROUP_INFORMATION_KEY], information[TIME_INFORMATION_KEY])
            for agent_episode in chunk.agent_episodes.values()
            for information in agent_episode.get_infos()
            if CRITIC_OBSERVATION_INFORMATION_KEY in information
        }
        times = range(chunk.env_t_started, chunk.env_t + 1)
        assert inputs >= {(group, time) for group in "AB" for time in times}
        chunk.validate()
        assert set(type(chunk).from_state(chunk.get_state()).agent_episodes) == set(chunk.agent_episodes)
    runner.stop()


def test_the_metrics_of_an_episode_are_those_of_every_agent():
    returns = []
    for share in (None, SHARE):
        runner = make_runner(share)
        runner.sample(num_timesteps=LENGTH + 3)
        returns.append(float(runner.get_metrics()["episode_return_mean"]))
        runner.stop()
    assert returns[0] == returns[1] == 39 * LENGTH + DEATH


def make_configuration(**values) -> ReinforcementLearningConfiguration:
    configuration = ReinforcementLearningConfiguration()
    configuration.algorithm_name = "PPO"
    configuration.is_multi_agents = True
    configuration.count_steps_by = "agent_steps"
    for key, value in values.items():
        setattr(configuration, key, value)
    return configuration


@pytest.mark.parametrize(
    "values",
    [
        {"learning_agent_share": 0.0},
        {"learning_agent_share": 1.5},
        {"learning_agent_share": 0.2, "count_steps_by": "env_steps"},
        {"learning_agent_share": 0.2, "is_multi_agents": False},
        {"learning_agent_share": 0.2, "algorithm_name": "APPO"},
    ],
)
def test_what_the_option_needs(values):
    with pytest.raises(ValueError):
        _use_learning_agent_share(PPOConfig(), make_configuration(**values))


@pytest.fixture
def workers_know_the_environment(monkeypatch: pytest.MonkeyPatch):
    module = "maxalaar_reinforcement_learning.training.build_algorithm_configuration"
    monkeypatch.setattr(f"{module}.environment_creator", lambda name: lambda configuration: TwoGroupsEnvironment())
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.shutdown()
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


def test_a_training_fills_its_batches_with_the_steps_learned_from(tmp_path, workers_know_the_environment):
    """With what the real trainings use: a critic per group, the league, episodes cut by the samples."""
    from maxalaar_reinforcement_learning.architectures.dense_ppo import DensePPO

    configuration = ExperimentationConfiguration(experimentation_name="share_test", environment_name="TwoGroups")
    configuration.experimentation_storage_path = tmp_path
    configuration.reinforcement_learning_configuration = make_configuration(
        architecture=DensePPO,
        architecture_configuration={"configuration_hidden_layers": [16]},
        group_critic=True,
        policies={"shared"},
        policy_mapping_function=lambda agent_id, episode, **kwargs: "shared",
        batch_mode="truncate_episodes",
        train_batch_size=2000,
        minibatch_size=200,
        number_epochs=2,
        number_environment_runners=2,
        number_learners=0,
        learning_agent_share=SHARE,
        league=LeagueConfiguration(self_play_share=0.5, checkpoint_frequency=1),
    )
    initialize_ray(configuration)
    _, algorithm_configuration = build_algorithm_configuration(configuration, tmp_path / "version_0")
    algorithm = algorithm_configuration.build_algo()
    try:
        for _ in range(3):
            result = algorithm.train()
            learned = float(sum(result["env_runners"]["num_agent_steps_sampled"].values()))
            assert 2000 <= learned < 2 * 2000
            # At most 20 + 20 agents act per step, ~10 learn: far more of the game than 2000 / 40 steps.
            assert float(result["env_runners"]["num_env_steps_sampled"]) > 3 * 2000 / 40
            assert np.isfinite(float(result["learners"]["shared"]["total_loss"]))
        assert algorithm.env_runner_group.num_healthy_remote_workers() == 2
    finally:
        algorithm.stop()
