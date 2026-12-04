"""Observation keys stored once per group (group_critic/group_observation.py): put back for the policy when it acts,
taken from the critic table when it learns."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

from maxalaar_reinforcement_learning.group_critic.group_advantage_estimation import GroupAdvantageEstimation
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_INDEX_COLUMN,
    CRITIC_OBSERVATION_INFORMATION_KEY,
    CRITIC_TABLE_COLUMN,
    GROUP_INFORMATION_KEY,
    TIME_INFORMATION_KEY,
)
from maxalaar_reinforcement_learning.group_critic.group_observation import AddGroupObservationKeys

MAP_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
OWN_SPACE = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)


def infos(group: str, time: int, map_value: float | None = None) -> dict:
    information = {GROUP_INFORMATION_KEY: group, TIME_INFORMATION_KEY: time}
    if map_value is not None:
        information[CRITIC_OBSERVATION_INFORMATION_KEY] = {"map": np.full(2, map_value, np.float32)}
    return information


def own(value: float) -> dict:
    return {"own": np.array([value], np.float32)}


def test_each_acting_agent_gets_the_keys_of_its_groups_latest_critic_input():
    episode = MultiAgentEpisode(agent_to_module_mapping_fn=lambda agent, episode: "policy")
    # Group A: a1 carries the critic's input; group B: b1. At time 1, a2 carries A's (a1 died).
    episode.add_env_reset(
        observations={"a1": own(0.1), "a2": own(0.2), "b1": own(0.3)},
        infos={"a1": infos("A", 0, 0.5), "a2": infos("A", 0), "b1": infos("B", 0, -0.5)},
    )
    action = np.array([0], np.int64)
    episode.add_env_step(
        observations={"a2": own(0.4), "b1": own(0.6)},
        actions={agent: action for agent in ("a1", "a2", "b1")},
        rewards={agent: 0.0 for agent in ("a1", "a2", "b1")},
        infos={"a2": infos("A", 1, 0.7), "b1": infos("B", 1, -0.7)},
        terminateds={"a1": True},
    )
    connector = AddGroupObservationKeys(key_spaces={"map": MAP_SPACE})

    batch = connector(rl_module=None, batch={}, episodes=[episode])

    added = {key[1]: items[0] for key, items in batch[Columns.OBS].items()}
    assert set(added) == {"a1", "a2", "b1"}  # the agents that stepped (a1 ended: its action is discarded)
    assert added["a2"]["own"].tolist() == pytest.approx([0.4])
    assert added["a2"]["map"].tolist() == pytest.approx([0.7, 0.7])  # time 1, not a1's of time 0
    assert added["b1"]["map"].tolist() == pytest.approx([-0.7, -0.7])
    # The episode keeps its observations without the keys.
    assert set(episode.agent_episodes["a2"].get_observations(-1)) == {"own"}


def test_a_group_without_critic_input_gets_zeros():
    """Its last members just ended: their actions are discarded, the keys only need their shape."""
    episode = MultiAgentEpisode(agent_to_module_mapping_fn=lambda agent, episode: "policy")
    episode.add_env_reset(observations={"a1": own(0.1)}, infos={"a1": infos("A", 0)})
    batch = AddGroupObservationKeys(key_spaces={"map": MAP_SPACE})(rl_module=None, batch={}, episodes=[episode])
    (items,) = batch[Columns.OBS].values()
    assert items[0]["map"].tolist() == [0.0, 0.0]


def test_the_module_sees_the_keys_in_its_observation_space():
    connector = AddGroupObservationKeys(
        gym.spaces.Dict({"a1": gym.spaces.Dict({"own": OWN_SPACE})}), None, key_spaces={"map": MAP_SPACE}
    )
    assert set(connector.observation_space["a1"].spaces) == {"own", "map"}


def test_the_learner_takes_the_missing_keys_from_the_critic_table():
    from maxalaar_reinforcement_learning.group_critic.group_critic_learner import GroupCriticLearner

    class Module:
        observation_space = gym.spaces.Dict({"own": OWN_SPACE, "map": MAP_SPACE})

        def unwrapped(self):
            return self

    learner = GroupCriticLearner.__new__(GroupCriticLearner)
    learner._module = {"policy": Module()}
    learner._group_advantage_estimation = GroupAdvantageEstimation(gamma=0.9, lambda_=0.8)
    table = {"map": torch.tensor([[0.5, 0.5], [0.7, 0.7], [-0.5, -0.5]]), "own": torch.zeros(3, 1)}
    learner._group_advantage_estimation.critic_tables = {"policy": {Columns.OBS: table}}
    batch = {
        "policy": {
            Columns.OBS: {"own": torch.tensor([[0.1], [0.2], [0.3], [0.4]])},
            CRITIC_INDEX_COLUMN: torch.tensor([1, 0, -1, 2]),
        }
    }

    learner._add_group_observation_keys(batch)

    observation = batch["policy"][Columns.OBS]
    assert np.allclose(observation["map"].numpy(), [[0.7, 0.7], [0.5, 0.5], [0.5, 0.5], [-0.5, -0.5]])
    assert np.allclose(observation["own"].numpy(), [[0.1], [0.2], [0.3], [0.4]])  # the row's own, kept


def test_the_appo_learner_takes_them_from_the_table_in_the_batch_without_changing_it():
    """The batch stays in APPO's circular buffer, to be learned from again: completed in a copy."""
    from ray.rllib.algorithms.appo.torch.appo_torch_learner import APPOTorchLearner

    from maxalaar_reinforcement_learning.group_critic.group_critic_appo_learner import GroupCriticAPPOLearner

    class Module:
        observation_space = gym.spaces.Dict({"own": OWN_SPACE, "map": MAP_SPACE})

        def unwrapped(self):
            return self

    seen = {}
    original = APPOTorchLearner._uncompiled_update
    APPOTorchLearner._uncompiled_update = lambda self, batch, **kwargs: seen.update(batch)
    try:
        learner = GroupCriticAPPOLearner.__new__(GroupCriticAPPOLearner)
        learner._module = {"policy": Module()}
        own_rows = {"own": torch.tensor([[0.1], [0.2]])}
        batch = {
            "policy": {
                Columns.OBS: own_rows,
                CRITIC_INDEX_COLUMN: torch.tensor([1, 0]),
                CRITIC_TABLE_COLUMN: {"map": torch.tensor([[0.5, 0.5], [0.7, 0.7]]), "own": torch.zeros(2, 1)},
            }
        }
        learner._uncompiled_update(batch)
    finally:
        APPOTorchLearner._uncompiled_update = original
    assert np.allclose(seen["policy"][Columns.OBS]["map"].numpy(), [[0.7, 0.7], [0.5, 0.5]])
    assert batch["policy"][Columns.OBS] is own_rows and set(own_rows) == {"own"}


@pytest.mark.parametrize("algorithm_name", ["PPO", "APPO"])
def test_ppo_and_appo_have_the_same_learner_pipeline(algorithm_name):
    """The keys once per group with both; the critic table after RLlib's batching, before the tensors (in APPO's
    aggregator actors too, which build their pipeline from the configuration)."""
    from ray.rllib.connectors.common import BatchIndividualItems
    from ray.rllib.connectors.learner import NumpyToTensor

    from maxalaar_reinforcement_learning.configuration.experimentation_configuration import (
        ExperimentationConfiguration,
    )
    from maxalaar_reinforcement_learning.group_critic.group_critic_table import GroupCriticTable
    from maxalaar_reinforcement_learning.training.build_algorithm_configuration import build_algorithm_configuration

    configuration = ExperimentationConfiguration(experimentation_name="group_test", environment_name="CartPoleRllib")
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.algorithm_name = algorithm_name
    reinforcement_learning.minibatch_size = None if algorithm_name == "APPO" else 32
    reinforcement_learning.group_critic = True
    reinforcement_learning.is_multi_agents = True
    reinforcement_learning.policies = {"policy"}
    reinforcement_learning.policy_mapping_function = lambda agent_id, episode, **kwargs: "policy"
    reinforcement_learning.group_observation_key_spaces = {"map": MAP_SPACE}
    algorithm, algorithm_configuration = build_algorithm_configuration(configuration)

    assert algorithm.__name__ == f"GroupCritic{algorithm_name}"
    # Tune rebuilds the configuration from a dictionary with the algorithm's default configuration: the class stays.
    rebuilt = algorithm.get_default_config().update_from_dict(algorithm_configuration.to_dict())
    assert type(rebuilt) is type(algorithm_configuration)
    space = gym.spaces.Dict({"agent": gym.spaces.Dict({"own": OWN_SPACE})})
    pipeline = rebuilt.build_learner_connector(space, gym.spaces.Dict({"agent": gym.spaces.Discrete(2)}))
    kinds = [type(connector) for connector in pipeline.connectors]
    position = kinds.index(GroupCriticTable)
    assert kinds[position - 1] is BatchIndividualItems and kinds[position + 1] is NumpyToTensor
    assert rebuilt.get_default_learner_class().__name__ == (
        "GroupCriticLearner" if algorithm_name == "PPO" else "GroupCriticAPPOLearner"
    )
