"""A critic per group of agents with PPO: the advantages, value targets and weights of GroupCriticTable then
GroupAdvantageEstimation, on RLlib's own multi-agent episodes extended as PPO's learner pipeline extends them."""

import numpy as np
import pytest
import torch
import tree
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.postprocessing.episodes import add_one_ts_to_episodes_and_truncate

from maxalaar_reinforcement_learning.group_critic.group_advantage_estimation import GroupAdvantageEstimation
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_INDEX_COLUMN,
    CRITIC_OBSERVATION_INFORMATION_KEY,
    GROUP_INFORMATION_KEY,
    TABLE_COLUMNS,
    TIME_INFORMATION_KEY,
    WEIGHT_COLUMN,
    GroupCriticTable,
)
from maxalaar_reinforcement_learning.group_critic.group_estimators import group_gae

GAMMA, LAMBDA = 0.9, 0.8


def group_advantages(
    values: np.ndarray, rewards: np.ndarray, bootstrap_value: float, gamma: float, lambda_: float
) -> np.ndarray:
    """GAE of one trajectory, written plainly: ``values`` and ``rewards`` of its steps, then the value after its last."""
    advantages = np.zeros(len(values), dtype=np.float32)
    following_value, following_advantage = bootstrap_value, 0.0
    for step in reversed(range(len(values))):
        delta = rewards[step] + gamma * following_value - values[step]
        following_advantage = delta + gamma * lambda_ * following_advantage
        advantages[step] = following_advantage
        following_value = values[step]
    return advantages


class ValueInObservation(ValueFunctionAPI):
    """A critic whose value is the observation's first number; records how many rows it ran on."""

    rows_valued = 0

    def compute_values(self, batch, embeddings=None):
        ValueInObservation.rows_valued += len(batch[Columns.OBS])
        return batch[Columns.OBS][:, 0]


def test_group_advantages_are_generalized_advantage_estimation():
    values, rewards = np.array([0.5, 0.4, 0.3]), np.array([0.0, 0.0, 1.0])
    deltas = [0.0 + GAMMA * 0.4 - 0.5, 0.0 + GAMMA * 0.3 - 0.4, 1.0 + GAMMA * 0.2 - 0.3]
    expected = [
        deltas[0] + GAMMA * LAMBDA * (deltas[1] + GAMMA * LAMBDA * deltas[2]),
        deltas[1] + GAMMA * LAMBDA * deltas[2],
        deltas[2],
    ]
    assert np.allclose(group_advantages(values, rewards, 0.2, GAMMA, LAMBDA), expected)


def test_group_gae_is_each_trajectorys_own_and_ignores_the_padding():
    generator = torch.Generator().manual_seed(0)
    rewards, values = torch.randn(5, 3, generator=generator), torch.randn(5, 3, generator=generator)
    bootstrap_values, lengths = torch.randn(3, generator=generator), torch.tensor([5, 2, 4])
    advantages = group_gae(
        rewards=rewards, values=values, bootstrap_values=bootstrap_values, lengths=lengths, gamma=GAMMA, lambda_=LAMBDA
    )
    for trajectory, length in enumerate(lengths.tolist()):
        expected = group_advantages(
            values[:length, trajectory].numpy(),
            rewards[:length, trajectory].numpy(),
            float(bootstrap_values[trajectory]),
            GAMMA,
            LAMBDA,
        )
        assert np.allclose(advantages[:length, trajectory].numpy(), expected, atol=1e-6)
        assert torch.equal(advantages[length:, trajectory], torch.zeros(5 - length))


def information(group: str, time: int) -> dict:
    return {GROUP_INFORMATION_KEY: group, TIME_INFORMATION_KEY: time}


def observation(value: float) -> np.ndarray:
    return np.array([value], np.float32)


def two_groups_episode(steps: int = 3, policy_of=lambda agent: "policy") -> MultiAgentEpisode:
    """Group A: a1 and a2, a2 dies at time 1. Group B: b1. A wins at time 3. The observation holds the group's value
    at that time (0 for the dead a2). ``steps``: the steps played, fewer for a game still going on."""
    agents = ["a1", "a2", "b1"]
    episode = MultiAgentEpisode(agent_to_module_mapping_fn=lambda agent, episode: policy_of(agent))
    group = {"a1": "A", "a2": "A", "b1": "B"}
    episode.add_env_reset(
        observations={"a1": observation(0.5), "a2": observation(0.5), "b1": observation(-0.5)},
        infos={agent: information(group[agent], 0) for agent in agents},
    )
    action = np.array([0], np.int64)
    episode.add_env_step(
        observations={"a1": observation(0.4), "a2": observation(0.0), "b1": observation(-0.4)},
        actions={agent: action for agent in agents},
        rewards={agent: 0.0 for agent in agents},
        infos={agent: information(group[agent], 1) for agent in agents},
        terminateds={"a2": True},
    )
    alive = ["a1", "b1"]
    if steps == 2:
        episode.add_env_step(
            observations={"a1": observation(0.3), "b1": observation(-0.3)},
            actions={agent: action for agent in alive},
            rewards={agent: 0.0 for agent in alive},
            infos={agent: information(group[agent], 2) for agent in alive},
        )
        return episode
    episode.add_env_step(
        observations={"a1": observation(0.3), "b1": observation(-0.3)},
        actions={agent: action for agent in alive},
        rewards={agent: 0.0 for agent in alive},
        infos={agent: information(group[agent], 2) for agent in alive},
    )
    episode.add_env_step(
        observations={"a1": observation(0.2), "b1": observation(-0.2)},
        actions={agent: action for agent in alive},
        rewards={"a1": 1.0, "b1": -1.0},
        infos={agent: information(group[agent], 3) for agent in alive},
        terminateds={"a1": True, "b1": True, "__all__": True},
    )
    return episode


def tabled(episodes: list[MultiAgentEpisode]) -> tuple[dict, list[tuple[str, int]]]:
    """The batch after GroupCriticTable, as RLlib's pipeline gives it (after AddOneTs and BatchIndividualItems:
    numpy, per module), then NumpyToTensor; and which (agent, row of its episode) each row is."""
    connector = GroupCriticTable()
    single_agent_episodes = list(connector.single_agent_episode_iterator(episodes, agents_that_stepped_only=False))
    add_one_ts_to_episodes_and_truncate(single_agent_episodes)
    observations, rewards, rows = [], [], []
    for single in single_agent_episodes:
        length = len(single)
        observations += list(single.get_observations(slice(0, length)))
        rewards += list(single.get_rewards(slice(0, length)))
        rows += [(single.agent_id, row) for row in range(length)]
    batch = {"policy": {Columns.OBS: np.stack(observations), Columns.REWARDS: np.array(rewards, dtype=np.float32)}}
    connector(rl_module=None, episodes=episodes, batch=batch)
    return tree.map_structure(torch.as_tensor, batch), rows


def estimated(episodes: list[MultiAgentEpisode], **options) -> tuple[dict, list[tuple[str, int]]]:
    """The batch after GroupCriticTable and GroupAdvantageEstimation, and which (agent, row of its episode) each row
    is."""
    batch, rows = tabled(episodes)
    ValueInObservation.rows_valued = 0
    GroupAdvantageEstimation(gamma=GAMMA, lambda_=LAMBDA, **options)(
        rl_module={"policy": ValueInObservation()}, episodes=episodes, batch=batch
    )
    return batch["policy"], rows


def test_every_member_gets_its_groups_advantage_and_each_time_step_counts_once():
    batch, rows = estimated([two_groups_episode()])
    index = {row: position for position, row in enumerate(rows)}
    # Group A from times 0, 1, 2: values 0.5, 0.4, 0.3, rewards 0, 0, 1, then the end (0). B the opposite.
    a = group_advantages(np.array([0.5, 0.4, 0.3]), np.array([0.0, 0.0, 1.0]), 0.0, GAMMA, LAMBDA)
    b = group_advantages(np.array([-0.5, -0.4, -0.3]), np.array([0.0, 0.0, -1.0]), 0.0, GAMMA, LAMBDA)
    acting = {("a1", 0): a[0], ("a2", 0): a[0], ("a1", 1): a[1], ("a1", 2): a[2], ("b1", 0): b[0], ("b1", 1): b[1], ("b1", 2): b[2]}
    raw = np.array(list(acting.values()))

    advantages = batch[Postprocessing.ADVANTAGES].numpy()
    for row, advantage in acting.items():
        assert advantages[index[row]] == pytest.approx((advantage - raw.mean()) / raw.std(), abs=1e-5), row
    # a2 died at time 1: its one action gets the advantage of group A at time 0, which holds what followed.
    assert advantages[index[("a2", 0)]] == advantages[index[("a1", 0)]]
    targets = batch[Postprocessing.VALUE_TARGETS].numpy()
    assert targets[index[("a1", 1)]] == pytest.approx(a[1] + 0.4)
    assert targets[index[("b1", 2)]] == pytest.approx(b[2] - 0.3)

    weights = batch[WEIGHT_COLUMN].numpy()
    assert weights[index[("a1", 0)]] == weights[index[("a2", 0)]] == 0.5  # two members acted at time 0
    assert weights[index[("a1", 1)]] == weights[index[("b1", 0)]] == 1.0
    artificial = [("a1", 3), ("a2", 1), ("b1", 3)]
    assert all(weights[index[row]] == 0 and advantages[index[row]] == 0 for row in artificial)
    # One value per group and time step: 3 for each group, no bootstrap (the episode ended).
    assert ValueInObservation.rows_valued == 6
    # The table left the batch, which PPO cuts into minibatches.
    assert not set(TABLE_COLUMNS) & set(batch)


def test_the_advantages_can_be_left_unstandardized():
    batch, rows = estimated([two_groups_episode()], standardize_advantages=False)
    index = {row: position for position, row in enumerate(rows)}
    a = group_advantages(np.array([0.5, 0.4, 0.3]), np.array([0.0, 0.0, 1.0]), 0.0, GAMMA, LAMBDA)
    advantages = batch[Postprocessing.ADVANTAGES].numpy()
    assert advantages[index[("a1", 0)]] == pytest.approx(a[0], abs=1e-6)
    assert advantages[index[("a1", 3)]] == 0.0  # artificial


def test_a_chunk_cut_before_the_end_is_bootstrapped_with_the_groups_next_value():
    # The same game after two steps (the actions at times 0 and 1), still going on: the chunk an env runner sends with
    # truncate_episodes before going on with its cut().
    first_part = two_groups_episode(steps=2)
    first_part.cut()
    batch, rows = estimated([first_part])
    index = {row: position for position, row in enumerate(rows)}
    # Group A acted at times 0 and 1; after time 1, a1 (alive) sees time 2: value 0.3.
    a = group_advantages(np.array([0.5, 0.4]), np.array([0.0, 0.0]), 0.3, GAMMA, LAMBDA)
    b = group_advantages(np.array([-0.5, -0.4]), np.array([0.0, 0.0]), -0.3, GAMMA, LAMBDA)
    raw = np.array([a[0], a[0], a[1], b[0], b[1]])
    advantages = batch[Postprocessing.ADVANTAGES].numpy()
    assert advantages[index[("a1", 1)]] == pytest.approx((a[1] - raw.mean()) / raw.std(), abs=1e-5)
    assert advantages[index[("b1", 0)]] == pytest.approx((b[0] - raw.mean()) / raw.std(), abs=1e-5)
    # The bootstrap values: one more critic row per group.
    assert ValueInObservation.rows_valued == 2 * 2 + 2


def test_the_infos_must_give_the_group_and_the_time():
    episode = MultiAgentEpisode(agent_to_module_mapping_fn=lambda agent, episode: "policy")
    episode.add_env_reset(observations={"a1": observation(0.0)}, infos={"a1": {}})
    episode.add_env_step(
        observations={"a1": observation(0.0)},
        actions={"a1": np.array([0])},
        rewards={"a1": 0.0},
        infos={"a1": {}},
        terminateds={"a1": True, "__all__": True},
    )
    with pytest.raises(ValueError, match=GROUP_INFORMATION_KEY):
        tabled([episode])


def critic_in_infos(episode_builder):
    """The same game, the critic's input in the infos of one living member per group and time step, the agents'
    observations meaningless (99): as an environment that stores the critic's input once per group."""
    import ray.rllib.env.multi_agent_episode as module

    original_reset, original_step = module.MultiAgentEpisode.add_env_reset, module.MultiAgentEpisode.add_env_step
    representatives = {"A": "a1", "B": "b1"}

    def with_critic(observations, infos):
        infos = {agent: dict(information) for agent, information in infos.items()}
        for agent, information in infos.items():
            if representatives[information[GROUP_INFORMATION_KEY]] == agent:
                information[CRITIC_OBSERVATION_INFORMATION_KEY] = observations[agent].copy()
        return {agent: observation(99.0) for agent in observations}, infos

    def reset(self, *, observations, infos=None, **kwargs):
        observations, infos = with_critic(observations, infos)
        return original_reset(self, observations=observations, infos=infos, **kwargs)

    def step(self, *, observations, infos=None, **kwargs):
        observations, infos = with_critic(observations, infos)
        return original_step(self, observations=observations, infos=infos, **kwargs)

    module.MultiAgentEpisode.add_env_reset, module.MultiAgentEpisode.add_env_step = reset, step
    try:
        return episode_builder()
    finally:
        module.MultiAgentEpisode.add_env_reset, module.MultiAgentEpisode.add_env_step = original_reset, original_step


def test_the_critics_input_can_come_once_per_group_from_the_infos():
    from_rows, _ = estimated([two_groups_episode()])
    connector_batch, rows = estimated([critic_in_infos(two_groups_episode)])
    # The same advantages and targets as with the critic on the agents' rows, though their observations are 99.
    for column in (Postprocessing.ADVANTAGES, Postprocessing.VALUE_TARGETS, WEIGHT_COLUMN, CRITIC_INDEX_COLUMN):
        assert torch.allclose(connector_batch[column], from_rows[column]), column
    # Each action row knows its entry of the critic table; the artificial rows -1.
    index = {row: position for position, row in enumerate(rows)}
    critic_index = connector_batch[CRITIC_INDEX_COLUMN].numpy()
    assert critic_index[index[("a1", 0)]] == critic_index[index[("a2", 0)]] >= 0
    assert critic_index[index[("a1", 3)]] == -1


def test_the_value_loss_runs_the_critic_once_per_row_of_the_table_in_the_minibatch():
    from maxalaar_reinforcement_learning.group_critic.group_critic_learner import GroupCriticLearner

    learner = GroupCriticLearner.__new__(GroupCriticLearner)
    learner._group_advantage_estimation = GroupAdvantageEstimation(gamma=GAMMA, lambda_=LAMBDA)
    learner._group_advantage_estimation.critic_tables = {"policy": {Columns.OBS: torch.tensor([[0.5], [0.4], [-0.5]])}}
    minibatch = {CRITIC_INDEX_COLUMN: torch.tensor([1, 0, 0, -1, 2])}
    ValueInObservation.rows_valued = 0
    values = learner._values("policy", ValueInObservation(), minibatch)
    assert values.tolist() == pytest.approx([0.4, 0.5, 0.5, 0.5, -0.5])  # -1: an artificial row, of weight 0
    assert ValueInObservation.rows_valued == 3
