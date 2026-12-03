"""APPO with a critic per group of agents: group_vtrace against RLlib's V-trace, and the trajectory columns that
GroupTrajectoryColumns writes from RLlib's own multi-agent episodes, extended as APPO's learner pipeline extends them."""

import numpy as np
import torch
from ray.rllib.algorithms.impala.torch.vtrace_torch_v2 import vtrace_torch
from ray.rllib.utils.postprocessing.episodes import add_one_ts_to_episodes_and_truncate

from maxalaar_reinforcement_learning.group_critic.group_trajectory_columns import (
    BOOTSTRAP_COLUMN,
    COLUMNS,
    ENTRY_COLUMN,
    STEP_COLUMN,
    TRAJECTORY_COLUMN,
    GroupTrajectoryColumns,
    group_trajectory_columns,
)
from maxalaar_reinforcement_learning.group_critic.group_vtrace import group_vtrace
from tests.test_group_critic import two_groups_episode

GAMMA = 0.9


def random_trajectories(steps: int, trajectories: int, seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        "log_rhos": torch.randn(steps, trajectories, generator=generator) * 0.5,
        "rewards": torch.randn(steps, trajectories, generator=generator),
        "values": torch.randn(steps, trajectories, generator=generator),
        "bootstrap_values": torch.randn(trajectories, generator=generator),
    }


def test_group_vtrace_is_rllibs_vtrace_on_trajectories_of_one_length():
    data = random_trajectories(6, 4)
    vs, pg_advantages = group_vtrace(
        **data, lengths=torch.full((4,), 6), gamma=GAMMA, clip_rho_threshold=1.0, clip_pg_rho_threshold=1.0
    )
    # RLlib's: the target policy's log-probabilities minus the behaviour's are the log ratios.
    expected_vs, expected_pg = vtrace_torch(
        target_action_log_probs=data["log_rhos"],
        behaviour_action_log_probs=torch.zeros_like(data["log_rhos"]),
        discounts=torch.full_like(data["log_rhos"], GAMMA),
        rewards=data["rewards"],
        values=data["values"],
        bootstrap_values=data["bootstrap_values"],
        clip_rho_threshold=1.0,
        clip_pg_rho_threshold=1.0,
    )
    assert torch.allclose(vs, expected_vs, atol=1e-6)
    assert torch.allclose(pg_advantages, expected_pg, atol=1e-6)


def test_a_shorter_trajectory_is_the_same_as_alone_and_its_padding_is_ignored():
    data = random_trajectories(6, 2, seed=1)
    lengths = torch.tensor([6, 3])
    vs, pg_advantages = group_vtrace(**data, lengths=lengths, gamma=GAMMA, clip_pg_rho_threshold=None)
    alone = {key: value[:3, 1:2] if value.dim() == 2 else value[1:2] for key, value in data.items()}
    alone_vs, alone_pg = group_vtrace(**alone, lengths=torch.tensor([3]), gamma=GAMMA, clip_pg_rho_threshold=None)
    assert torch.allclose(vs[:3, 1:2], alone_vs, atol=1e-6)
    assert torch.allclose(pg_advantages[:3, 1:2], alone_pg, atol=1e-6)
    assert torch.equal(vs[3:, 1], torch.zeros(3)) and torch.equal(pg_advantages[3:, 1], torch.zeros(3))
    # Changing the padding changes nothing.
    data["values"][3:, 1] = 100.0
    again, _ = group_vtrace(**data, lengths=lengths, gamma=GAMMA, clip_pg_rho_threshold=None)
    assert torch.allclose(vs, again)


def written_columns(episodes) -> dict:
    """The columns GroupTrajectoryColumns writes, by (agent, row of its episode), after APPO's AddOneTs."""
    connector = GroupTrajectoryColumns()
    single_agent_episodes = list(connector.single_agent_episode_iterator(episodes, agents_that_stepped_only=False))
    add_one_ts_to_episodes_and_truncate(single_agent_episodes)
    batch = {}
    connector(rl_module=None, episodes=episodes, batch=batch)
    columns = {}
    for single in single_agent_episodes:
        key = next(key for key in batch[TRAJECTORY_COLUMN] if key[1] == single.agent_id)
        for row in range(len(single)):
            columns[(single.agent_id, row)] = {column: int(batch[column][key][row]) for column in COLUMNS}
    return columns


def test_each_group_is_one_trajectory_valued_once_per_time_step():
    columns = written_columns([two_groups_episode()])
    # Group A: a1 acts at times 0, 1, 2, a2 at time 0 only (it died at time 1); group B: b1.
    a, b = columns[("a1", 0)][TRAJECTORY_COLUMN], columns[("b1", 0)][TRAJECTORY_COLUMN]
    assert {a, b} == {0, 1}
    assert [columns[("a1", row)][STEP_COLUMN] for row in range(3)] == [0, 1, 2]
    assert columns[("a2", 0)][TRAJECTORY_COLUMN] == a and columns[("a2", 0)][STEP_COLUMN] == 0
    # One entry per group and time step: at time 0, a1 or a2, not both.
    assert columns[("a1", 0)][ENTRY_COLUMN] + columns[("a2", 0)][ENTRY_COLUMN] == 1
    assert sum(values[ENTRY_COLUMN] for values in columns.values()) == 6
    # The artificial rows act not; the game ended (every member terminated): no bootstrap.
    for row in [("a1", 3), ("a2", 1), ("b1", 3)]:
        assert columns[row][TRAJECTORY_COLUMN] == -1 and columns[row][ENTRY_COLUMN] == 0
    assert all(values[BOOTSTRAP_COLUMN] == -1 for values in columns.values())


def test_a_chunk_cut_before_the_end_is_bootstrapped_from_a_living_member():
    first_part = two_groups_episode(steps=2)
    first_part.cut()
    columns = written_columns([first_part])
    a, b = columns[("a1", 0)][TRAJECTORY_COLUMN], columns[("b1", 0)][TRAJECTORY_COLUMN]
    # After time 1: a1 (alive, not a2 who died) and b1 see time 2, their artificial rows.
    assert columns[("a1", 2)][BOOTSTRAP_COLUMN] == a
    assert columns[("b1", 2)][BOOTSTRAP_COLUMN] == b
    assert columns[("a2", 1)][BOOTSTRAP_COLUMN] == -1


def test_two_fragments_with_a_gap_make_two_trajectories():
    # One group, rows (key, time, artificial, terminated): times 0, 1 then 3, 4 (time 2 went to another batch), the
    # artificial row of the first fragment at time 2 and of the second at time 5.
    group = ("episode", "A")
    rows = [
        (group, 0, False, False),
        (group, 1, False, False),
        (group, 2, True, False),
        (group, 3, False, False),
        (group, 4, False, False),
        (group, 5, True, False),
    ]
    columns = group_trajectory_columns(rows)
    assert list(columns[TRAJECTORY_COLUMN]) == [0, 0, -1, 1, 1, -1]
    assert list(columns[STEP_COLUMN]) == [0, 1, -1, 0, 1, -1]
    assert list(columns[BOOTSTRAP_COLUMN]) == [-1, -1, 0, -1, -1, 1]
