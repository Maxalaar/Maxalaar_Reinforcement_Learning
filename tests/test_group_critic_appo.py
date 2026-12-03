"""APPO with a critic per group of agents: group_vtrace against RLlib's V-trace, the critic table GroupCriticTable
writes (the same as PPO's) from RLlib's own multi-agent episodes, and GroupCriticAPPOLearner's loss on it."""

import numpy as np
import pytest
import torch
from ray.rllib.algorithms.impala.torch.vtrace_torch_v2 import vtrace_torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.distribution.torch.torch_distribution import TorchCategorical
from ray.rllib.core.rl_module.apis import TARGET_NETWORK_ACTION_DIST_INPUTS

from maxalaar_reinforcement_learning.group_critic.group_critic_appo_learner import GroupCriticAPPOLearner
from maxalaar_reinforcement_learning.group_critic.group_critic_learner import STANDARDIZE_ADVANTAGES_KEY
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_INDEX_COLUMN,
    CRITIC_TABLE_COLUMN,
    TABLE_BOOTSTRAP_COLUMN,
    TABLE_STEP_COLUMN,
    TABLE_TRAJECTORY_COLUMN,
    group_layout,
)
from maxalaar_reinforcement_learning.group_critic.group_estimators import group_vtrace
from tests.test_group_critic import group_advantages, tabled, two_groups_episode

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


def table_by_row(episodes) -> tuple[dict, dict]:
    """The batch GroupCriticTable writes, and the position of each (agent, row of its episode)."""
    batch, rows = tabled(episodes)
    return batch["policy"], {row: position for position, row in enumerate(rows)}


def test_each_group_is_one_trajectory_valued_once_per_time_step():
    batch, index = table_by_row([two_groups_episode()])
    critic_index = batch[CRITIC_INDEX_COLUMN]
    trajectory, step = batch[TABLE_TRAJECTORY_COLUMN], batch[TABLE_STEP_COLUMN]
    # Group A: a1 acts at times 0, 1, 2, a2 at time 0 only (it died at time 1); group B: b1.
    a1 = [int(critic_index[index[("a1", row)]]) for row in range(3)]
    b1 = [int(critic_index[index[("b1", row)]]) for row in range(3)]
    assert [int(step[entry]) for entry in a1] == [0, 1, 2]
    assert len({int(trajectory[entry]) for entry in a1}) == 1
    assert int(trajectory[a1[0]]) != int(trajectory[b1[0]])
    # a2 shares a1's entry at time 0: one entry per group and time step.
    assert int(critic_index[index[("a2", 0)]]) == a1[0]
    assert len(trajectory) == 6
    # The artificial rows act not; the game ended (every member terminated): no bootstrap.
    for row in [("a1", 3), ("a2", 1), ("b1", 3)]:
        assert int(critic_index[index[row]]) == -1
    assert int(batch[TABLE_BOOTSTRAP_COLUMN].sum()) == 0
    # The table: the observation of a member's row at each entry (the critic seen from no agent).
    assert batch[CRITIC_TABLE_COLUMN][a1[1]].tolist() == pytest.approx([0.4])


def test_a_chunk_cut_before_the_end_is_bootstrapped_from_a_living_member():
    first_part = two_groups_episode(steps=2)
    first_part.cut()
    batch, index = table_by_row([first_part])
    bootstrap = batch[TABLE_BOOTSTRAP_COLUMN].bool()
    assert int(bootstrap.sum()) == 2
    # After time 1: a1 (alive, not a2 who died) and b1 see time 2; their observations are the bootstrap entries'.
    assert sorted(batch[CRITIC_TABLE_COLUMN][bootstrap].reshape(-1).tolist()) == pytest.approx([-0.3, 0.3])
    a = int(batch[TABLE_TRAJECTORY_COLUMN][int(batch[CRITIC_INDEX_COLUMN][index[("a1", 0)]])])
    a_bootstrap = int(torch.nonzero(bootstrap & (batch[TABLE_TRAJECTORY_COLUMN] == a))[0])
    assert int(batch[TABLE_STEP_COLUMN][a_bootstrap]) == 2  # after the trajectory's two steps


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
    layout = group_layout(rows)
    assert list(layout[CRITIC_INDEX_COLUMN]) == [0, 1, -1, 3, 4, -1]
    assert list(layout[TABLE_TRAJECTORY_COLUMN]) == [0, 0, 0, 1, 1, 1]
    assert list(layout[TABLE_STEP_COLUMN]) == [0, 1, 2, 0, 1, 2]
    assert list(layout[TABLE_BOOTSTRAP_COLUMN]) == [0, 0, 1, 0, 0, 1]
    assert [source[1] for source in layout["sources"]] == [0, 1, 2, 3, 4, 5]


class _Metrics:
    def log_dict(self, values, **kwargs):
        self.logged = {key: float(value) for key, value in values.items()}


class _Module:
    """Uniform policies over 3 actions (current, target and behaviour alike: every ratio 1); the critic, the table's
    first number."""

    def unwrapped(self):
        return self

    def get_train_action_dist_cls(self):
        return TorchCategorical

    def forward_target(self, batch):
        return {TARGET_NETWORK_ACTION_DIST_INPUTS: torch.zeros(len(batch[Columns.REWARDS]), 3)}

    def compute_values(self, batch):
        return batch[Columns.OBS][:, 0]


class _Configuration:
    gamma = GAMMA
    vtrace_clip_rho_threshold = 1.0
    vtrace_clip_pg_rho_threshold = 1.0
    clip_param = 0.2
    use_kl_loss = False
    vf_loss_coeff = 0.5


class _Scheduler:
    def get_current_value(self):
        return 0.0


def appo_loss(episodes, standardize: bool) -> dict:
    """GroupCriticAPPOLearner's loss on the batch GroupCriticTable writes: its logged results."""
    batch, _ = tabled(episodes)
    batch = batch["policy"]
    number_of_rows = len(batch[Columns.REWARDS])
    batch[Columns.ACTIONS] = torch.zeros(number_of_rows, dtype=torch.long)
    batch[Columns.ACTION_LOGP] = torch.full((number_of_rows,), float(np.log(1 / 3)))
    learner = GroupCriticAPPOLearner.__new__(GroupCriticAPPOLearner)
    learner._module = {"policy": _Module()}
    learner.config = type("Config", (), {"learner_config_dict": {STANDARDIZE_ADVANTAGES_KEY: standardize}})()
    learner.metrics = _Metrics()
    learner.entropy_coeff_schedulers_per_module = {"policy": _Scheduler()}
    learner.curr_kl_coeffs_per_module = {"policy": torch.tensor(0.0)}
    learner.compute_loss_for_module(
        module_id="policy",
        config=_Configuration(),
        batch=batch,
        fwd_out={Columns.ACTION_DIST_INPUTS: torch.zeros(number_of_rows, 3)},
    )
    return learner.metrics.logged


def test_on_policy_the_appo_loss_takes_each_groups_returns_once_per_time_step():
    logged = appo_loss([two_groups_episode()], standardize=False)
    # On policy, V-trace is GAE with lambda 1. Group A: values 0.5, 0.4, 0.3, rewards 0, 0, 1; B the opposite.
    a = group_advantages(np.array([0.5, 0.4, 0.3]), np.array([0.0, 0.0, 1.0]), 0.0, GAMMA, 1.0)
    b = group_advantages(np.array([-0.5, -0.4, -0.3]), np.array([0.0, 0.0, -1.0]), 0.0, GAMMA, 1.0)
    # Each acting row its group's advantage (a2 at time 0 too): the policy loss is minus their mean.
    rows = [a[0], a[0], a[1], a[2], b[0], b[1], b[2]]
    assert logged["policy_loss"] == pytest.approx(-np.mean(rows), abs=1e-6)
    # The value loss: each group and time step once, 0.5 * (V - vs)^2 with vs the returns.
    assert logged["vf_loss"] == pytest.approx(0.5 * np.mean(np.concatenate([a, b]) ** 2), abs=1e-6)
    assert logged["number_of_group_trajectories"] == 2
    assert logged["group_absolute_log_rho_mean"] == pytest.approx(0.0, abs=1e-6)


def test_the_appo_advantages_are_standardized_as_ppos():
    # Standardized, the mean of the acting rows' advantages is 0: so is the policy loss with every ratio 1.
    assert appo_loss([two_groups_episode()], standardize=True)["policy_loss"] == pytest.approx(0.0, abs=1e-6)
