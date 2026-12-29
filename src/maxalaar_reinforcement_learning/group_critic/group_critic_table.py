"""The critic table of a critic per group of agents: what PPO and APPO share (group_critic_algorithms.py).

For agents that share their reward and act together (a team), the value of a state is the group's: the critic runs once
per group and time step, and the returns are estimated once per group trajectory. GroupCriticTable, a learner connector
that needs no network (APPO runs it in its aggregator actors), finds these trajectories in the episodes and writes them
into the batch:

    1. the rows of the batch are grouped by episode (chunk), group and time step, from two entries of each agent's
       infos given by the environment: GROUP_INFORMATION_KEY (the agent's group, the same for the whole episode) and
       TIME_INFORMATION_KEY (the environment's time step, counted from the reset);
    2. a group's trajectory is a run of consecutive time steps where some member acts; two fragments of one episode
       with a gap between them (the middle fragment went to another batch) make two trajectories;
    3. the critic table has one entry per group and time step, then one after the trajectory's last step that
       bootstraps it: the value at the next time step, from the artificial row (AddOneTsToEpisodesAndTruncate, run
       before) of a member not terminated; none (every member terminated, the episode ended): no bootstrap, 0;
    4. an entry's input is the critic's input in the infos of a member then (CRITIC_OBSERVATION_INFORMATION_KEY: stored
       once per group, the agents' observations without it), or else the observation of a member's row (the critic's
       input must then be the same for every member: a critic seen from no agent).

Columns of the rows:
    CRITIC_INDEX_COLUMN  the entry of the row's group and time step, -1 on the artificial rows;
    WEIGHT_COLUMN        1 / (members acting at that time step) on the rows of action, 0 on the artificial rows: a mean
                         weighted by it counts each time step of a group once.
Columns of the table, one item per entry (not per row):
    CRITIC_TABLE_COLUMN       the critic's inputs (observations);
    TABLE_TRAJECTORY_COLUMN   the entry's trajectory;
    TABLE_STEP_COLUMN         its step in the trajectory (a bootstrap entry: the trajectory's length);
    TABLE_BOOTSTRAP_COLUMN    1 on bootstrap entries.
PPO takes the table out of the batch before cutting it into minibatches (GroupAdvantageEstimation); APPO keeps it in
the batch, which it neither cuts nor shuffles.

A table per policy, in its own batch; with one critic for every policy (critic_module.py), one table of the rows of all
the policies, in the batch of the critic's module: the members of a group are counted together whatever their policy.

The functions after the connector work on the table in the losses and estimators (torch).
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import tree
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModule
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.typing import EpisodeType

torch, _ = try_import_torch()

GROUP_INFORMATION_KEY = "critic_group"
TIME_INFORMATION_KEY = "critic_time"
# Optional: the critic's input, in the infos of one member per group and time step (a member acting then, or not
# terminated for the bootstrap), so that RLlib stores it once per group instead of in every agent's observation.
CRITIC_OBSERVATION_INFORMATION_KEY = "critic_observation"

CRITIC_INDEX_COLUMN = "critic_index"
WEIGHT_COLUMN = "critic_weight"
CRITIC_TABLE_COLUMN = "critic_table"
TABLE_TRAJECTORY_COLUMN = "critic_table_trajectory"
TABLE_STEP_COLUMN = "critic_table_step"
TABLE_BOOTSTRAP_COLUMN = "critic_table_bootstrap"
TABLE_COLUMNS = (CRITIC_TABLE_COLUMN, TABLE_TRAJECTORY_COLUMN, TABLE_STEP_COLUMN, TABLE_BOOTSTRAP_COLUMN)


def group_layout(rows: List[tuple]) -> dict:
    """The table of rows given as (group key, time, artificial, terminated), in the batch's order.

    Returns numpy arrays: CRITIC_INDEX_COLUMN and WEIGHT_COLUMN (one per row), TABLE_TRAJECTORY_COLUMN,
    TABLE_STEP_COLUMN and TABLE_BOOTSTRAP_COLUMN (one per entry), and "sources": for each entry, (group key, time) and
    the row whose observation is the critic's input when the infos give none.
    """
    number_of_rows = len(rows)
    critic_index = np.full(number_of_rows, -1, dtype=np.int64)
    weights = np.zeros(number_of_rows, dtype=np.float32)
    # Group -> time step -> its rows of action; and its artificial rows of members not terminated.
    action_rows = defaultdict(lambda: defaultdict(list))
    bootstrap_rows = defaultdict(lambda: defaultdict(list))
    for index, (key, time, artificial, terminated) in enumerate(rows):
        if not artificial:
            action_rows[key][time].append(index)
        elif not terminated:
            bootstrap_rows[key][time].append(index)

    sources, table_trajectory, table_step, table_bootstrap = [], [], [], []
    trajectory = 0
    for key, by_time in action_rows.items():
        times = sorted(by_time)
        runs, start = [], 0
        for position in range(1, len(times) + 1):
            if position == len(times) or times[position] != times[position - 1] + 1:
                runs.append(times[start:position])
                start = position
        for run in runs:
            for step, time in enumerate(run):
                members = by_time[time]
                critic_index[members] = len(sources)
                weights[members] = 1.0 / len(members)
                sources.append(((key, time), members[0]))
                table_trajectory.append(trajectory)
                table_step.append(step)
                table_bootstrap.append(0)
            following = bootstrap_rows[key].get(run[-1] + 1)
            if following:
                sources.append(((key, run[-1] + 1), following[0]))
                table_trajectory.append(trajectory)
                table_step.append(len(run))
                table_bootstrap.append(1)
            trajectory += 1
    return {
        CRITIC_INDEX_COLUMN: critic_index,
        WEIGHT_COLUMN: weights,
        TABLE_TRAJECTORY_COLUMN: np.array(table_trajectory, dtype=np.int64),
        TABLE_STEP_COLUMN: np.array(table_step, dtype=np.int64),
        TABLE_BOOTSTRAP_COLUMN: np.array(table_bootstrap, dtype=np.int64),
        "sources": sources,
    }


class GroupCriticTable(ConnectorV2):
    """Writes the columns of the rows into each module's batch, and those of the table into the same batch, or into the
    batch of ``shared_critic``, the module of the one critic of every policy: after RLlib's BatchIndividualItems (the
    batch is per module, numpy), before NumpyToTensor (group_critic_algorithms.py puts it there)."""

    def __init__(
        self, input_observation_space=None, input_action_space=None, *, shared_critic: Optional[str] = None, **kwargs
    ):
        super().__init__(input_observation_space, input_action_space, **kwargs)
        self.shared_critic = shared_critic

    def __call__(
        self,
        *,
        rl_module: MultiRLModule,
        episodes: List[EpisodeType],
        batch: Dict[str, Any],
        **kwargs,
    ):
        if Columns.OBS in batch or Columns.REWARDS in batch:
            raise ValueError("a critic per group needs multi-agent episodes (a batch per module)")
        # The rows of each module, in the order of RLlib's batch: its single-agent episodes one after the other, one row
        # per time step of each (its artificial last one included).
        rows_by_module = defaultdict(list)
        # Module -> (group key, time) -> the critic's input given in the infos of a member then.
        inputs_by_module = defaultdict(dict)
        for episode in self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False):
            length = len(episode)
            for row, information in enumerate(episode.get_infos(slice(0, length))):
                if GROUP_INFORMATION_KEY not in information or TIME_INFORMATION_KEY not in information:
                    raise ValueError(
                        f"agent {episode.agent_id}: its infos need {GROUP_INFORMATION_KEY!r} and "
                        f"{TIME_INFORMATION_KEY!r} for a critic per group"
                    )
                key = (episode.multi_agent_episode_id, information[GROUP_INFORMATION_KEY])
                time = int(information[TIME_INFORMATION_KEY])
                rows_by_module[episode.module_id].append((key, time, row == length - 1, episode.is_terminated))
                if CRITIC_OBSERVATION_INFORMATION_KEY in information:
                    inputs_by_module[episode.module_id][(key, time)] = information[CRITIC_OBSERVATION_INFORMATION_KEY]

        modules = [module_id for module_id in rows_by_module if module_id in batch]
        for module_id in modules:
            number_of_rows = len(batch[module_id][Columns.REWARDS])
            if len(rows_by_module[module_id]) != number_of_rows:
                raise ValueError(f"{len(rows_by_module[module_id])} rows from the episodes, {number_of_rows} in the batch")
        if self.shared_critic is None:
            for module_id in modules:
                self._write_table(batch, module_id, [module_id], rows_by_module, inputs_by_module)
        elif modules:
            batch[self.shared_critic] = {}
            self._write_table(batch, self.shared_critic, modules, rows_by_module, inputs_by_module)
        return batch

    @staticmethod
    def _write_table(batch: dict, critic: str, modules: List[str], rows_by_module: dict, inputs_by_module: dict) -> None:
        """The table of the rows of ``modules``, one module after the other, into the batch of ``critic``."""
        layout = group_layout([row for module_id in modules for row in rows_by_module[module_id]])
        sources = layout.pop("sources")
        inputs = {group_time: value for module_id in modules for group_time, value in inputs_by_module[module_id].items()}
        if inputs:
            missing = [group_time for group_time, _ in sources if group_time not in inputs]
            if missing:
                raise ValueError(
                    f"group {missing[0][0][1]!r} at time {missing[0][1]}: no member's infos give "
                    f"{CRITIC_OBSERVATION_INFORMATION_KEY!r}"
                )
            table = tree.map_structure(lambda *leaves: np.stack(leaves), *[inputs[source] for source, _ in sources])
        else:
            entry_rows = np.array([row for _, row in sources], dtype=np.int64)
            table = tree.map_structure(
                lambda *columns: select_rows(np.concatenate(columns) if len(columns) > 1 else columns[0], entry_rows),
                *[batch[module_id][Columns.OBS] for module_id in modules],
            )
        ends = np.cumsum([len(rows_by_module[module_id]) for module_id in modules])[:-1]
        for column in (CRITIC_INDEX_COLUMN, WEIGHT_COLUMN):
            for module_id, values in zip(modules, np.split(layout.pop(column), ends)):
                batch[module_id][column] = values
        batch[critic].update(layout)
        batch[critic][CRITIC_TABLE_COLUMN] = table


class TableLayout:
    """The trajectories of a critic table (torch): an entry's place in a [step, trajectory] layout, padded after each
    trajectory's end, and the bootstrap entries apart."""

    def __init__(self, trajectory: "torch.Tensor", step: "torch.Tensor", bootstrap: "torch.Tensor"):
        self.trajectory = trajectory.long()
        self.step = step.long()
        self.is_bootstrap = bootstrap.bool()
        self.is_step = ~self.is_bootstrap
        self.number_of_entries = len(self.trajectory)
        device = self.trajectory.device
        self.number_of_trajectories = int(self.trajectory.max().item()) + 1 if self.number_of_entries else 0
        self.lengths = torch.zeros(self.number_of_trajectories, dtype=torch.long, device=device).scatter_reduce(
            0, self.trajectory[self.is_step], self.step[self.is_step] + 1, reduce="amax", include_self=True
        )
        self.number_of_steps = int(self.lengths.max().item()) if self.number_of_trajectories else 0
        # The flat place of each step entry in [number_of_steps, number_of_trajectories].
        self._places = self.step[self.is_step] * self.number_of_trajectories + self.trajectory[self.is_step]

    def time_major(self, per_entry: "torch.Tensor") -> "torch.Tensor":
        """[number_of_steps, number_of_trajectories]: each step entry at its place, 0 on padding (keeps the graph)."""
        flat = torch.zeros(
            self.number_of_steps * self.number_of_trajectories, dtype=per_entry.dtype, device=per_entry.device
        ).index_copy(0, self._places, per_entry[self.is_step])
        return flat.reshape(self.number_of_steps, self.number_of_trajectories)

    def bootstrap_values(self, per_entry: "torch.Tensor") -> "torch.Tensor":
        """[number_of_trajectories]: the bootstrap entry's, 0 for a trajectory without (its episode ended)."""
        return torch.zeros(self.number_of_trajectories, dtype=per_entry.dtype, device=per_entry.device).index_copy(
            0, self.trajectory[self.is_bootstrap], per_entry[self.is_bootstrap]
        )

    def per_entry(self, time_major: "torch.Tensor") -> "torch.Tensor":
        """Back from [step, trajectory] to the entries (0 on the bootstrap entries)."""
        values = torch.zeros(self.number_of_entries, dtype=time_major.dtype, device=time_major.device)
        values[self.is_step] = time_major.reshape(-1)[self._places]
        return values


def table_layout(module_batch: dict) -> TableLayout:
    return TableLayout(
        torch.as_tensor(module_batch[TABLE_TRAJECTORY_COLUMN]),
        torch.as_tensor(module_batch[TABLE_STEP_COLUMN]),
        torch.as_tensor(module_batch[TABLE_BOOTSTRAP_COLUMN]),
    )


def entry_mean(per_row: "torch.Tensor", critic_index: "torch.Tensor", number_of_entries: int) -> "torch.Tensor":
    """Per entry, the mean of its rows' values (0 for an entry of no row: a bootstrap entry)."""
    acting = critic_index >= 0
    indices = critic_index[acting]
    values = per_row[acting].to(torch.float32)
    sums = torch.zeros(number_of_entries, dtype=values.dtype, device=values.device).index_add(0, indices, values)
    counts = torch.zeros_like(sums).index_add(0, indices, torch.ones_like(values))
    return sums / torch.clamp(counts, min=1.0)


def entry_sum(per_row: "torch.Tensor", critic_index: "torch.Tensor", number_of_entries: int) -> "torch.Tensor":
    """Per entry, the sum of its rows' values."""
    acting = critic_index >= 0
    values = per_row[acting]
    return torch.zeros(number_of_entries, dtype=values.dtype, device=values.device).index_add(
        0, critic_index[acting], values
    )


def per_row(per_entry: "torch.Tensor", critic_index: "torch.Tensor") -> "torch.Tensor":
    """Each row its entry's value, 0 on the artificial rows (-1)."""
    acting = critic_index >= 0
    values = torch.zeros(len(critic_index), dtype=per_entry.dtype, device=per_entry.device)
    values[acting] = per_entry[critic_index[acting]]
    return values


def standardized(advantages: "torch.Tensor", acting: "torch.Tensor") -> "torch.Tensor":
    """The advantages of the rows of action standardized (mean 0, standard deviation 1, as RLlib's PPO), 0 elsewhere."""
    standardized_advantages = torch.zeros_like(advantages)
    if bool(acting.any()):
        values = advantages[acting]
        standard_deviation = torch.clamp(values.std(unbiased=False), min=1e-4)
        standardized_advantages[acting] = (values - values.mean()) / standard_deviation
    return standardized_advantages


def select_rows(value, indices):
    """Rows ``indices`` of a (nested) column."""
    if isinstance(value, dict):
        return {key: select_rows(leaf, indices) for key, leaf in value.items()}
    if torch is not None and isinstance(value, torch.Tensor):
        return value[torch.as_tensor(indices, device=value.device)]
    return np.asarray(value)[indices]


def completed_observation(observation: dict, table: dict, critic_index: "torch.Tensor", space) -> dict:
    """The rows' observations with the keys the module expects (``space``) and the rows lack, from the critic table
    (the row's group and time step; the artificial rows, -1, get entry 0's: their loss is masked). The keys left out of
    the agents' observations by the environment, once per group in the critic's input (group_observation.py)."""
    missing = [key for key in getattr(space, "spaces", {}) if key not in observation]
    if not missing:
        return observation
    indices = critic_index.long().clamp(min=0)
    return {**observation, **{key: select_rows(table[key], indices) for key in missing}}
