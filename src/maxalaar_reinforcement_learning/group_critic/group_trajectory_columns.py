"""The trajectories of groups of agents in a train batch, for APPO with a critic per group (group_vtrace.py).

For agents that share their reward and act together (a team), V-trace runs once per group, on the group's trajectory:
its value at each time step is the group's, its reward the mean of its members' (the same with a shared reward). This
connector finds these trajectories in the episodes and writes them into the batch as columns, one item per row, the way
RLlib writes its own (AddColumnsFromEpisodesToTrainBatch): it needs no network, so that it can run in RLlib's
aggregator actors (other processes), and the loss (GroupCriticAPPOLearner) rebuilds the trajectories from the columns.

    1. the rows are grouped by episode, group and time step, from two entries of each agent's infos given by the
       environment: GROUP_INFORMATION_KEY (the agent's group) and TIME_INFORMATION_KEY (the environment's time step);
    2. a group's trajectory is a run of consecutive time steps where some member acts; two fragments of one episode
       with a gap between them (the middle fragment went to another batch) make two trajectories;
    3. after its last step, a trajectory is bootstrapped with the value at the next time step, from the artificial row
       (AddOneTsToEpisodesAndTruncate, run before) of a member not terminated; none: every member is terminated, 0.

Columns (int64, -1 where they do not apply):
    TRAJECTORY_COLUMN  the row's trajectory in the batch, on the rows of actions (-1 on artificial rows);
    STEP_COLUMN        its step in the trajectory, from 0;
    ENTRY_COLUMN       1 on one row of action per trajectory and step: the critic runs on it (its input must be the
                       same for every member: a critic seen from no agent), 0 elsewhere;
    BOOTSTRAP_COLUMN   on one artificial row per bootstrapped trajectory: the trajectory; the critic runs on it too.
The loss uses every row of a batch together: the batch must not be cut into minibatches (minibatch_size None).
"""

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModule
from ray.rllib.utils.typing import EpisodeType

from maxalaar_reinforcement_learning.group_critic.group_advantage_estimation import (
    CRITIC_OBSERVATION_INFORMATION_KEY,
    GROUP_INFORMATION_KEY,
    TIME_INFORMATION_KEY,
)

TRAJECTORY_COLUMN = "group_trajectory"
STEP_COLUMN = "group_step"
ENTRY_COLUMN = "group_entry"
BOOTSTRAP_COLUMN = "group_bootstrap"
COLUMNS = (TRAJECTORY_COLUMN, STEP_COLUMN, ENTRY_COLUMN, BOOTSTRAP_COLUMN)


def group_trajectory_columns(rows: List[tuple]) -> Dict[str, np.ndarray]:
    """The columns of rows given as (group key, time, artificial, terminated), in the batch's order."""
    number_of_rows = len(rows)
    columns = {column: np.full(number_of_rows, -1, dtype=np.int64) for column in COLUMNS}
    columns[ENTRY_COLUMN][:] = 0

    # Group -> time step -> its rows of action; and its artificial rows of members not terminated.
    action_rows = defaultdict(lambda: defaultdict(list))
    bootstrap_rows = defaultdict(lambda: defaultdict(list))
    for index, (key, time, artificial, terminated) in enumerate(rows):
        if not artificial:
            action_rows[key][time].append(index)
        elif not terminated:
            bootstrap_rows[key][time].append(index)

    trajectory = 0
    for key, by_time in action_rows.items():
        times = sorted(by_time)
        # Runs of consecutive time steps.
        runs, start = [], 0
        for position in range(1, len(times) + 1):
            if position == len(times) or times[position] != times[position - 1] + 1:
                runs.append(times[start:position])
                start = position
        for run in runs:
            for step, time in enumerate(run):
                members = by_time[time]
                columns[TRAJECTORY_COLUMN][members] = trajectory
                columns[STEP_COLUMN][members] = step
                columns[ENTRY_COLUMN][members[0]] = 1
            following = bootstrap_rows[key].get(run[-1] + 1)
            if following:
                columns[BOOTSTRAP_COLUMN][following[0]] = trajectory
            trajectory += 1
    return columns


class GroupTrajectoryColumns(ConnectorV2):
    def __call__(
        self,
        *,
        rl_module: MultiRLModule,
        episodes: List[EpisodeType],
        batch: Dict[str, Any],
        **kwargs,
    ):
        # Every row of the batch, in the order RLlib writes them: single-agent episode after single-agent episode, one
        # row per time step of each (its artificial last one included).
        single_agent_episodes = list(self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False))
        rows_by_module = defaultdict(list)
        for episode in single_agent_episodes:
            length = len(episode)
            for row, information in enumerate(episode.get_infos(slice(0, length))):
                if GROUP_INFORMATION_KEY not in information or TIME_INFORMATION_KEY not in information:
                    raise ValueError(
                        f"agent {episode.agent_id}: its infos need {GROUP_INFORMATION_KEY!r} and "
                        f"{TIME_INFORMATION_KEY!r} for a critic per group"
                    )
                if CRITIC_OBSERVATION_INFORMATION_KEY in information:
                    raise ValueError(
                        f"the critic's input in the infos ({CRITIC_OBSERVATION_INFORMATION_KEY!r}) is not supported with "
                        "APPO: the critic reads the agents' observations"
                    )
                key = (episode.multi_agent_episode_id, information[GROUP_INFORMATION_KEY])
                rows_by_module[episode.module_id].append(
                    (key, int(information[TIME_INFORMATION_KEY]), row == length - 1, episode.is_terminated)
                )

        # Trajectories numbered per module (each module's batch apart), then cut back into each episode's rows.
        columns_by_module = {module_id: group_trajectory_columns(rows) for module_id, rows in rows_by_module.items()}
        positions = defaultdict(int)
        for episode in single_agent_episodes:
            module_id, length = episode.module_id, len(episode)
            start = positions[module_id]
            positions[module_id] += length
            for column, data in columns_by_module[module_id].items():
                self.add_n_batch_items(
                    batch,
                    column,
                    items_to_add=list(data[start : start + length]),
                    num_items=length,
                    single_agent_episode=episode,
                )
        return batch
