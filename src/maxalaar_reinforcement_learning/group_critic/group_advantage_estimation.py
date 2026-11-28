"""Generalized advantage estimation per group of agents: a critic that values a group, not an agent.

For agents that share their reward and act together (a team), the value of a state is the group's. RLlib computes one
value per agent row and one advantage per agent trajectory; this connector, in place of RLlib's
GeneralAdvantageEstimation, computes them once per group:

    1. the rows of the batch are grouped by episode (chunk), group and time step, from two entries of each agent's
       infos given by the environment: GROUP_INFORMATION_KEY (the agent's group, the same for the whole episode) and
       TIME_INFORMATION_KEY (the environment's time step, counted from the reset);
    2. the critic runs once per group and time step, on the row of a member that acts then (the critic's input must
       be the same for every member: a critic seen from no agent), or on the input the infos of one member give
       (CRITIC_OBSERVATION_INFORMATION_KEY: stored once per group, the agents' observations without it);
    3. the group's trajectory gets GAE: its reward at a time step is the mean of the rewards of the members acting
       then (the same for all with a shared reward); after its last action of the chunk, it is bootstrapped with the
       value at the next time step from the artificial row (AddOneTsToEpisodesAndTruncate) of a member not terminated,
       or 0 when every member is terminated (the episode ended);
    4. every member acting at a time step gets the group's advantage and value target of that step: a member that
       dies (terminated) gets the group's, which holds what follows its death;
    5. WEIGHT_COLUMN: 1 / (members acting at that time step) on action rows, 0 on artificial rows, so that the value
       loss counts each time step of a group once (GroupCriticLearner).

The advantages are standardized over the action rows, as RLlib does. Stateful (recurrent) modules are not supported.
"""

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import tree
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModule
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.typing import EpisodeType

torch, _ = try_import_torch()

GROUP_INFORMATION_KEY = "critic_group"
TIME_INFORMATION_KEY = "critic_time"
# Optional: the critic's input, in the infos of one member per group and time step (a member acting then, or not
# terminated for the bootstrap), so that RLlib stores it once per group instead of in every agent's observation.
CRITIC_OBSERVATION_INFORMATION_KEY = "critic_observation"
WEIGHT_COLUMN = "critic_weight"
# With the critic's inputs from the infos: each row's row of the critic table (GroupAdvantageEstimation.critic_tables),
# -1 for the artificial rows.
CRITIC_INDEX_COLUMN = "critic_index"


def group_advantages(
    values: np.ndarray, rewards: np.ndarray, bootstrap_value: float, gamma: float, lambda_: float
) -> np.ndarray:
    """GAE of one trajectory: ``values`` and ``rewards`` of its steps, then the value after its last step."""
    advantages = np.zeros(len(values), dtype=np.float32)
    following_value, following_advantage = bootstrap_value, 0.0
    for step in reversed(range(len(values))):
        delta = rewards[step] + gamma * following_value - values[step]
        following_advantage = delta + gamma * lambda_ * following_advantage
        advantages[step] = following_advantage
        following_value = values[step]
    return advantages


class GroupAdvantageEstimation(ConnectorV2):
    def __init__(self, input_observation_space=None, input_action_space=None, *, gamma: float, lambda_: float):
        super().__init__(input_observation_space, input_action_space)
        self.gamma = gamma
        self.lambda_ = lambda_
        # Module -> the critic's inputs of the last batch, one row per group and time step, when the environment gives
        # them in the infos (CRITIC_OBSERVATION_INFORMATION_KEY); CRITIC_INDEX_COLUMN gives each row's. Read by
        # GroupCriticLearner's value loss.
        self.critic_tables: Dict[str, dict] = {}

    def __call__(
        self,
        *,
        rl_module: MultiRLModule,
        episodes: List[EpisodeType],
        batch: Dict[str, Any],
        **kwargs,
    ):
        # The rows of each module, in the order of RLlib's batch: its single-agent episodes one after the other, one row
        # per time step of each (its artificial last one included).
        rows_by_module = defaultdict(list)
        # (module, episode, group, time) -> the critic's input given in the infos of a member then.
        critic_inputs = {}
        for episode in self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False):
            module_id = episode.module_id
            length = len(episode)
            informations = episode.get_infos(slice(0, length))
            for row, information in enumerate(informations):
                if GROUP_INFORMATION_KEY not in information or TIME_INFORMATION_KEY not in information:
                    raise ValueError(
                        f"agent {episode.agent_id}: its infos need {GROUP_INFORMATION_KEY!r} and "
                        f"{TIME_INFORMATION_KEY!r} for a critic per group"
                    )
                key = (episode.multi_agent_episode_id, information[GROUP_INFORMATION_KEY])
                time = int(information[TIME_INFORMATION_KEY])
                rows_by_module[module_id].append((key, time, row == length - 1, episode.is_terminated))
                if CRITIC_OBSERVATION_INFORMATION_KEY in information:
                    critic_inputs[(module_id, key, time)] = information[CRITIC_OBSERVATION_INFORMATION_KEY]

        self.critic_tables = {}
        for module_id, rows in rows_by_module.items():
            module = rl_module[module_id]
            if module_id not in batch or not isinstance(module, ValueFunctionAPI):
                continue
            if len(rows) != len(batch[module_id][Columns.REWARDS]):
                raise ValueError(f"{len(rows)} rows from the episodes, {len(batch[module_id][Columns.REWARDS])} in the batch")
            inputs = {(key, time): value for (module, key, time), value in critic_inputs.items() if module == module_id}
            self._estimate(module_id, module, batch[module_id], rows, inputs)
        return batch

    def _estimate(self, module_id, module, module_batch: dict, rows: list, critic_inputs: dict) -> None:
        """``critic_inputs``: (group key, time) -> the critic's input from the infos; empty: the critic runs on rows."""
        rewards = convert_to_numpy(module_batch[Columns.REWARDS])
        # (episode, group) -> time step -> its action rows; and the times of artificial rows of members not terminated.
        action_rows = defaultdict(lambda: defaultdict(list))
        bootstrap_rows = defaultdict(lambda: defaultdict(list))
        for index, (key, time, artificial, terminated) in enumerate(rows):
            if not artificial:
                action_rows[key][time].append(index)
            elif not terminated:
                bootstrap_rows[key][time].append(index)

        # What the critic runs on: one entry per group and time step, a row of the batch or an input from the infos.
        from_infos = bool(critic_inputs)
        trajectories = []
        entries = []
        for key, by_time in action_rows.items():
            times = sorted(by_time)
            following = [time for time in bootstrap_rows[key] if time > times[-1]]
            bootstrap_time = min(following) if following else None
            trajectories.append((times, by_time, len(entries), bootstrap_time is not None))
            for time in [*times, *([bootstrap_time] if bootstrap_time is not None else [])]:
                if from_infos:
                    if (key, time) not in critic_inputs:
                        raise ValueError(
                            f"group {key[1]!r} at time {time}: no member's infos give {CRITIC_OBSERVATION_INFORMATION_KEY!r}"
                        )
                    entries.append(critic_inputs[(key, time)])
                else:
                    entries.append(by_time[time][0] if time in by_time else bootstrap_rows[key][time][0])

        reference = module_batch[Columns.REWARDS]
        device = reference.device if torch is not None and isinstance(reference, torch.Tensor) else None
        if from_infos:
            table = _stacked(entries, device)
            values = _critic(module, table)
        else:
            values = _critic(module, _selected(module_batch, entries)) if entries else np.zeros(0, np.float32)

        number_of_rows = len(rows)
        advantages = np.zeros(number_of_rows, dtype=np.float32)
        value_targets = np.zeros(number_of_rows, dtype=np.float32)
        weights = np.zeros(number_of_rows, dtype=np.float32)
        critic_index = np.full(number_of_rows, -1, dtype=np.int64)
        acting = np.zeros(number_of_rows, dtype=bool)
        for times, by_time, start, bootstrapped in trajectories:
            trajectory_values = values[start : start + len(times)]
            bootstrap_value = float(values[start + len(times)]) if bootstrapped else 0.0
            trajectory_rewards = np.array([rewards[by_time[time]].mean() for time in times], dtype=np.float32)
            trajectory_advantages = group_advantages(
                trajectory_values, trajectory_rewards, bootstrap_value, self.gamma, self.lambda_
            )
            for step, time in enumerate(times):
                members = by_time[time]
                advantages[members] = trajectory_advantages[step]
                value_targets[members] = trajectory_advantages[step] + trajectory_values[step]
                weights[members] = 1.0 / len(members)
                critic_index[members] = start + step
                acting[members] = True

        mean, standard_deviation = advantages[acting].mean(), advantages[acting].std()
        advantages[acting] = (advantages[acting] - mean) / max(1e-4, standard_deviation)

        columns = [
            (Postprocessing.ADVANTAGES, advantages),
            (Postprocessing.VALUE_TARGETS, value_targets),
            (WEIGHT_COLUMN, weights),
        ]
        if from_infos:
            columns.append((CRITIC_INDEX_COLUMN, critic_index))
            self.critic_tables[module_id] = table
        # As the rest of the batch: tensors on the learner's device (RLlib's pipeline converts before GAE), else numpy.
        for column, data in columns:
            module_batch[column] = torch.from_numpy(data).to(device) if device is not None else data


def _selected(module_batch: dict, indices: list) -> dict:
    """The rows ``indices`` of the batch."""

    def select(column):
        if torch is not None and isinstance(column, torch.Tensor):
            return column[torch.as_tensor(indices, device=column.device)]
        if isinstance(column, np.ndarray):
            return column[indices]
        return column

    return {key: tree.map_structure(select, value) for key, value in module_batch.items()}


def _stacked(inputs: list, device) -> dict:
    """The critic's inputs from the infos as one batch: {Columns.OBS: their leaves stacked}, on ``device``."""
    stacked = tree.map_structure(lambda *leaves: np.stack(leaves), *inputs)
    if device is not None:
        stacked = tree.map_structure(lambda leaf: torch.from_numpy(np.ascontiguousarray(leaf)).to(device), stacked)
    return {Columns.OBS: stacked}


def _critic(module, batch: dict) -> np.ndarray:
    if torch is not None:
        with torch.no_grad():
            return convert_to_numpy(module.compute_values(batch)).astype(np.float32).reshape(-1)
    return convert_to_numpy(module.compute_values(batch)).astype(np.float32).reshape(-1)
