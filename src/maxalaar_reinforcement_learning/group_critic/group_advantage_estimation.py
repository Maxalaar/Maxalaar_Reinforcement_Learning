"""Generalized advantage estimation per group of agents: a critic that values a group, not an agent.

For agents that share their reward and act together (a team), the value of a state is the group's. RLlib computes one
value per agent row and one advantage per agent trajectory; this connector, in place of RLlib's
GeneralAdvantageEstimation, computes them once per group:

    1. the rows of the batch are grouped by episode (chunk), group and time step, from two entries of each agent's
       infos given by the environment: GROUP_INFORMATION_KEY (the agent's group, the same for the whole episode) and
       TIME_INFORMATION_KEY (the environment's time step, counted from the reset);
    2. the critic runs once per group and time step, on the row of a member that acts then (the critic's input must
       be the same for every member: a critic seen from no agent);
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
WEIGHT_COLUMN = "critic_weight"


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
                rows_by_module[module_id].append(
                    (
                        episode.multi_agent_episode_id,
                        information[GROUP_INFORMATION_KEY],
                        int(information[TIME_INFORMATION_KEY]),
                        row == length - 1,  # the artificial row
                        episode.is_terminated,
                    )
                )

        for module_id, rows in rows_by_module.items():
            module = rl_module[module_id]
            if module_id not in batch or not isinstance(module, ValueFunctionAPI):
                continue
            if len(rows) != len(batch[module_id][Columns.REWARDS]):
                raise ValueError(f"{len(rows)} rows from the episodes, {len(batch[module_id][Columns.REWARDS])} in the batch")
            self._estimate(module, batch[module_id], rows)
        return batch

    def _estimate(self, module, module_batch: dict, rows: list) -> None:
        rewards = convert_to_numpy(module_batch[Columns.REWARDS])
        # (episode, group) -> time step -> its action rows; and its artificial rows of members not terminated.
        action_rows = defaultdict(lambda: defaultdict(list))
        bootstrap_rows = defaultdict(lambda: defaultdict(list))
        for index, (episode_id, group, time, artificial, terminated) in enumerate(rows):
            if not artificial:
                action_rows[(episode_id, group)][time].append(index)
            elif not terminated:
                bootstrap_rows[(episode_id, group)][time].append(index)

        # The rows the critic runs on: one per group and time step.
        trajectories = []
        representatives = []
        for key, by_time in action_rows.items():
            times = sorted(by_time)
            following = [time for time in bootstrap_rows[key] if time > times[-1]]
            bootstrap = bootstrap_rows[key][min(following)][0] if following else None
            trajectories.append((times, by_time, len(representatives), bootstrap is not None))
            representatives += [by_time[time][0] for time in times] + ([bootstrap] if bootstrap is not None else [])

        values = self._values(module, module_batch, representatives)

        number_of_rows = len(rows)
        advantages = np.zeros(number_of_rows, dtype=np.float32)
        value_targets = np.zeros(number_of_rows, dtype=np.float32)
        weights = np.zeros(number_of_rows, dtype=np.float32)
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
                acting[members] = True

        mean, standard_deviation = advantages[acting].mean(), advantages[acting].std()
        advantages[acting] = (advantages[acting] - mean) / max(1e-4, standard_deviation)

        # As the rest of the batch: tensors on the learner's device (RLlib's pipeline converts before GAE), else numpy.
        reference = module_batch[Columns.REWARDS]
        device = reference.device if torch is not None and isinstance(reference, torch.Tensor) else None
        for column, data in (
            (Postprocessing.ADVANTAGES, advantages),
            (Postprocessing.VALUE_TARGETS, value_targets),
            (WEIGHT_COLUMN, weights),
        ):
            module_batch[column] = torch.from_numpy(data).to(device) if device is not None else data

    @staticmethod
    def _values(module, module_batch: dict, indices: list) -> np.ndarray:
        """The critic on the rows ``indices`` of the batch."""
        if not indices:
            return np.zeros(0, dtype=np.float32)

        def select(column):
            if torch is not None and isinstance(column, torch.Tensor):
                return column[torch.as_tensor(indices, device=column.device)]
            if isinstance(column, np.ndarray):
                return column[indices]
            return column

        selected = {key: tree.map_structure(select, value) for key, value in module_batch.items()}
        with torch.no_grad():
            return convert_to_numpy(module.compute_values(selected)).astype(np.float32).reshape(-1)
