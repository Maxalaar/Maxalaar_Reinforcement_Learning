"""PPO with a critic per group of agents: generalized advantage estimation once per group trajectory.

In place of RLlib's GeneralAdvantageEstimation, after GroupCriticTable (group_critic_table.py), on the learner:

    1. the critic runs once per entry of the critic table (a group and time step, or the bootstrap of a trajectory);
    2. the group's trajectory gets GAE: its reward at a time step is the mean of the rewards of the members acting then
       (the same for all with a shared reward);
    3. every member acting at a time step gets the group's advantage and value target of that step: a member that dies
       (terminated) gets the group's, which holds what follows its death;
    4. the advantages are standardized over the rows of action, as RLlib does (standardize_advantages);
    5. the table leaves the batch, which PPO cuts into minibatches, for critic_tables: GroupCriticLearner reads it there
       (CRITIC_INDEX_COLUMN gives each row its entry).

Stateful (recurrent) modules are not supported.
"""

from typing import Any, Dict, List

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModule
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.typing import EpisodeType

from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_INDEX_COLUMN,
    CRITIC_TABLE_COLUMN,
    TABLE_COLUMNS,
    entry_mean,
    per_row,
    standardized,
    table_layout,
)
from maxalaar_reinforcement_learning.group_critic.group_estimators import group_gae

torch, _ = try_import_torch()


class GroupAdvantageEstimation(ConnectorV2):
    def __init__(
        self,
        input_observation_space=None,
        input_action_space=None,
        *,
        gamma: float,
        lambda_: float,
        standardize_advantages: bool = True,
    ):
        super().__init__(input_observation_space, input_action_space)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.standardize_advantages = standardize_advantages
        # Module -> the critic table of the last batch ({Columns.OBS: the critic's inputs}), read by
        # GroupCriticLearner.
        self.critic_tables: Dict[str, dict] = {}

    def __call__(
        self,
        *,
        rl_module: MultiRLModule,
        episodes: List[EpisodeType],
        batch: Dict[str, Any],
        **kwargs,
    ):
        self.critic_tables = {}
        for module_id, module_batch in batch.items():
            module = rl_module[module_id]
            if not isinstance(module, ValueFunctionAPI):
                continue
            if CRITIC_INDEX_COLUMN not in module_batch:
                raise ValueError("GroupAdvantageEstimation needs the columns of GroupCriticTable, run before it")
            layout = table_layout(module_batch)
            table = {Columns.OBS: module_batch[CRITIC_TABLE_COLUMN]}
            for column in TABLE_COLUMNS:
                del module_batch[column]

            rewards = torch.as_tensor(module_batch[Columns.REWARDS])
            critic_index = torch.as_tensor(module_batch[CRITIC_INDEX_COLUMN], device=rewards.device).long()
            with torch.no_grad():
                values = module.compute_values(table).reshape(-1).to(torch.float32)
            entry_rewards = entry_mean(rewards, critic_index, layout.number_of_entries)
            advantages = group_gae(
                rewards=layout.time_major(entry_rewards),
                values=layout.time_major(values),
                bootstrap_values=layout.bootstrap_values(values),
                lengths=layout.lengths,
                gamma=self.gamma,
                lambda_=self.lambda_,
            )
            entry_advantages = layout.per_entry(advantages)
            row_advantages = per_row(entry_advantages, critic_index)
            value_targets = per_row(entry_advantages + values, critic_index)
            if self.standardize_advantages:
                row_advantages = standardized(row_advantages, critic_index >= 0)
            module_batch[Postprocessing.ADVANTAGES] = row_advantages
            module_batch[Postprocessing.VALUE_TARGETS] = value_targets
            self.critic_tables[module_id] = table
        return batch
