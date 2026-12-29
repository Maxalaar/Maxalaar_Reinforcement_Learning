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

With one critic for every policy (critic_module.py), all this is done once for the rows of all the policies: the same
advantage for every member at a time step, standardized over them all. The batch of the critic's module then holds what it
learns from: the entries where some member acts (CRITIC_INDEX_COLUMN), once each, and their value targets.

Stateful (recurrent) modules are not supported.
"""

from typing import Any, Dict, List, Optional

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
        shared_critic: Optional[str] = None,
    ):
        super().__init__(input_observation_space, input_action_space)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.standardize_advantages = standardize_advantages
        # The module of the one critic of every policy; None: each policy's module has its own.
        self.shared_critic = shared_critic
        # Module (the critic's) -> the critic table of the last batch ({Columns.OBS: the critic's inputs}), read by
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
        if self.shared_critic is not None:
            if self.shared_critic in batch:
                policies = [module_id for module_id in batch if module_id != self.shared_critic]
                self._estimate(rl_module, batch, self.shared_critic, policies)
            return batch
        for module_id in list(batch):
            if isinstance(rl_module[module_id], ValueFunctionAPI):
                self._estimate(rl_module, batch, module_id, [module_id])
        return batch

    def _estimate(self, rl_module: MultiRLModule, batch: Dict[str, Any], critic: str, policies: List[str]) -> None:
        """The advantages and value targets of the rows of ``policies``, by the module ``critic``, whose batch holds
        their table."""
        if any(CRITIC_INDEX_COLUMN not in batch[policy] for policy in policies):
            raise ValueError("GroupAdvantageEstimation needs the columns of GroupCriticTable, run before it")
        critic_batch = batch[critic]
        layout = table_layout(critic_batch)
        table = {Columns.OBS: critic_batch[CRITIC_TABLE_COLUMN]}
        for column in TABLE_COLUMNS:
            del critic_batch[column]

        # The rows of the policies, one policy after the other.
        rewards = torch.cat([torch.as_tensor(batch[policy][Columns.REWARDS]) for policy in policies])
        critic_index = torch.cat(
            [torch.as_tensor(batch[policy][CRITIC_INDEX_COLUMN], device=rewards.device).long() for policy in policies]
        )
        with torch.no_grad():
            values = rl_module[critic].compute_values(table).reshape(-1).to(torch.float32)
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
        entry_targets = entry_advantages + values
        row_advantages = per_row(entry_advantages, critic_index)
        if self.standardize_advantages:
            row_advantages = standardized(row_advantages, critic_index >= 0)
        lengths = [len(batch[policy][Columns.REWARDS]) for policy in policies]
        for policy, advantages_of_policy, targets_of_policy in zip(
            policies, row_advantages.split(lengths), per_row(entry_targets, critic_index).split(lengths)
        ):
            batch[policy][Postprocessing.ADVANTAGES] = advantages_of_policy
            batch[policy][Postprocessing.VALUE_TARGETS] = targets_of_policy
        if critic not in policies:
            acting = layout.is_step.nonzero().reshape(-1)
            critic_batch[CRITIC_INDEX_COLUMN] = acting
            critic_batch[Postprocessing.VALUE_TARGETS] = entry_targets[acting]
        self.critic_tables[critic] = table
