"""APPO with a critic per group of agents (group_critic_table.py, group_estimators.py).

RLlib's APPOTorchLearner (RLlib 2.54), with V-trace run once per group instead of once per agent, on the critic table
GroupCriticTable writes into the batch (in the aggregator actors; APPO neither cuts nor shuffles its batches):
    - the critic runs once per entry of the table: each group and time step, and the bootstrap of each trajectory;
    - a group's reward at a time step is the mean of its acting members' rewards (the same with a shared reward);
    - a group's importance ratio at a time step (the target network's policy over the behaviour policy, as RLlib's
      APPO) is the ratio of its joint action: the product of its acting members' ratios (group_importance_ratio
      "product"), or their geometric mean ("geometric_mean", a choice of ours with no theory behind it: a joint ratio
      of many members strays far from 1, and V-trace truncates it);
    - each member's policy gradient takes its group's advantage, standardized over the rows of action as PPO's
      (standardize_advantages), weighted by its own truncated ratio, then RLlib's clipped surrogate with its own ratio:
      a member that dies (terminated) gets its group's advantage, which holds what follows its death;
    - the value loss counts each time step of a group once;
    - the observation keys the module expects and the agents' rows lack (left out by the environment, once per group
      in the critic's input: group_observation.py) are taken from the table before the forward pass, as PPO's.
The entropy and the KL are RLlib's, over the members' actions.
"""

import math
from typing import Any, Dict

from ray.rllib.algorithms.appo.appo import (
    LEARNER_RESULTS_CURR_KL_COEFF_KEY,
    LEARNER_RESULTS_KL_KEY,
    APPOConfig,
)
from ray.rllib.algorithms.appo.torch.appo_torch_learner import APPOTorchLearner
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner import ENTROPY_KEY, POLICY_LOSS_KEY, VF_LOSS_KEY
from ray.rllib.core.rl_module.apis import TARGET_NETWORK_ACTION_DIST_INPUTS
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.torch_utils import explained_variance
from ray.rllib.utils.typing import ModuleID, TensorType

from maxalaar_reinforcement_learning.group_critic.group_critic_learner import STANDARDIZE_ADVANTAGES_KEY
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_INDEX_COLUMN,
    CRITIC_TABLE_COLUMN,
    completed_observation,
    entry_mean,
    entry_sum,
    per_row,
    standardized,
    table_layout,
)
from maxalaar_reinforcement_learning.group_critic.group_estimators import group_vtrace
from maxalaar_reinforcement_learning.training.invalid_gradients import InvalidGradientsReported

torch, _ = try_import_torch()

GROUP_IMPORTANCE_RATIOS = ("product", "geometric_mean")
GROUP_IMPORTANCE_RATIO_KEY = "group_importance_ratio"
# Learner results.
GROUP_LOG_RHO_MEAN_KEY = "group_log_rho_mean"
# How far the groups' ratios stray from 1: the mean |log rho|, and the share below 0.5, whose traces V-trace cuts. The
# share truncated (above rho bar) says little: with a policy that barely moves, about half the ratios are above 1.
GROUP_ABSOLUTE_LOG_RHO_MEAN_KEY = "group_absolute_log_rho_mean"
GROUP_RHO_BELOW_HALF_FRACTION_KEY = "group_rho_below_half_fraction"
GROUP_RHO_TRUNCATED_FRACTION_KEY = "group_rho_truncated_fraction"
VALUE_FUNCTION_EXPLAINED_VARIANCE_KEY = "vf_explained_var"
NUMBER_OF_TRAJECTORIES_KEY = "number_of_group_trajectories"


class GroupCriticAPPOLearner(InvalidGradientsReported, APPOTorchLearner):
    @property
    def group_importance_ratio(self) -> str:
        """From the learner_config_dict (build_algorithm_configuration: ReinforcementLearningConfiguration's)."""
        return self.config.learner_config_dict.get(GROUP_IMPORTANCE_RATIO_KEY, "product")

    @property
    def standardize_advantages(self) -> bool:
        return self.config.learner_config_dict.get(STANDARDIZE_ADVANTAGES_KEY, True)

    def _uncompiled_update(self, batch: Dict, **kwargs):
        # A copy of each module's batch with its observations completed: the batch itself stays in APPO's circular
        # buffer, to be learned from again.
        completed = {}
        for module_id, module_batch in batch.items():
            if CRITIC_TABLE_COLUMN in module_batch:
                module_batch = {
                    **module_batch,
                    Columns.OBS: completed_observation(
                        module_batch[Columns.OBS],
                        module_batch[CRITIC_TABLE_COLUMN],
                        module_batch[CRITIC_INDEX_COLUMN],
                        self.module[module_id].unwrapped().observation_space,
                    ),
                }
            completed[module_id] = module_batch
        return super()._uncompiled_update(completed, **kwargs)

    def compute_loss_for_module(
        self,
        *,
        module_id: ModuleID,
        config: APPOConfig,
        batch: Dict[str, Any],
        fwd_out: Dict[str, TensorType],
    ) -> TensorType:
        module = self.module[module_id].unwrapped()
        if self.group_importance_ratio not in GROUP_IMPORTANCE_RATIOS:
            raise ValueError(f"group_importance_ratio: one of {GROUP_IMPORTANCE_RATIOS}, not {self.group_importance_ratio!r}")

        critic_index = batch[CRITIC_INDEX_COLUMN].long()
        acting = critic_index >= 0
        number_acting = torch.clamp(acting.sum(), min=1)
        layout = table_layout(batch)

        # The members' log-probabilities: the current policy, the target network's (RLlib's APPO: the policy of
        # V-trace), the behaviour policy's (the env runners').
        distribution_class = module.get_train_action_dist_cls()
        current_distribution = distribution_class.from_logits(fwd_out[Columns.ACTION_DIST_INPUTS])
        old_distribution = distribution_class.from_logits(
            module.forward_target(batch)[TARGET_NETWORK_ACTION_DIST_INPUTS]
        )
        actions = batch[Columns.ACTIONS]
        current_logp = current_distribution.logp(actions)
        old_logp = old_distribution.logp(actions)
        behaviour_logp = batch[Columns.ACTION_LOGP]
        member_log_rho = (old_logp - behaviour_logp).detach()

        # The critic, once per entry of the table (the bootstrap entries' values enter V-trace without gradient).
        values = module.compute_values({Columns.OBS: batch[CRITIC_TABLE_COLUMN]}).reshape(-1)
        number_of_entries = layout.number_of_entries
        rewards = entry_mean(batch[Columns.REWARDS], critic_index, number_of_entries).to(values.dtype)
        if self.group_importance_ratio == "geometric_mean":
            log_rhos = entry_mean(member_log_rho, critic_index, number_of_entries)
        else:
            log_rhos = entry_sum(member_log_rho, critic_index, number_of_entries)
        log_rhos = log_rhos.to(values.dtype)

        vs, pg_advantages = group_vtrace(
            log_rhos=layout.time_major(log_rhos),
            rewards=layout.time_major(rewards),
            values=layout.time_major(values),
            bootstrap_values=layout.bootstrap_values(values),
            lengths=layout.lengths,
            gamma=config.gamma,
            clip_rho_threshold=config.vtrace_clip_rho_threshold,
            clip_pg_rho_threshold=None,
        )
        entry_vs = layout.per_entry(vs)
        advantages = per_row(layout.per_entry(pg_advantages), critic_index)
        if self.standardize_advantages:
            advantages = standardized(advantages, acting)

        # The policy loss: each member, its group's advantage weighted by its own truncated ratio, RLlib's surrogate.
        member_advantages = (
            advantages * torch.clamp(torch.exp(member_log_rho), max=config.vtrace_clip_pg_rho_threshold)
        )[acting]
        is_ratio = torch.clip(torch.exp(behaviour_logp - old_logp), 0.0, 2.0)
        logp_ratio = (is_ratio * torch.exp(current_logp - behaviour_logp))[acting]
        surrogate_loss = torch.minimum(
            member_advantages * logp_ratio,
            member_advantages * torch.clip(logp_ratio, 1 - config.clip_param, 1 + config.clip_param),
        )
        mean_policy_loss = -torch.sum(surrogate_loss) / number_acting

        # The value loss: each time step of a group once (the entries that are not bootstraps).
        steps = layout.is_step
        number_of_steps = torch.clamp(steps.sum(), min=1)
        mean_value_loss = 0.5 * torch.sum(torch.pow(values - entry_vs, 2.0)[steps]) / number_of_steps

        mean_entropy = torch.sum(current_distribution.entropy()[acting]) / number_acting
        if config.use_kl_loss:
            mean_kl_loss = torch.sum(old_distribution.kl(current_distribution)[acting]) / number_acting
        else:
            mean_kl_loss = torch.tensor(0.0, device=values.device)

        total_loss = (
            mean_policy_loss
            + config.vf_loss_coeff * mean_value_loss
            - self.entropy_coeff_schedulers_per_module[module_id].get_current_value() * mean_entropy
            + self.curr_kl_coeffs_per_module[module_id] * mean_kl_loss
        )

        step_log_rhos = log_rhos[steps]
        has_steps = len(step_log_rhos) > 0
        self.metrics.log_dict(
            {
                POLICY_LOSS_KEY: mean_policy_loss,
                VF_LOSS_KEY: mean_value_loss,
                ENTROPY_KEY: mean_entropy,
                LEARNER_RESULTS_KL_KEY: mean_kl_loss,
                LEARNER_RESULTS_CURR_KL_COEFF_KEY: self.curr_kl_coeffs_per_module[module_id],
                VALUE_FUNCTION_EXPLAINED_VARIANCE_KEY: explained_variance(entry_vs[steps], values[steps].detach()),
                GROUP_LOG_RHO_MEAN_KEY: step_log_rhos.mean() if has_steps else torch.tensor(0.0),
                GROUP_ABSOLUTE_LOG_RHO_MEAN_KEY: step_log_rhos.abs().mean() if has_steps else torch.tensor(0.0),
                GROUP_RHO_BELOW_HALF_FRACTION_KEY: (
                    (step_log_rhos < math.log(0.5)).float().mean() if has_steps else torch.tensor(0.0)
                ),
                GROUP_RHO_TRUNCATED_FRACTION_KEY: (
                    (step_log_rhos > math.log(config.vtrace_clip_rho_threshold)).float().mean()
                    if has_steps
                    else torch.tensor(0.0)
                ),
                NUMBER_OF_TRAJECTORIES_KEY: float(layout.number_of_trajectories),
            },
            key=module_id,
            window=1,
        )
        return total_loss
