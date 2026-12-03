"""APPO with a critic per group of agents (group_trajectory_columns.py, group_vtrace.py).

RLlib's APPOTorchLearner (RLlib 2.54), with V-trace run once per group instead of once per agent:
    - the critic runs once per group and time step (ENTRY_COLUMN), and on the artificial row that bootstraps each
      trajectory (BOOTSTRAP_COLUMN);
    - a group's reward at a time step is the mean of its acting members' rewards (the same with a shared reward);
    - a group's importance ratio at a time step (the target network's policy over the behaviour policy, as RLlib's
      APPO) is the ratio of its joint action: the product of its acting members' ratios (group_importance_ratio
      "product"), or their geometric mean ("geometric_mean", a choice of ours with no theory behind it: a joint ratio
      of many members strays far from 1, and V-trace truncates it);
    - each member's policy gradient takes its group's advantage, weighted by its own truncated ratio, then RLlib's
      clipped surrogate with its own ratio: a member that dies (terminated) gets its group's advantage, which holds
      what follows its death;
    - the value loss counts each time step of a group once.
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

from maxalaar_reinforcement_learning.group_critic.group_trajectory_columns import (
    BOOTSTRAP_COLUMN,
    ENTRY_COLUMN,
    STEP_COLUMN,
    TRAJECTORY_COLUMN,
)
from maxalaar_reinforcement_learning.group_critic.group_vtrace import group_vtrace

torch, _ = try_import_torch()

GROUP_IMPORTANCE_RATIOS = ("product", "geometric_mean")
# Learner results.
GROUP_LOG_RHO_MEAN_KEY = "group_log_rho_mean"
# How far the groups' ratios stray from 1: the mean |log rho|, and the share below 0.5, whose traces V-trace cuts. The
# share truncated (above rho bar) says little: with a policy that barely moves, about half the ratios are above 1.
GROUP_ABSOLUTE_LOG_RHO_MEAN_KEY = "group_absolute_log_rho_mean"
GROUP_RHO_BELOW_HALF_FRACTION_KEY = "group_rho_below_half_fraction"
GROUP_RHO_TRUNCATED_FRACTION_KEY = "group_rho_truncated_fraction"
VALUE_FUNCTION_EXPLAINED_VARIANCE_KEY = "vf_explained_var"
NUMBER_OF_TRAJECTORIES_KEY = "number_of_group_trajectories"


def _select(value, indices):
    """Rows ``indices`` of a (nested) batch column."""
    if isinstance(value, dict):
        return {key: _select(leaf, indices) for key, leaf in value.items()}
    return value[indices]


class GroupCriticAPPOLearner(APPOTorchLearner):
    @property
    def group_importance_ratio(self) -> str:
        """From the learner_config_dict (build_algorithm_configuration: ReinforcementLearningConfiguration's)."""
        return self.config.learner_config_dict.get("group_importance_ratio", "product")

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

        trajectory = batch[TRAJECTORY_COLUMN].long()
        step = batch[STEP_COLUMN].long()
        acting = trajectory >= 0
        number_acting = torch.clamp(acting.sum(), min=1)
        number_of_trajectories = int(trajectory.max().item()) + 1 if bool(acting.any()) else 0
        number_of_steps = int(step[acting].max().item()) + 1 if bool(acting.any()) else 0
        device = trajectory.device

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

        # Cells: (trajectory, step), flat index trajectory * T + step.
        number_of_cells = number_of_trajectories * number_of_steps
        cell = torch.where(acting, trajectory * number_of_steps + step, torch.zeros_like(trajectory))
        acting_cells = cell[acting]

        # The critic, once per cell (with gradient) and once per bootstrapped trajectory (without).
        entries = torch.nonzero(batch[ENTRY_COLUMN] > 0, as_tuple=True)[0]
        bootstraps = torch.nonzero(batch[BOOTSTRAP_COLUMN] >= 0, as_tuple=True)[0]
        observations = batch[Columns.OBS]
        entry_values = module.compute_values({Columns.OBS: _select(observations, entries)}).reshape(-1)
        values = torch.zeros(number_of_cells, device=device, dtype=entry_values.dtype).index_copy(
            0, cell[entries], entry_values
        )
        bootstrap_values = torch.zeros(number_of_trajectories, device=device, dtype=entry_values.dtype)
        if len(bootstraps) > 0:
            with torch.no_grad():
                bootstrap_values = bootstrap_values.index_copy(
                    0,
                    batch[BOOTSTRAP_COLUMN][bootstraps].long(),
                    module.compute_values({Columns.OBS: _select(observations, bootstraps)}).reshape(-1),
                )

        # Per cell: the members acting, their mean reward, the group's log ratio.
        ones = torch.ones_like(acting_cells, dtype=entry_values.dtype)
        members = torch.zeros(number_of_cells, device=device, dtype=entry_values.dtype).index_add(0, acting_cells, ones)
        safe_members = torch.clamp(members, min=1.0)
        rewards = torch.zeros_like(members).index_add(0, acting_cells, batch[Columns.REWARDS][acting].to(members.dtype))
        rewards = rewards / safe_members
        log_rhos = torch.zeros_like(members).index_add(0, acting_cells, member_log_rho[acting].to(members.dtype))
        if self.group_importance_ratio == "geometric_mean":
            log_rhos = log_rhos / safe_members
        lengths = torch.zeros(number_of_trajectories, device=device, dtype=torch.long).scatter_reduce(
            0, trajectory[acting], step[acting] + 1, reduce="amax", include_self=True
        )

        def time_major(flat: TensorType) -> TensorType:
            return flat.reshape(number_of_trajectories, number_of_steps).transpose(0, 1)

        vs, pg_advantages = group_vtrace(
            log_rhos=time_major(log_rhos),
            rewards=time_major(rewards),
            values=time_major(values),
            bootstrap_values=bootstrap_values,
            lengths=lengths,
            gamma=config.gamma,
            clip_rho_threshold=config.vtrace_clip_rho_threshold,
            clip_pg_rho_threshold=None,
        )
        vs = vs.transpose(0, 1).reshape(-1)
        pg_advantages = pg_advantages.transpose(0, 1).reshape(-1)

        # The policy loss: each member, its group's advantage weighted by its own truncated ratio, RLlib's surrogate.
        member_advantages = (
            pg_advantages[cell] * torch.clamp(torch.exp(member_log_rho), max=config.vtrace_clip_pg_rho_threshold)
        )[acting]
        is_ratio = torch.clip(torch.exp(behaviour_logp - old_logp), 0.0, 2.0)
        logp_ratio = (is_ratio * torch.exp(current_logp - behaviour_logp))[acting]
        surrogate_loss = torch.minimum(
            member_advantages * logp_ratio,
            member_advantages * torch.clip(logp_ratio, 1 - config.clip_param, 1 + config.clip_param),
        )
        mean_policy_loss = -torch.sum(surrogate_loss) / number_acting

        # The value loss: each time step of a group once.
        valid_cells = members > 0
        number_of_valid_cells = torch.clamp(valid_cells.sum(), min=1)
        mean_value_loss = 0.5 * torch.sum(torch.pow(values - vs, 2.0)[valid_cells]) / number_of_valid_cells

        mean_entropy = torch.sum(current_distribution.entropy()[acting]) / number_acting
        if config.use_kl_loss:
            mean_kl_loss = torch.sum(old_distribution.kl(current_distribution)[acting]) / number_acting
        else:
            mean_kl_loss = torch.tensor(0.0, device=device)

        total_loss = (
            mean_policy_loss
            + config.vf_loss_coeff * mean_value_loss
            - self.entropy_coeff_schedulers_per_module[module_id].get_current_value() * mean_entropy
            + self.curr_kl_coeffs_per_module[module_id] * mean_kl_loss
        )

        cell_log_rhos = log_rhos[valid_cells]
        self.metrics.log_dict(
            {
                POLICY_LOSS_KEY: mean_policy_loss,
                VF_LOSS_KEY: mean_value_loss,
                ENTROPY_KEY: mean_entropy,
                LEARNER_RESULTS_KL_KEY: mean_kl_loss,
                LEARNER_RESULTS_CURR_KL_COEFF_KEY: self.curr_kl_coeffs_per_module[module_id],
                VALUE_FUNCTION_EXPLAINED_VARIANCE_KEY: explained_variance(vs[valid_cells], values[valid_cells].detach()),
                GROUP_LOG_RHO_MEAN_KEY: cell_log_rhos.mean() if len(cell_log_rhos) else torch.tensor(0.0),
                GROUP_ABSOLUTE_LOG_RHO_MEAN_KEY: cell_log_rhos.abs().mean() if len(cell_log_rhos) else torch.tensor(0.0),
                GROUP_RHO_BELOW_HALF_FRACTION_KEY: (
                    (cell_log_rhos < math.log(0.5)).float().mean() if len(cell_log_rhos) else torch.tensor(0.0)
                ),
                GROUP_RHO_TRUNCATED_FRACTION_KEY: (
                    (cell_log_rhos > math.log(config.vtrace_clip_rho_threshold)).float().mean()
                    if len(cell_log_rhos)
                    else torch.tensor(0.0)
                ),
                NUMBER_OF_TRAJECTORIES_KEY: float(number_of_trajectories),
            },
            key=module_id,
            window=1,
        )
        return total_loss
