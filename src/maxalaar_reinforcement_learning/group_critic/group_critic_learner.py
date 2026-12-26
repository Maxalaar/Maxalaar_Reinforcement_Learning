"""PPO with a critic per group of agents (group_critic_table.py, group_advantage_estimation.py).

RLlib's PPOTorchLearner, with these changes:
    - its learner pipeline computes the advantages with GroupAdvantageEstimation in place of GeneralAdvantageEstimation
      (GroupCriticTable runs before, put there by group_critic_algorithms.py);
    - the critic runs on the entries of the critic table the minibatch refers to (CRITIC_INDEX_COLUMN), once per group
      and time step, not on the agents' rows;
    - the value loss is a mean weighted by WEIGHT_COLUMN, 1 / (members acting at that time step): a time step of a group
      counts once, however many of its agents act then (an unweighted mean would count it once per agent);
    - the observation keys the module expects and the agents' rows lack (left out by the environment, once per group
      in the critic's input: group_observation.py) are taken from that table before the forward pass.
The policy loss, the entropy and the KL are RLlib's.

The first iterations can train the critic only (number_critic_only_iterations): a policy that starts from a checkpoint,
in a game whose rewards or rules changed, would else learn from advantages its critic gets wrong.
"""

from typing import Any, Dict

from ray.rllib.algorithms.ppo.ppo import (
    LEARNER_RESULTS_KL_KEY,
    LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY,
    LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY,
    PPOConfig,
)
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.learner import GeneralAdvantageEstimation
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner import ENTROPY_KEY, POLICY_LOSS_KEY, VF_LOSS_KEY
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.torch_utils import explained_variance
from ray.rllib.utils.typing import ModuleID, TensorType

from maxalaar_reinforcement_learning.group_critic.group_advantage_estimation import GroupAdvantageEstimation
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_INDEX_COLUMN,
    WEIGHT_COLUMN,
    completed_observation,
    select_rows,
)
from maxalaar_reinforcement_learning.training.invalid_gradients import InvalidGradientsReported

torch, _ = try_import_torch()

# learner_config_dict entries (build_algorithm_configuration: ReinforcementLearningConfiguration's), PPO's and APPO's.
STANDARDIZE_ADVANTAGES_KEY = "group_critic_standardize_advantages"
# PPO's only.
NUMBER_CRITIC_ONLY_ITERATIONS_KEY = "number_critic_only_iterations"


class GroupCriticLearner(InvalidGradientsReported, PPOTorchLearner):
    def build(self) -> None:
        super().build()
        if self._learner_connector is not None and self.config.add_default_connectors_to_learner_pipeline:
            self._learner_connector.remove(GeneralAdvantageEstimation)
            self._group_advantage_estimation = GroupAdvantageEstimation(
                gamma=self.config.gamma,
                lambda_=self.config.lambda_,
                standardize_advantages=self.config.learner_config_dict.get(STANDARDIZE_ADVANTAGES_KEY, True),
            )
            self._learner_connector.append(self._group_advantage_estimation)

    @property
    def _critic_only(self) -> bool:
        """Whether this iteration trains the critic only. _weights_seq_no: the number of the update, from 1, one per
        iteration of PPO; RLlib keeps it in the checkpoints, so a resumed training does not start this again."""
        return self._weights_seq_no <= self.config.learner_config_dict.get(NUMBER_CRITIC_ONLY_ITERATIONS_KEY, 0)

    def _update_module_kl_coeff(self, *, module_id: ModuleID, config: PPOConfig, kl_loss: float) -> None:
        # The policy does not move: its KL of 0 would halve the coefficient at each iteration.
        if not self._critic_only:
            super()._update_module_kl_coeff(module_id=module_id, config=config, kl_loss=kl_loss)

    def _uncompiled_update(self, batch: Dict, **kwargs):
        self._add_group_observation_keys(batch)
        return super()._uncompiled_update(batch, **kwargs)

    def _add_group_observation_keys(self, batch: Dict) -> None:
        """Each row's observation completed with the keys the module expects and the row lacks, from the critic table."""
        for module_id, module_batch in batch.items():
            if CRITIC_INDEX_COLUMN not in module_batch or module_id not in self._group_advantage_estimation.critic_tables:
                continue
            module_batch[Columns.OBS] = completed_observation(
                module_batch[Columns.OBS],
                self._group_advantage_estimation.critic_tables[module_id][Columns.OBS],
                module_batch[CRITIC_INDEX_COLUMN],
                self.module[module_id].unwrapped().observation_space,
            )

    def _values(self, module_id: ModuleID, module, batch: Dict[str, Any]) -> TensorType:
        """The critic's value of each row, from the critic table: the critic runs once per entry of the minibatch."""
        table = self._group_advantage_estimation.critic_tables[module_id]
        indices = batch[CRITIC_INDEX_COLUMN].long()
        used, position = torch.unique(indices.clamp(min=0), return_inverse=True)
        # Artificial rows (-1) get the value of entry 0: their weight is 0.
        return module.compute_values(select_rows(table, used)).reshape(-1)[position]

    def compute_loss_for_module(
        self,
        *,
        module_id: ModuleID,
        config: PPOConfig,
        batch: Dict[str, Any],
        fwd_out: Dict[str, TensorType],
    ) -> TensorType:
        """PPOTorchLearner's loss (RLlib 2.54), the value loss weighted by WEIGHT_COLUMN."""
        module = self.module[module_id].unwrapped()
        mask = batch[Columns.LOSS_MASK] if Columns.LOSS_MASK in batch else None

        def masked_mean(data):
            return torch.mean(data) if mask is None else torch.sum(data[mask]) / torch.sum(mask)

        current_distribution = module.get_train_action_dist_cls().from_logits(fwd_out[Columns.ACTION_DIST_INPUTS])
        previous_distribution = module.get_exploration_action_dist_cls().from_logits(batch[Columns.ACTION_DIST_INPUTS])
        probability_ratio = torch.exp(
            current_distribution.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP]
        )
        if config.use_kl_loss:
            mean_kl_loss = masked_mean(previous_distribution.kl(current_distribution))
        else:
            mean_kl_loss = torch.tensor(0.0, device=probability_ratio.device)
        entropy = current_distribution.entropy()
        advantages = batch[Postprocessing.ADVANTAGES]
        surrogate_loss = torch.min(
            advantages * probability_ratio,
            advantages * torch.clamp(probability_ratio, 1 - config.clip_param, 1 + config.clip_param),
        )

        # The value loss, each time step of a group counted once.
        values = self._values(module_id, module, batch)
        value_loss = torch.pow(values - batch[Postprocessing.VALUE_TARGETS], 2.0)
        value_loss_clipped = torch.clamp(value_loss, 0, config.vf_clip_param)
        weights = batch[WEIGHT_COLUMN]
        total_weight = torch.clamp(torch.sum(weights), min=1e-8)
        mean_value_loss = torch.sum(weights * value_loss_clipped) / total_weight
        mean_value_unclipped_loss = torch.sum(weights * value_loss) / total_weight

        entropy_coefficient = self.entropy_coeff_schedulers_per_module[module_id].get_current_value()
        policy_loss = masked_mean(-surrogate_loss - entropy_coefficient * entropy)
        if config.use_kl_loss:
            policy_loss = policy_loss + self.curr_kl_coeffs_per_module[module_id] * mean_kl_loss
        if self._critic_only:
            # Gradients of 0, which leave Adam's moments and the policy's weights as they are.
            policy_loss = 0.0 * policy_loss
        total_loss = policy_loss + config.vf_loss_coeff * mean_value_loss

        acting = weights > 0
        self.metrics.log_dict(
            {
                POLICY_LOSS_KEY: -masked_mean(surrogate_loss),
                VF_LOSS_KEY: mean_value_loss,
                LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY: mean_value_unclipped_loss,
                LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY: explained_variance(
                    batch[Postprocessing.VALUE_TARGETS][acting], values[acting]
                ),
                ENTROPY_KEY: masked_mean(entropy),
                LEARNER_RESULTS_KL_KEY: mean_kl_loss,
            },
            key=module_id,
            window=1,
        )
        return total_loss
