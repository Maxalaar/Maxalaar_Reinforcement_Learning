"""PPO and APPO with a critic per group of agents: RLlib's algorithms, with GroupCriticTable in their learner pipeline.

The same place for both: after RLlib's BatchIndividualItems (the batch per module, numpy), before NumpyToTensor. For
APPO, the pipeline also runs in the aggregator actors, which build it from the configuration: hence a configuration
class, and an algorithm class whose default configuration it is (Tune rebuilds the configuration from a dictionary
with the algorithm's get_default_config, losing a configuration class given alone).

Then PPO estimates the advantages on the learner (GroupCriticLearner: GroupAdvantageEstimation, GAE) and APPO in its
loss (GroupCriticAPPOLearner: V-trace).
"""

from ray.rllib.algorithms.appo import APPO, APPOConfig
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.connectors.common import BatchIndividualItems

from maxalaar_reinforcement_learning.group_critic.group_critic_table import GroupCriticTable

# learner_config_dict entry: the module of the one critic of every policy (critic_module.py), absent or None without.
SHARED_CRITIC_KEY = "group_critic_shared_critic"


class _GroupCriticConfiguration:
    def build_learner_connector(self, input_observation_space, input_action_space, device=None):
        pipeline = super().build_learner_connector(input_observation_space, input_action_space, device)
        if not any(isinstance(connector, BatchIndividualItems) for connector in pipeline.connectors):
            raise ValueError("a critic per group needs RLlib's default learner connectors (BatchIndividualItems)")
        pipeline.insert_after(
            BatchIndividualItems, GroupCriticTable(shared_critic=self.learner_config_dict.get(SHARED_CRITIC_KEY))
        )
        return pipeline


class GroupCriticPPOConfig(_GroupCriticConfiguration, PPOConfig):
    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or GroupCriticPPO)

    def get_default_learner_class(self):
        from maxalaar_reinforcement_learning.group_critic.group_critic_learner import GroupCriticLearner

        return GroupCriticLearner


class GroupCriticAPPOConfig(_GroupCriticConfiguration, APPOConfig):
    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or GroupCriticAPPO)

    def get_default_learner_class(self):
        from maxalaar_reinforcement_learning.group_critic.group_critic_appo_learner import GroupCriticAPPOLearner

        return GroupCriticAPPOLearner


class GroupCriticPPO(PPO):
    @classmethod
    def get_default_config(cls) -> GroupCriticPPOConfig:
        return GroupCriticPPOConfig()


class GroupCriticAPPO(APPO):
    @classmethod
    def get_default_config(cls) -> GroupCriticAPPOConfig:
        return GroupCriticAPPOConfig()
