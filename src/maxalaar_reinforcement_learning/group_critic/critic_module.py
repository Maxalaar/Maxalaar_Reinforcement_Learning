"""One critic for several policies: a network of its own, beside the policies' (configuration.group_critic_architecture).

With a critic per group (group_critic_table.py) and several policies in a group (a policy per role), the value stays the
group's: one critic, whatever the policy of each member. It is then an RLModule of its own, SHARED_CRITIC_MODULE:

    - built by the learner only (learner_only): the environment runners, the league's opponents and the exported
      policies have none;
    - in the algorithm's state and checkpoints beside the policies, with its own optimizer: everything is saved, and
      restored, together;
    - given the critic table of every policy's rows (one entry per group and time step), so that all the members acting
      at a time step get the same advantage and the time step counts once in the value loss.

The policies' modules then learn from their policy loss only: their own compute_values is never called.
"""

from typing import Any, Dict

from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule

# The critic's name among the modules of the algorithm: no policy can have it.
SHARED_CRITIC_MODULE = "critic"


class GroupCriticModule(TorchRLModule, ValueFunctionAPI):
    """The base class of a critic for several policies: a subclass builds its network in setup() (observation_space: the
    critic's input, configuration.group_critic_observation_space; no action space) and gives compute_values()."""

    def _forward(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return {Columns.VF_PREDS: self.compute_values(batch)}
