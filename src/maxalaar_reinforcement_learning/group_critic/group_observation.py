"""Observation keys shared by a group, stored once per group and time step instead of in every member's observation.

With a critic per group whose input comes from the infos (group_critic_table.py,
CRITIC_OBSERVATION_INFORMATION_KEY), the environment can also leave out of its agents' observations the keys every
member of a group sees alike (a map of what the group sees, say), since the critic's input of the group holds them.
RLlib then stores them once per group and time step, not once per agent. The policy still reads them:

    - when it acts (env runners): AddGroupObservationKeys, first in the env-to-module pipeline, puts back in the
      observation of each agent about to act the keys of its group's latest critic input;
    - when it learns: the learners, PPO's and APPO's alike, fill the keys the module expects and the batch lacks from
      the critic table of the batch (completed_observation; CRITIC_INDEX_COLUMN gives each row its group and time
      step).

The module's observation space has the keys (this connector's output space): it is built, and exported, as if the
environment had given them.
"""

from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.typing import EpisodeType

from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_OBSERVATION_INFORMATION_KEY,
    GROUP_INFORMATION_KEY,
    TIME_INFORMATION_KEY,
)


class AddGroupObservationKeys(ConnectorV2):
    """Env-to-module: each acting agent's observation with the ``key_spaces`` keys of its group's latest critic input.

    It adds the observations to the batch itself (RLlib's AddObservationsFromEpisodesToBatch, after it, then leaves
    them), so the episodes keep the observations without the keys. Multi-agent, Dict observations only.
    """

    def __init__(
        self,
        input_observation_space: Optional[gym.Space] = None,
        input_action_space: Optional[gym.Space] = None,
        *,
        key_spaces: Dict[str, gym.Space],
        **kwargs,
    ):
        self.key_spaces = dict(key_spaces)
        super().__init__(input_observation_space, input_action_space, **kwargs)

    def recompute_output_observation_space(self, input_observation_space, input_action_space):
        if input_observation_space is None:
            return None
        return gym.spaces.Dict(
            {
                agent: gym.spaces.Dict({**space.spaces, **self.key_spaces})
                for agent, space in input_observation_space.spaces.items()
            }
        )

    def __call__(
        self,
        *,
        rl_module: RLModule,
        batch: Dict[str, Any],
        episodes: List[EpisodeType],
        explore: Optional[bool] = None,
        shared_data: Optional[dict] = None,
        **kwargs,
    ) -> Any:
        if Columns.OBS in batch:
            return batch
        for episode in episodes:
            if not isinstance(episode, MultiAgentEpisode):
                raise TypeError('AddGroupObservationKeys: multi-agent episodes only')
            shared = self._group_keys(episode)
            for agent_episode in self.single_agent_episode_iterator([episode], agents_that_stepped_only=True):
                group = agent_episode.get_infos(-1)[GROUP_INFORMATION_KEY]
                # No member giving it: a group whose last members just ended, whose actions RLlib discards.
                keys = shared.get(group) or self._zeros()
                self.add_batch_item(
                    batch,
                    Columns.OBS,
                    item_to_add={**agent_episode.get_observations(-1), **keys},
                    single_agent_episode=agent_episode,
                )
        return batch

    def _zeros(self) -> dict:
        return {key: np.zeros(space.shape, space.dtype) for key, space in self.key_spaces.items()}

    def _group_keys(self, episode: MultiAgentEpisode) -> Dict[Any, dict]:
        """Group -> the keys of its latest critic input among the members' latest infos."""
        latest = {}
        for agent_episode in episode.agent_episodes.values():
            information = agent_episode.get_infos(-1)
            if CRITIC_OBSERVATION_INFORMATION_KEY not in information:
                continue
            group, time = information[GROUP_INFORMATION_KEY], int(information[TIME_INFORMATION_KEY])
            if group not in latest or time > latest[group][0]:
                latest[group] = (time, information[CRITIC_OBSERVATION_INFORMATION_KEY])
        return {group: {key: critic_input[key] for key in self.key_spaces} for group, (_, critic_input) in latest.items()}
