"""Learn from a share of the agents only (configuration.learning_agent_share), so that a batch holds more episodes.

The agents of a team live the same moments and get the same advantage: their steps repeat much of the same information,
and with many agents a batch of agent steps holds few different moments and very few ends of episodes. Every agent
still acts, with the same policy; each one is drawn once for its whole episode, whatever it is, and the env runners send
to the learner the steps of the drawn ones only. train_batch_size (in agent steps) counts these only: the
env runners play about 1 / share times longer for a batch.

With group_critic, the agents carrying their group's critic input in a chunk
(group_critic_table.CRITIC_OBSERVATION_INFORMATION_KEY) learn too: every time step of every group keeps its critic input
and a member acting then, so the group's trajectory has no hole and its value is bootstrapped where the chunk ends. An
environment that gives it to the same agent as long as that agent lives makes that one always learn.
"""

import copy
import random

from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.metrics import NUM_AGENT_STEPS_SAMPLED, NUM_MODULE_STEPS_SAMPLED

from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    CRITIC_OBSERVATION_INFORMATION_KEY,
    GROUP_INFORMATION_KEY,
)

# The attributes of a MultiAgentEpisode with one entry per agent.
_AGENT_ATTRIBUTES = (
    'agent_episodes',
    '_agent_to_module_mapping',
    'agent_t_started',
    'env_t_to_agent_t',
    '_hanging_actions_end',
    '_hanging_extra_model_outputs_end',
    '_hanging_rewards_end',
    '_hanging_rewards_begin',
)


def is_drawn(episode_id: str, agent, share: float) -> bool:
    """Whether the agent learns: the same answer in every chunk of its episode, without anything to remember."""
    return random.Random(f'{episode_id}/{agent}').random() < share


def learning_agents(episode: MultiAgentEpisode, share: float) -> set:
    """The agents of this chunk whose steps go to the learner."""
    drawn, carriers, has_groups = set(), set(), False
    for agent, agent_episode in episode.agent_episodes.items():
        if is_drawn(episode.id_, agent, share):
            drawn.add(agent)
        for information in agent_episode.get_infos():
            has_groups = has_groups or GROUP_INFORMATION_KEY in information
            if CRITIC_OBSERVATION_INFORMATION_KEY in information:
                carriers.add(agent)
                break
    if has_groups and not carriers:
        raise ValueError(
            f'learning_agent_share: with a critic per group, its input must be in the infos '
            f'({CRITIC_OBSERVATION_INFORMATION_KEY!r}), so that no time step is left without it'
        )
    return drawn | carriers


def with_agents(episode: MultiAgentEpisode, agents: set) -> MultiAgentEpisode:
    """The chunk with these agents only. A copy (its data shared): the env runner's metrics read the whole one."""
    reduced = copy.copy(episode)
    for attribute in _AGENT_ATTRIBUTES:
        entries = copy.copy(getattr(episode, attribute))
        for agent in [agent for agent in entries if agent not in agents]:
            del entries[agent]
        setattr(reduced, attribute, entries)
    return reduced


def keep_learning_agents(*, samples: list, metrics_logger, share: float, **kwargs) -> None:
    """RLlib's on_sample_end: the samples about to go to the learner, reduced in place to the agents that learn."""
    for index, episode in enumerate(samples):
        kept = learning_agents(episode, share)
        for agent, agent_episode in episode.agent_episodes.items():
            if agent in kept:
                continue
            # RLlib fills a batch until these counts reach train_batch_size: without the steps left out.
            steps = -len(agent_episode)
            metrics_logger.log_value((NUM_AGENT_STEPS_SAMPLED, str(agent)), steps, reduce='sum')
            metrics_logger.log_value((NUM_MODULE_STEPS_SAMPLED, agent_episode.module_id), steps, reduce='sum')
        samples[index] = with_agents(episode, kept)
