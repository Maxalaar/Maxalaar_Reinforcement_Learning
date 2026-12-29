"""The training's environment, some of its games against a checkpoint of the league.

The checkpoint plays inside the environment: the agents of the other groups are never shown to RLlib, which neither
samples, counts nor trains on them, as if they were part of the game. Their actions go through RLlib's own connectors
and the policy's module, built from the algorithm's configuration, so they play as the policy did when it was saved
(its exploration included). With several policies, a checkpoint holds them all, at the same iteration, and each of its
agents plays with the one the training's policy_mapping_function gives it.
"""

import copy
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.env import INPUT_ENV_SINGLE_SPACES
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

from maxalaar_reinforcement_learning.group_critic.group_critic_table import GROUP_INFORMATION_KEY
from maxalaar_reinforcement_learning.league.league import League

# In the algorithm configuration's learner_config_dict (the one dictionary of it left to the user's options).
LEAGUE_OPTIONS_KEY = 'league'
# In env_config: False for the evaluation, whose games are without the league. Never given to the environment.
USE_LEAGUE_KEY = 'use_league'
# Between the policy and its parameter in a checkpoint's weights (no parameter has it in its name).
POLICY_SEPARATOR = '/'


def checkpoint_weights(states: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The weights of every policy in one dictionary, as a checkpoint of the league keeps them."""
    return {f'{policy}{POLICY_SEPARATOR}{name}': value for policy, state in states.items() for name, value in state.items()}


def policy_weights(weights: dict[str, np.ndarray], policy: str) -> dict[str, np.ndarray]:
    """One policy's, from a checkpoint's weights; those of a checkpoint made before the leagues of several policies
    (2026-12-27: without the policy's name) are its only policy's, which played every agent."""
    if not any(POLICY_SEPARATOR in name for name in weights):
        return weights
    prefix = policy + POLICY_SEPARATOR
    chosen = {name.removeprefix(prefix): value for name, value in weights.items() if name.startswith(prefix)}
    if not chosen:
        raise ValueError(f'league: the checkpoint has no policy {policy!r}')
    return chosen


class CheckpointOpponent:
    """Plays agents with the weights of a league's checkpoint."""

    def __init__(self, algorithm_configuration, policies: list[str], environment: MultiAgentEnv, explore: Optional[bool] = None):
        """``explore``: None, as the training."""
        self._policies = policies
        self._policy_mapping = algorithm_configuration.policy_mapping_fn
        self._explore = algorithm_configuration.explore if explore is None else explore
        single_spaces = (
            gym.spaces.Dict(environment.observation_spaces),
            gym.spaces.Dict(environment.action_spaces),
        )
        spaces = {INPUT_ENV_SINGLE_SPACES: single_spaces}
        self._env_to_module = algorithm_configuration.build_env_to_module_connector(spaces=spaces)
        self._module_to_env = algorithm_configuration.build_module_to_env_connector(spaces=spaces)
        module_spaces = {
            name: (space, self._env_to_module.action_space[name])
            for name, space in self._env_to_module.observation_space.spaces.items()
        }
        self._module = algorithm_configuration.get_multi_rl_module_spec(
            spaces={**spaces, **module_spaces}, inference_only=True
        ).build()
        if any(self._module[policy].is_stateful() for policy in policies):
            raise NotImplementedError('league: a recurrent policy has a state from step to step, not kept here')

    def set_weights(self, weights: dict[str, np.ndarray]) -> None:
        """Every policy's, from the same checkpoint."""
        for policy in self._policies:
            self._module[policy].set_state(policy_weights(weights, policy))

    def actions(self, observations: dict, infos: dict) -> dict:
        if not observations:
            return {}
        # An episode of this step alone: what RLlib's connectors read.
        episode = MultiAgentEpisode(agent_to_module_mapping_fn=self._policy_mapping)
        episode.add_env_reset(observations=observations, infos=infos)
        common = {'episodes': [episode], 'explore': self._explore, 'rl_module': self._module, 'shared_data': {}}
        with torch.no_grad():
            batch = self._env_to_module(batch={}, **common)
            forward = self._module.forward_exploration if self._explore else self._module.forward_inference
            output = self._module_to_env(batch=forward(batch), **common)
        return output.get(Columns.ACTIONS_FOR_ENV, output[Columns.ACTIONS])[0]


class LeagueEnvironment(MultiAgentEnv):
    """``environment``, whose games are self-play (a share ``self_play_share`` of them, and all of them while the
    league is empty) or against a checkpoint of the league: the agents of one group, drawn, are then the only ones seen.
    """

    def __init__(
        self,
        environment: MultiAgentEnv,
        directory: Path,
        self_play_share: float,
        create_opponent: Callable[[MultiAgentEnv], CheckpointOpponent],
    ):
        self.environment = environment
        self.possible_agents = list(environment.possible_agents)
        self.agents = list(environment.agents)
        self.observation_spaces = {agent: environment.get_observation_space(agent) for agent in self.possible_agents}
        self.action_spaces = {agent: environment.get_action_space(agent) for agent in self.possible_agents}
        super().__init__()
        self.metadata = environment.metadata
        self.render_mode = environment.render_mode
        self._directory = Path(directory)
        self._self_play_share = self_play_share
        self._create_opponent = create_opponent
        self._opponent: Optional[CheckpointOpponent] = None  # made at the first game that needs it
        self._generator = np.random.default_rng()
        # Of the current game.
        self._checkpoint: Optional[str] = None  # the checkpoint played against; None in self-play
        self._groups: dict[Any, Any] = {}  # agent -> its group
        self._policy_group: Any = None
        self._opponent_agents: set = set()
        self._opponent_view: tuple[dict, dict] = ({}, {})  # observations and infos of its agents about to act
        self._returns: dict = defaultdict(float)
        # (checkpoint's name, outcome) once a game against a checkpoint is over, read by LeagueCallback.
        self.league_outcome: Optional[tuple[str, float]] = None

    def reset(self, *, seed=None, options=None):
        observations, infos = self.environment.reset(seed=seed, options=options)
        self._checkpoint, self._opponent_agents, self.league_outcome = None, set(), None
        self._returns = defaultdict(float)
        if self._generator.random() >= self._self_play_share:
            drawn = self._draw()
            if drawn is not None:
                self._play_against(*drawn, observations, infos)
        self._see(observations, infos, set())
        return self._shown(observations), self._shown(infos)

    def step(self, action_dict):
        if self._checkpoint is not None:
            action_dict = {**action_dict, **self._opponent.actions(*self._opponent_view)}
        observations, rewards, terminations, truncations, infos = self.environment.step(action_dict)
        if self._checkpoint is not None:
            self._place_new_agents(observations, infos)
        for agent, reward in rewards.items():
            self._returns[agent] += reward
        ended = {agent for ends in (terminations, truncations) for agent, end in ends.items() if end}
        self._see(observations, infos, ended)
        if '__all__' in ended and self._checkpoint is not None:
            self.league_outcome = (self._checkpoint, self._outcome())
        return tuple(map(self._shown, (observations, rewards, terminations, truncations, infos)))

    def render(self):
        return self.environment.render()

    def close(self):
        self.environment.close()

    def _place_new_agents(self, observations: dict, infos: dict) -> None:
        """The agents that appear during the game (a unit just built) play for the side of their group."""
        for agent in observations:
            if agent not in self._groups:
                self._groups[agent] = infos.get(agent, {}).get(GROUP_INFORMATION_KEY, agent)
                if self._groups[agent] != self._policy_group:
                    self._opponent_agents.add(agent)

    def _play_against(self, name: str, weights: dict, observations: dict, infos: dict) -> None:
        self._groups = {agent: infos.get(agent, {}).get(GROUP_INFORMATION_KEY, agent) for agent in observations}
        groups = list(dict.fromkeys(self._groups.values()))
        if len(groups) < 2:
            raise ValueError(f'the league needs two groups of agents at least, the environment has {groups}')
        if self._opponent is None:
            self._opponent = self._create_opponent(self)
        self._opponent.set_weights(weights)
        self._checkpoint = name
        self._policy_group = groups[self._generator.integers(len(groups))]
        self._opponent_agents = {agent for agent, group in self._groups.items() if group != self._policy_group}

    def _see(self, observations: dict, infos: dict, ended: set) -> None:
        self.agents = [agent for agent in self.environment.agents if agent not in self._opponent_agents]
        acting = [agent for agent in observations if agent in self._opponent_agents and agent not in ended]
        self._opponent_view = (
            {agent: observations[agent] for agent in acting},
            {agent: infos.get(agent, {}) for agent in acting},
        )

    def _draw(self) -> Optional[tuple[str, dict]]:
        """The opponent of the next game: its name and its weights; None for self-play."""
        return League(self._directory).draw(self._generator)

    def _shown(self, values: dict) -> dict:
        return {agent: value for agent, value in values.items() if agent not in self._opponent_agents}

    def _outcome(self) -> float:
        """The policy's: 1 victory, 0.5 draw, 0 defeat."""
        by_group = defaultdict(list)
        for agent, group in self._groups.items():
            by_group[group].append(self._returns[agent])
        policy_return = np.mean(by_group.pop(self._policy_group))
        best_opponent_return = max(np.mean(returns) for returns in by_group.values())
        if np.isclose(policy_return, best_opponent_return):
            return 0.5
        return float(policy_return > best_opponent_return)


def league_environment_creator(create_environment: Callable, algorithm_configuration) -> Callable:
    """The creator to register in Ray in place of ``create_environment``; ``algorithm_configuration``: complete."""
    options = algorithm_configuration.learner_config_dict[LEAGUE_OPTIONS_KEY]

    def create(env_config):
        env_config = copy.copy(env_config)  # the same one is given for each vectorized environment
        use_league = env_config.pop(USE_LEAGUE_KEY, True)
        environment = create_environment(env_config)
        if not use_league:
            return environment
        return LeagueEnvironment(
            environment,
            options['directory'],
            options['self_play_share'],
            lambda wrapped: CheckpointOpponent(algorithm_configuration, options['policies'], wrapped),
        )

    return create
