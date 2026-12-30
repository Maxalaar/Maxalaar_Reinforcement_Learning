"""The evaluation of a self-play: games against the policy the training started from (decided with
Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-29).

    configuration.evaluation_function = play_against_initial_policy
    configuration.evaluation_interval = 20   # iterations
    configuration.evaluation_duration = 200  # games
    configuration.evaluation_reset_options = {...}  # given to the environment's reset for these games only; None: none

In self-play, the policy's own results stay around a draw whatever it learns; the initial policy never changes. It is
apart from the league (league/), whose games are for training. Its weights are kept in version_N/initial_policy.npz
before the first update (InitialPolicyCallback).

The games are played on the training's environment runners, which wait meanwhile: no other environment to hold in
memory. Both sides play without exploration, the policy's side drawn at random, and nothing of them is learnt. The
games the runners had begun for the training are dropped, they begin new ones.

In the training's result, under evaluation/env_runners/: reward_against_initial_policy, the mean of +1 for a victory, 0 for a draw
and -1 for a defeat, and the rates of the three. A side wins as in the league, by its agents' mean return: any game of
several groups of agents (critic_group in the infos), whatever its rewards. The league keeps its own notation, 1, 0.5, 0
(a victory rate; the user's choice, other projects use it).
"""

import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import ray
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger

from maxalaar_reinforcement_learning.league.league_environment import (
    CheckpointOpponent,
    LeagueEnvironment,
    checkpoint_weights,
)

# In the algorithm configuration's learner_config_dict, as the league's options.
INITIAL_POLICY_OPTIONS_KEY = 'initial_policy'
METRICS = (
    'reward_against_initial_policy',
    'victory_rate_against_initial_policy',
    'draw_rate_against_initial_policy',
    'defeat_rate_against_initial_policy',
    'games_against_initial_policy',
)


def _options(algorithm) -> dict:
    return algorithm.config.learner_config_dict[INITIAL_POLICY_OPTIONS_KEY]


def _current_weights(algorithm) -> dict[str, np.ndarray]:
    policies = _options(algorithm)['policies']
    state = algorithm.learner_group.get_state(
        components=[f'learner/rl_module/{policy}' for policy in policies], inference_only=True
    )
    return checkpoint_weights({policy: state['learner']['rl_module'][policy] for policy in policies})


class InitialPolicyCallback(DefaultCallbacks):
    """Keeps the weights the training starts from; a training resumed after a failure finds them there."""

    def on_algorithm_init(self, *, algorithm, **kwargs) -> None:
        file = Path(_options(algorithm)['file'])
        if file.exists():
            return
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary = file.with_suffix('.temporary')
        with open(temporary, 'wb') as opened:
            np.savez(opened, **_current_weights(algorithm))
        os.replace(temporary, file)

    def on_train_result(self, *, algorithm, result: dict, **kwargs) -> None:
        # Always there: Tune's progress.csv keeps the columns of its first line. NaN without an evaluation at this
        # iteration: RLlib can give the last one's again.
        interval = algorithm.config.evaluation_interval
        evaluated = bool(interval) and result['training_iteration'] % interval == 0
        evaluation = result.setdefault('evaluation', {}).setdefault('env_runners', {})
        for metric in METRICS:
            if not evaluated or metric not in evaluation:
                evaluation[metric] = float('nan')


class AgainstInitialPolicy(LeagueEnvironment):
    """Every game against the same weights, on an environment that the training goes on using afterwards."""

    def __init__(self, environment, weights: dict[str, np.ndarray], create_opponent):
        super().__init__(environment, Path(), 0.0, create_opponent)
        self._weights = weights

    def _draw(self):
        return INITIAL_POLICY_OPTIONS_KEY, self._weights


def play_games(environment: AgainstInitialPolicy, player, games: int, reset_options: Optional[dict] = None) -> tuple[list[float], int, int]:
    """The result of each game for ``player``, then the environment steps and the player's agent steps."""
    results, environment_steps, agent_steps = [], 0, 0
    for _ in range(games):
        observations, infos = environment.reset(options=reset_options)
        ended: set = set()
        while '__all__' not in ended:
            acting = [agent for agent in observations if agent not in ended]
            actions = player.actions(
                {agent: observations[agent] for agent in acting}, {agent: infos.get(agent, {}) for agent in acting}
            )
            observations, _, terminations, truncations, infos = environment.step(actions)
            ended = {agent for ends in (terminations, truncations) for agent, end in ends.items() if end}
            environment_steps += 1
            agent_steps += len(acting)
        # The league's notation (1, 0.5, 0) into a reward's (1, 0, -1).
        results.append(2.0 * environment.league_outcome[1] - 1.0)
    return results, environment_steps, agent_steps


def _play_on_runner(runner, games: int, initial, current) -> tuple[list[float], int, int]:
    initial, current = ray.get([initial, current])
    options = runner.config.learner_config_dict[INITIAL_POLICY_OPTIONS_KEY]
    policies = options['policies']
    # The training's environment, out of its league if it has one.
    trained = runner.env.envs[0].unwrapped
    environment = trained.environment if isinstance(trained, LeagueEnvironment) else trained

    def create_player(spaces):
        return CheckpointOpponent(runner.config, policies, spaces, explore=False)

    try:
        against = AgainstInitialPolicy(environment, initial, create_player)
        player = create_player(against)
        player.set_weights(current)
        return play_games(against, player, games, options['reset_options'])
    finally:
        # The training's game was interrupted: as after RLlib's own sample(num_episodes=...).
        runner._needs_initial_reset = True


def play_against_initial_policy(algorithm, evaluation_env_runner_group) -> tuple[dict, int, int]:
    """RLlib's custom_evaluation_function: evaluation_duration games of the policy against the initial one."""
    group = algorithm.env_runner_group
    runners = group.healthy_env_runner_ids()
    games = algorithm.config.evaluation_duration
    # The same number for each runner, decided before: stopping at the first games over would favour the short ones.
    shares = {runner: games // len(runners) + (rank < games % len(runners)) for rank, runner in enumerate(runners)}
    with np.load(_options(algorithm)['file'], allow_pickle=False) as file:
        initial = ray.put(dict(file))
    current = ray.put(_current_weights(algorithm))
    played = group.foreach_env_runner(
        lambda runner: _play_on_runner(runner, shares.get(runner.worker_index, 0), initial, current)
        if shares.get(runner.worker_index, 0) else ([], 0, 0),
        local_env_runner=False,
        timeout_seconds=None,
    )
    results = [result for runner_results, _, _ in played for result in runner_results]
    if not results:
        raise RuntimeError('play_against_initial_policy: no environment runner finished its games')
    metrics = dict(zip(METRICS, (
        float(np.mean(results)),
        *(sum(math.isclose(result, kind) for result in results) / len(results) for kind in (1.0, 0.0, -1.0)),
        len(results),
    )))
    # RLlib takes the results of a custom evaluation from its metrics, not from what the function returns; merged there
    # like those of its own evaluation runners.
    merged = MetricsLogger(root=False)
    for name, value in metrics.items():
        merged.log_value(name, value, reduce='mean', window=1)
    algorithm.metrics.aggregate([merged.reduce()], key=('evaluation', 'env_runners'))
    return metrics, sum(steps for _, steps, _ in played), sum(steps for _, _, steps in played)
