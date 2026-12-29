import logging
from pathlib import Path

from ray.rllib.algorithms.callbacks import DefaultCallbacks

from maxalaar_reinforcement_learning.league.league import League
from maxalaar_reinforcement_learning.league.league_environment import LEAGUE_OPTIONS_KEY, checkpoint_weights

# env_runners/league/outcomes: (checkpoint's name, outcome) of every game ended against a checkpoint.
OUTCOMES_METRIC = ('league', 'outcomes')

logger = logging.getLogger(__name__)


class LeagueCallback(DefaultCallbacks):
    """The league's side in the algorithm: a checkpoint of the policy (of every policy, together) after the first
    iteration, then one every checkpoint_frequency iterations; the results of the games (reported by the environment runners); the most beaten
    checkpoints removed.

    With export_policies_at_checkpoint, each checkpoint is also exported to league/<name>/policies/, playable without
    its code (export/policy_export.py), and kept there once the league has removed it.

    In the training's result: league/victory_rate_against_hardest and league/victory_rate_against_easiest (the measured checkpoints
    the policy beats the least and the most, a draw counting for half) and league/number_checkpoints.
    """

    def on_episode_end(self, *, env, env_index: int, metrics_logger, **kwargs) -> None:
        outcome = getattr(env.envs[env_index].unwrapped, 'league_outcome', None)  # none in the evaluation
        if outcome is not None:
            metrics_logger.log_value(OUTCOMES_METRIC, outcome, reduce='item_series')

    def on_train_result(self, *, algorithm, result: dict, **kwargs) -> None:
        options = algorithm.config.learner_config_dict[LEAGUE_OPTIONS_KEY]
        league = self._league(algorithm)
        section, name = OUTCOMES_METRIC
        # Out of the result: a list is no curve.
        outcomes = result.get('env_runners', {}).pop(section, {}).get(name, [])
        iteration = result['training_iteration']
        if outcomes:
            # RLlib gives the item itself instead of a list of one.
            league.record([outcomes] if isinstance(outcomes, tuple) else outcomes, iteration)
        if not league.checkpoints or iteration % options['checkpoint_frequency'] == 0:
            self._add(league, algorithm, iteration)
        league.remove_beaten(options['number_checkpoints_to_keep'])
        hardest, easiest = league.hardest(), league.easiest()
        result['league'] = {
            # Always there: Tune's progress.csv keeps the columns of its first line.
            'victory_rate_against_hardest': float('nan') if hardest is None else hardest.victory_rate,
            'victory_rate_against_easiest': float('nan') if easiest is None else easiest.victory_rate,
            'number_checkpoints': len(league.checkpoints),
        }

    @staticmethod
    def _league(algorithm) -> League:
        return League(Path(algorithm.config.learner_config_dict[LEAGUE_OPTIONS_KEY]['directory']))

    @staticmethod
    def _add(league: League, algorithm, iteration: int) -> None:
        policies = algorithm.config.learner_config_dict[LEAGUE_OPTIONS_KEY]['policies']
        state = algorithm.learner_group.get_state(
            components=[f'learner/rl_module/{policy}' for policy in policies], inference_only=True
        )
        modules = state['learner']['rl_module']
        weights = {policy: modules[policy] for policy in policies}
        name = f'iteration_{iteration:06d}'
        league.add(name, checkpoint_weights(weights))
        formats = algorithm.config.learner_config_dict[LEAGUE_OPTIONS_KEY]['exported_policy_formats']
        if not formats:
            return
        try:
            # Imported here: the export needs the "export" extra (onnx, onnxscript, onnxruntime).
            from maxalaar_reinforcement_learning.export.policy_export import export_weights_in_background

            export_weights_in_background(
                algorithm.config.get_multi_rl_module_spec(spaces=algorithm.spaces, inference_only=True),
                weights,
                league.directory / name,
                {'environment_configuration': algorithm.config.env_config, 'training_iteration': iteration},
                formats,
            )
        except Exception:
            # As PolicyExportCallback: the training goes on, its weights are in the league.
            logger.exception('The export of the league checkpoint %s did not start', name)
