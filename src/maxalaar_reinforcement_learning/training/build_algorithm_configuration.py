import functools
from pathlib import Path
from typing import Optional, Tuple, Type

from ray.rllib.algorithms.ppo import PPOConfig, PPO
from ray.rllib.algorithms.appo import APPOConfig, APPO
from ray.rllib.algorithms.dqn import DQNConfig, DQN
from ray.rllib.connectors.env_to_module import FlattenObservations
from ray.rllib.utils.from_config import NotProvided
from ray.rllib.algorithms import AlgorithmConfig, Algorithm
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.tune.registry import register_env

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.environments.register_environments import environment_creator, register_environment


def build_algorithm_configuration(
        experimentation_configuration: ExperimentationConfiguration,
        version_path: Optional[Path] = None,
) -> Tuple[Type[Algorithm], AlgorithmConfig]:
    """``version_path``: the training's folder, where its league is kept (needed with configuration.league)."""
    reinforcement_learning_configuration = experimentation_configuration.reinforcement_learning_configuration

    algorithm: Algorithm
    algorithm_configuration: AlgorithmConfig

    group_critic = reinforcement_learning_configuration.group_critic
    if reinforcement_learning_configuration.algorithm_name in ('PPO', 'APPO') and group_critic:
        # The same learner pipeline for both (group_critic/group_critic_algorithms.py).
        from maxalaar_reinforcement_learning.group_critic.group_critic_algorithms import (
            GroupCriticAPPO,
            GroupCriticPPO,
        )

        algorithm = GroupCriticPPO if reinforcement_learning_configuration.algorithm_name == 'PPO' else GroupCriticAPPO
        algorithm_configuration = algorithm.get_default_config()
    elif reinforcement_learning_configuration.algorithm_name == 'PPO':
        algorithm = PPO
        algorithm_configuration = PPOConfig()
    elif reinforcement_learning_configuration.algorithm_name == 'APPO':
        algorithm = APPO
        algorithm_configuration = APPOConfig()
    elif reinforcement_learning_configuration.algorithm_name == 'DQN':
        algorithm = DQN
        algorithm_configuration = DQNConfig()
    elif reinforcement_learning_configuration.algorithm_name == 'DreamerV3':
        from ray.rllib.algorithms.dreamerv3 import DreamerV3, DreamerV3Config
        algorithm = DreamerV3
        algorithm_configuration = DreamerV3Config()
    else:
        raise ValueError('Unsupported algorithm ' + str(reinforcement_learning_configuration.algorithm_name) + '.')

    algorithm_configuration.framework(reinforcement_learning_configuration.framework)

    # Environment (a class path name needs registering: RLlib's multi-agent env runners do not resolve it)
    register_environment(experimentation_configuration.environment_name)
    algorithm_configuration.environment(
        env=experimentation_configuration.environment_name,
        env_config=experimentation_configuration.environment_configuration,
        normalize_actions=reinforcement_learning_configuration.normalize_actions,
        disable_env_checking=reinforcement_learning_configuration.disable_environment_checking,
    )

    # Reinforcement Learning Module
    policy_spec_kwargs = {}
    if reinforcement_learning_configuration.architecture is not None:
        policy_spec_kwargs['module_class'] = reinforcement_learning_configuration.architecture
    if reinforcement_learning_configuration.architecture_configuration is not None:
        policy_spec_kwargs['model_config'] = reinforcement_learning_configuration.architecture_configuration

    if reinforcement_learning_configuration.initialization_checkpoint_path is not None:
        # Absolute: RLlib reads it through pyarrow, which rejects relative paths.
        rl_module_path = Path(reinforcement_learning_configuration.initialization_checkpoint_path).resolve() / 'learner_group' / 'learner' / 'rl_module'
        if not rl_module_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {rl_module_path}")
        if reinforcement_learning_configuration.is_multi_agents and reinforcement_learning_configuration.policies:
            # Multi-agent: each policy loads its weights from its subfolder
            per_policy_specs = {}
            for policy_name in reinforcement_learning_configuration.policies:
                policy_checkpoint_path = rl_module_path / policy_name
                if not policy_checkpoint_path.exists():
                    raise FileNotFoundError(f"Policy '{policy_name}' checkpoint not found: {policy_checkpoint_path}")
                per_policy_specs[policy_name] = RLModuleSpec(
                    **policy_spec_kwargs,
                    load_state_path=str(policy_checkpoint_path),
                )
            algorithm_configuration.rl_module(
                rl_module_spec=MultiRLModuleSpec(rl_module_specs=per_policy_specs),
            )
        else:
            # Single-agent: the weights are in the default module's subfolder (rl_module/ itself holds an empty state)
            module_checkpoint_path = rl_module_path / DEFAULT_MODULE_ID
            if not module_checkpoint_path.exists():
                raise FileNotFoundError(f"Module checkpoint not found: {module_checkpoint_path}")
            algorithm_configuration.rl_module(
                rl_module_spec=RLModuleSpec(**policy_spec_kwargs, load_state_path=str(module_checkpoint_path)),
            )
    elif policy_spec_kwargs:
        algorithm_configuration.rl_module(
            rl_module_spec=RLModuleSpec(**policy_spec_kwargs),
        )

    # Multi Agent
    if reinforcement_learning_configuration.is_multi_agents:
        algorithm_configuration.multi_agent(
            policies=reinforcement_learning_configuration.policies,
            policy_mapping_fn=reinforcement_learning_configuration.policy_mapping_function,
            count_steps_by=reinforcement_learning_configuration.count_steps_by,
        )

    # Training
    algorithm_configuration.training(
        gamma=reinforcement_learning_configuration.gamma,
        train_batch_size_per_learner=reinforcement_learning_configuration.train_batch_size,
        lr=reinforcement_learning_configuration.learning_rate,
        learner_connector=reinforcement_learning_configuration.learner_connector,
        num_epochs=reinforcement_learning_configuration.number_epochs,
        grad_clip=reinforcement_learning_configuration.gradient_clip,
        grad_clip_by=reinforcement_learning_configuration.gradient_clip_by,
        optimizer=reinforcement_learning_configuration.optimizer,
    )
    if reinforcement_learning_configuration.exploration_configuration is not NotProvided:
        algorithm_configuration.exploration_config = reinforcement_learning_configuration.exploration_configuration

    if isinstance(algorithm_configuration, PPOConfig):
        algorithm_configuration.training(
            use_gae=reinforcement_learning_configuration.use_generalized_advantage_estimator,
            minibatch_size=reinforcement_learning_configuration.minibatch_size,
            lambda_=reinforcement_learning_configuration.lambda_gae,
            grad_clip=reinforcement_learning_configuration.gradient_clip,
            clip_param=reinforcement_learning_configuration.clip_policy_parameter,
            vf_clip_param=reinforcement_learning_configuration.clip_value_function_parameter,
            learner_connector=reinforcement_learning_configuration.learner_connector,
            entropy_coeff=reinforcement_learning_configuration.entropy_coefficient,
            use_kl_loss=reinforcement_learning_configuration.use_kullback_leibler_loss,
            kl_coeff=reinforcement_learning_configuration.kullback_leibler_coefficient,
            kl_target=reinforcement_learning_configuration.kullback_leibler_target,
            vf_loss_coeff=reinforcement_learning_configuration.value_function_loss_coefficient,
        )
        if group_critic:
            _use_group_critic(algorithm_configuration, reinforcement_learning_configuration)

    if isinstance(algorithm_configuration, APPOConfig):
        algorithm_configuration.training(
            minibatch_size=reinforcement_learning_configuration.minibatch_size,
            clip_param=reinforcement_learning_configuration.clip_policy_parameter,
            entropy_coeff=reinforcement_learning_configuration.entropy_coefficient,
            use_kl_loss=reinforcement_learning_configuration.use_kullback_leibler_loss,
            kl_coeff=reinforcement_learning_configuration.kullback_leibler_coefficient,
            kl_target=reinforcement_learning_configuration.kullback_leibler_target,
            vf_loss_coeff=reinforcement_learning_configuration.value_function_loss_coefficient,
            tau=reinforcement_learning_configuration.tau,
            target_network_update_freq=reinforcement_learning_configuration.target_network_update_frequency,
            vtrace_clip_rho_threshold=reinforcement_learning_configuration.vtrace_clip_rho_threshold,
            vtrace_clip_pg_rho_threshold=reinforcement_learning_configuration.vtrace_clip_policy_gradient_rho_threshold,
            use_circular_buffer=reinforcement_learning_configuration.use_circular_buffer,
            circular_buffer_num_batches=reinforcement_learning_configuration.circular_buffer_number_batches,
            circular_buffer_iterations_per_batch=reinforcement_learning_configuration.circular_buffer_iterations_per_batch,
            broadcast_interval=reinforcement_learning_configuration.broadcast_interval,
        )
        algorithm_configuration.learners(
            num_aggregator_actors_per_learner=reinforcement_learning_configuration.number_aggregator_actors_per_learner,
        )
        if group_critic:
            _use_group_critic(algorithm_configuration, reinforcement_learning_configuration)

    if isinstance(algorithm_configuration, DQNConfig):
        algorithm_configuration.training(
            replay_buffer_config=reinforcement_learning_configuration.replay_buffer_configuration,
            epsilon=reinforcement_learning_configuration.epsilon,
            target_network_update_freq=reinforcement_learning_configuration.target_network_update_frequency,
            training_intensity=reinforcement_learning_configuration.training_intensity,
            num_steps_sampled_before_learning_starts=reinforcement_learning_configuration.number_steps_sampled_before_learning_starts,
            n_step=reinforcement_learning_configuration.number_step_return,
            noisy=reinforcement_learning_configuration.use_noisy_exploration,
            dueling=reinforcement_learning_configuration.use_dueling_dqn,
            double_q=reinforcement_learning_configuration.use_double_q_function,
        )

    # Environment runners
    algorithm_configuration.env_runners(
        batch_mode=reinforcement_learning_configuration.batch_mode,
        rollout_fragment_length=reinforcement_learning_configuration.rollout_fragment_length,
        num_env_runners=reinforcement_learning_configuration.number_environment_runners,
        num_envs_per_env_runner=reinforcement_learning_configuration.number_environment_per_environment_runners,
        num_cpus_per_env_runner=reinforcement_learning_configuration.number_cpus_per_environment_runners,
        num_gpus_per_env_runner=reinforcement_learning_configuration.number_gpus_per_environment_runners,
        compress_observations=reinforcement_learning_configuration.compress_observations,
        sample_timeout_s=reinforcement_learning_configuration.sample_timeout_s,
    )

    group_observation_key_spaces = reinforcement_learning_configuration.group_observation_key_spaces
    if group_observation_key_spaces:
        if not reinforcement_learning_configuration.group_critic:
            raise ValueError('group_observation_key_spaces needs group_critic (the learner fills them from its table)')
        if reinforcement_learning_configuration.flatten_observations:
            raise ValueError('group_observation_key_spaces needs Dict observations: not flatten_observations')
        from maxalaar_reinforcement_learning.group_critic.group_observation import AddGroupObservationKeys

        algorithm_configuration.env_runners(
            env_to_module_connector=lambda env, spaces, device: AddGroupObservationKeys(
                key_spaces=group_observation_key_spaces,
            ),
        )
    elif reinforcement_learning_configuration.flatten_observations:
        algorithm_configuration.env_runners(
            env_to_module_connector=lambda env, spaces, device: FlattenObservations(
                multi_agent=reinforcement_learning_configuration.is_multi_agents,
            ),
        )

    # Learners
    algorithm_configuration.learners(
        num_learners=reinforcement_learning_configuration.number_learners,
        num_cpus_per_learner=reinforcement_learning_configuration.number_cpus_per_learner,
        num_gpus_per_learner=reinforcement_learning_configuration.number_gpus_per_learner,
    )

    # Evaluation
    algorithm_configuration.evaluation(
        evaluation_interval=reinforcement_learning_configuration.evaluation_interval,
        evaluation_num_env_runners=reinforcement_learning_configuration.evaluation_num_environment_runners,
        evaluation_duration=reinforcement_learning_configuration.evaluation_duration,
        evaluation_parallel_to_training=reinforcement_learning_configuration.evaluation_parallel_to_training,
        evaluation_sample_timeout_s=reinforcement_learning_configuration.evaluation_sample_timeout_s,
    )

    # Callbacks
    if reinforcement_learning_configuration.callback is not NotProvided:
        algorithm_configuration.callbacks(reinforcement_learning_configuration.callback)
    if reinforcement_learning_configuration.checkpoint_score_attribute is not None:
        algorithm_configuration.callbacks(on_train_result=functools.partial(
            report_checkpoint_score, score_attribute=reinforcement_learning_configuration.checkpoint_score_attribute))

    if reinforcement_learning_configuration.learning_agent_share != 1.0:
        _use_learning_agent_share(algorithm_configuration, reinforcement_learning_configuration)

    # New API Stack
    algorithm_configuration.api_stack(
        enable_rl_module_and_learner=True,
        enable_env_runner_and_connector_v2=True,
    )

    if reinforcement_learning_configuration.number_critic_only_iterations and not (
        group_critic and isinstance(algorithm_configuration, PPOConfig) and not isinstance(algorithm_configuration, APPOConfig)
    ):
        raise ValueError('number_critic_only_iterations needs PPO with group_critic (its learner freezes the policy)')

    # Last: the league's opponents are built from the complete configuration.
    if reinforcement_learning_configuration.league is not None:
        _use_league(algorithm_configuration, experimentation_configuration, version_path)

    return algorithm, algorithm_configuration


def report_checkpoint_score(score_attribute: str, result: dict, **_) -> None:
    """Copy the checkpoint score (a nested metric, e.g. 'evaluation/env_runners/episode_return_mean') to the top
    level of the iteration's result, under that same name: Tune looks the score up there only, without flattening the
    result, and with the score missing it silently keeps the last checkpoints instead of the best ones. Nothing before
    the metric exists (before the first evaluation)."""
    value = result
    for key in score_attribute.split('/'):
        if not isinstance(value, dict) or key not in value:
            return
        value = value[key]
    result[score_attribute] = value


def _use_group_critic(algorithm_configuration: AlgorithmConfig, reinforcement_learning_configuration) -> None:
    """PPO or APPO with a critic per group (group_critic/): their learners' options; the learner classes and the
    learner pipeline come with the algorithm classes (group_critic_algorithms.py)."""
    from maxalaar_reinforcement_learning.group_critic.group_critic_appo_learner import (
        GROUP_IMPORTANCE_RATIO_KEY,
        GROUP_IMPORTANCE_RATIOS,
    )
    from maxalaar_reinforcement_learning.group_critic.group_critic_learner import (
        NUMBER_CRITIC_ONLY_ITERATIONS_KEY,
        STANDARDIZE_ADVANTAGES_KEY,
    )

    learner_options = {
        STANDARDIZE_ADVANTAGES_KEY: reinforcement_learning_configuration.group_critic_standardize_advantages,
        NUMBER_CRITIC_ONLY_ITERATIONS_KEY: reinforcement_learning_configuration.number_critic_only_iterations,
    }
    if isinstance(algorithm_configuration, APPOConfig):
        if algorithm_configuration.minibatch_size is not None:
            raise ValueError("APPO with group_critic: the loss needs whole batches, minibatch_size must be None")
        if reinforcement_learning_configuration.group_importance_ratio not in GROUP_IMPORTANCE_RATIOS:
            raise ValueError(f"group_importance_ratio: one of {GROUP_IMPORTANCE_RATIOS}")
        learner_options[GROUP_IMPORTANCE_RATIO_KEY] = reinforcement_learning_configuration.group_importance_ratio
    algorithm_configuration.learners(
        learner_config_dict={**algorithm_configuration.learner_config_dict, **learner_options},
    )


def _use_learning_agent_share(algorithm_configuration: AlgorithmConfig, reinforcement_learning_configuration) -> None:
    """A share of the agents only goes to the learner (training/learning_agents.py)."""
    from maxalaar_reinforcement_learning.training.learning_agents import keep_learning_agents

    share = reinforcement_learning_configuration.learning_agent_share
    if not 0 < share <= 1:
        raise ValueError(f'learning_agent_share is above 0 and at most 1, not {share}')
    if (
            not reinforcement_learning_configuration.is_multi_agents
            or reinforcement_learning_configuration.count_steps_by != 'agent_steps'
            or reinforcement_learning_configuration.algorithm_name != 'PPO'
    ):
        raise ValueError("learning_agent_share needs a multi-agent PPO with count_steps_by 'agent_steps'")
    algorithm_configuration.callbacks(on_sample_end=functools.partial(keep_learning_agents, share=share))


def _use_league(
        algorithm_configuration: AlgorithmConfig,
        experimentation_configuration: ExperimentationConfiguration,
        version_path: Optional[Path],
) -> None:
    """Self-play against earlier checkpoints of the policy (league/)."""
    from maxalaar_reinforcement_learning.league.league_callback import LeagueCallback
    from maxalaar_reinforcement_learning.league.league_environment import (
        LEAGUE_OPTIONS_KEY,
        USE_LEAGUE_KEY,
        league_environment_creator,
    )

    reinforcement_learning_configuration = experimentation_configuration.reinforcement_learning_configuration
    policies = list(reinforcement_learning_configuration.policies or [])
    if not reinforcement_learning_configuration.is_multi_agents or len(policies) != 1:
        raise ValueError(f'league: for multi-agent trainings of one policy, not {policies}')
    if reinforcement_learning_configuration.algorithm_name not in ('PPO', 'APPO'):
        raise ValueError(f'league: for PPO and APPO, not {reinforcement_learning_configuration.algorithm_name}')
    if version_path is None:
        raise ValueError('league: build_algorithm_configuration needs the version_path of the training')
    league = reinforcement_learning_configuration.league
    algorithm_configuration.learners(
        learner_config_dict={
            **algorithm_configuration.learner_config_dict,
            LEAGUE_OPTIONS_KEY: {
                'directory': str(Path(version_path).resolve() / 'league'),
                'policy': policies[0],
                'self_play_share': league.self_play_share,
                'checkpoint_frequency': league.checkpoint_frequency,
                'number_checkpoints_to_keep': league.number_checkpoints_to_keep,
            },
        },
    )
    callback = reinforcement_learning_configuration.callback
    others = [] if callback is NotProvided else callback if isinstance(callback, list) else [callback]
    algorithm_configuration.callbacks([*others, LeagueCallback])
    algorithm_configuration.evaluation(evaluation_config=AlgorithmConfig.overrides(env_config={USE_LEAGUE_KEY: False}))
    # Under the same name: the trial's folder and the checkpoints keep the environment's.
    name = experimentation_configuration.environment_name
    register_env(name, league_environment_creator(environment_creator(name), algorithm_configuration))
