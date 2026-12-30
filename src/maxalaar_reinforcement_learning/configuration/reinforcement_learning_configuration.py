from copy import deepcopy
from pathlib import Path
from typing import Optional, List, Callable, Dict, Set, Type, Union
import yaml

from gymnasium import Space
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.core.rl_module import RLModule
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.utils.from_config import NotProvided, _NotProvided
from ray.rllib.utils.typing import LearningRateOrSchedule
from torch.optim import Optimizer

from maxalaar_reinforcement_learning.architectures.dense_ppo import DensePPO
from maxalaar_reinforcement_learning.configuration.league_configuration import LeagueConfiguration


class ReinforcementLearningConfiguration:
    def __init__(self, algorithm_name: str = 'PPO'):
        # Generale
        # The family of trainings in the experimentation (experiments/<machine>/<experimentation>/<training_name>/),
        # whose runs, small variations of it, are numbered version_N.
        self.training_name: str = 'base'
        self.algorithm_name: str = algorithm_name

        # Framework
        self.framework: str = 'torch'

        # Resources
        self.number_gpu: int | _NotProvided = NotProvided

        # Environment
        self.normalize_actions: bool | _NotProvided = NotProvided
        self.disable_environment_checking: bool | _NotProvided = NotProvided

        # Training
        self.gamma: float | _NotProvided = NotProvided
        self.flatten_observations: bool = False
        self.architecture: Optional[Type[RLModule]] = None
        self.architecture_configuration: Union[DefaultModelConfig, Dict, None] = None
        self.train_batch_size: int | _NotProvided = NotProvided
        self.learning_rate: float | _NotProvided = NotProvided
        self.exploration_configuration: dict | _NotProvided = NotProvided
        self.learner_connector: Callable | _NotProvided = NotProvided
        self.number_epochs: int | _NotProvided = NotProvided
        self.gradient_clip: float | _NotProvided = NotProvided
        self.gradient_clip_by: str | _NotProvided = NotProvided
        self.optimizer: Dict | _NotProvided = NotProvided

        # Multi Agent
        self.is_multi_agents: bool = False
        self.policies: Optional[Set[str]] = None
        self.policy_mapping_function: Optional[Callable] = None
        # What train_batch_size and rollout_fragment_length count: 'env_steps' (RLlib's default) or 'agent_steps'.
        # With a number of agents that varies (agents that die), only 'agent_steps' with batch_mode
        # 'truncate_episodes' gives batches of a fixed size (to a step of every agent per env runner).
        self.count_steps_by: str | _NotProvided = NotProvided
        # The share of the agents whose steps go to the learner, from above 0 to 1 (all): each agent is drawn once per
        # episode, all of them act with the same policy. train_batch_size counts the steps learned from only, so a batch
        # holds about 1 / share times more episodes (training/learning_agents.py). PPO, with count_steps_by 'agent_steps'.
        self.learning_agent_share: float = 1.0
        # PPO and APPO: a critic per group of agents (group_critic/, one pipeline for both): the advantages (GAE for PPO,
        # V-trace for APPO) and the value loss per group and time step, for agents sharing their reward. Each agent's
        # infos must give its group and the time step (GROUP_INFORMATION_KEY, TIME_INFORMATION_KEY); the critic's input
        # is the same for every member, in their observations or once per group in the infos
        # (CRITIC_OBSERVATION_INFORMATION_KEY). With APPO, the batches are not cut into minibatches (minibatch_size None).
        self.group_critic: bool = False
        # PPO with group_critic and several policies: the class of the one critic of them all, a module of its own
        # (group_critic/critic_module.py: a GroupCriticModule), its model_config, and the space of its input. The
        # policies' modules then learn their policy only, whatever critic they hold. None: each policy has its own.
        self.group_critic_architecture: Optional[Type[RLModule]] = None
        self.group_critic_architecture_configuration: Optional[Dict] = None
        self.group_critic_observation_space: Optional[Space] = None
        # The group advantages standardized over the rows of action (mean 0, standard deviation 1), PPO's and APPO's.
        self.group_critic_standardize_advantages: bool = True
        # With group_critic and the critic's input in the infos: the observation keys the environment leaves out of its
        # agents' observations, once per group in the critic's input (group_critic/group_observation.py), and their
        # spaces. The policy still reads them: put back when it acts, taken from the critic table when it learns.
        self.group_observation_key_spaces: Optional[Dict] = None
        # APPO with group_critic: a group's importance ratio, 'product' (of its acting members' ratios: its joint
        # action's) or 'geometric_mean' (group_critic_appo_learner.py).
        self.group_importance_ratio: str = 'product'

        # League: self-play against earlier checkpoints of the policy too (league/); None: without. PPO or APPO,
        # multi-agent; with several policies, a checkpoint holds them all.
        self.league: Optional[LeagueConfiguration] = None

        # DQN and APPO
        self.tau: float | _NotProvided = NotProvided
        self.target_network_update_frequency: int | _NotProvided = NotProvided

        # APPO only (with clip_policy_parameter, entropy_coefficient, the Kullback-Leibler ones,
        # value_function_loss_coefficient, minibatch_size, tau and target_network_update_frequency)
        self.vtrace_clip_rho_threshold: float | _NotProvided = NotProvided
        self.vtrace_clip_policy_gradient_rho_threshold: float | _NotProvided = NotProvided
        self.use_circular_buffer: bool | _NotProvided = NotProvided
        self.circular_buffer_number_batches: int | _NotProvided = NotProvided
        self.circular_buffer_iterations_per_batch: int | _NotProvided = NotProvided
        self.broadcast_interval: int | _NotProvided = NotProvided
        # Processes that turn the env runners' episodes into train batches, apart from the learner (RLlib's
        # AggregatorActor); 0: the learner does it.
        self.number_aggregator_actors_per_learner: int | _NotProvided = NotProvided

        # DQN only
        self.training_intensity: int | _NotProvided = NotProvided
        self.replay_buffer_configuration: dict | _NotProvided = NotProvided
        self.epsilon: LearningRateOrSchedule | _NotProvided = NotProvided
        self.number_steps_sampled_before_learning_starts: int | _NotProvided = NotProvided

        self.number_step_return: int | _NotProvided = NotProvided
        self.use_noisy_exploration: bool | _NotProvided = NotProvided
        self.use_dueling_dqn: bool | _NotProvided = NotProvided
        self.use_double_q_function: bool | _NotProvided = NotProvided

        # PPO only
        self.use_generalized_advantage_estimator: bool | _NotProvided = NotProvided
        self.minibatch_size: int | _NotProvided = NotProvided
        self.lambda_gae: float | _NotProvided = NotProvided
        self.clip_policy_parameter: float | _NotProvided = NotProvided
        self.clip_value_function_parameter: float | _NotProvided = NotProvided
        self.entropy_coefficient: float | _NotProvided = NotProvided
        self.use_kullback_leibler_loss: bool | _NotProvided = NotProvided
        self.kullback_leibler_coefficient: float | _NotProvided = NotProvided
        self.kullback_leibler_target: float | _NotProvided = NotProvided
        self.value_function_loss_coefficient: float | _NotProvided = NotProvided

        # Environment runners
        self.batch_mode: str | _NotProvided = NotProvided  # 'complete_episodes' or 'truncate_episodes'
        self.rollout_fragment_length: int | _NotProvided = NotProvided
        self.number_environment_runners: int | _NotProvided = NotProvided
        self.number_environment_per_environment_runners: int | _NotProvided = NotProvided
        self.number_cpus_per_environment_runners: int | _NotProvided = NotProvided
        self.number_gpus_per_environment_runners: float | _NotProvided = NotProvided
        self.compress_observations: bool | _NotProvided = NotProvided
        self.sample_timeout_s: int | _NotProvided = NotProvided

        # Learners
        self.number_learners: int | _NotProvided = NotProvided
        self.number_cpus_per_learner: int | _NotProvided = NotProvided
        self.number_gpus_per_learner: int | _NotProvided = NotProvided

        # Evaluation
        self.evaluation_interval: int = 50
        # In place of RLlib's own evaluation: a function (algorithm, evaluation_env_runner_group) -> (metrics, environment
        # steps, agent steps). evaluation/play_against_initial_policy.py: evaluation_duration games of a self-play
        # against the policy it started from, on the training's environment runners.
        self.evaluation_function: Optional[Callable] = None
        # The options given to the environment's reset at each game of play_against_initial_policy (None: none), for an
        # environment whose training games start in several ways, only one of them to be measured.
        self.evaluation_reset_options: Optional[dict] = None
        self.evaluation_num_environment_runners: int | _NotProvided = NotProvided
        self.evaluation_duration_unit: str | _NotProvided = NotProvided
        self.evaluation_duration: int = 100
        self.evaluation_parallel_to_training: bool | _NotProvided = NotProvided
        self.evaluation_sample_timeout_s: int | _NotProvided = NotProvided

        # Callbacks
        self.callback: DefaultCallbacks | _NotProvided = NotProvided
        self.use_wandb: bool = False

        # Stopping Criterion
        # Tune's: the values to reach ({'training_iteration': 100}), or a function (trial_id, result) -> bool, which gets
        # the result nested from Tune and flattened ('env_runners/episode_return_mean') at the end of a curriculum stage.
        self.stopping_criterion: Optional[Dict | Callable] = None

        # Initialization from previous checkpoint (transfer learning)
        self.initialization_checkpoint_path: Optional[Path] = None
        # PPO with group_critic: the first iterations train the critic only, the policy plays without changing. For a
        # start from a checkpoint in a game whose rewards or rules changed, until the critic knows them. The policy and
        # the critic must share no weights.
        self.number_critic_only_iterations: int = 0

        # Failures: how many times Tune resumes the trial from its last checkpoint after it fails (FailureConfig's
        # max_failures, over the whole training); -1: always. Fixed when the training starts, as the checkpoint
        # configuration: a resumed training keeps it.
        self.maximum_trial_failures: int = 0

        # Checkpoint Configuration
        self.number_checkpoint_to_keep: Optional[int] = 10
        self.checkpoint_score_attribute: Optional[str] = 'evaluation/env_runners/episode_return_mean'
        self.checkpoint_score_order: str = 'max'
        self.checkpoint_frequency: int = 50
        self.checkpoint_at_end: Optional[bool] = None
        # Each checkpoint (the league's too) also gets its policies exported, playable without their code (export/policy_export.py;
        # needs the "export" extra), in each of exported_policy_formats ('onnx', 'ncnn'). Only for a new training: a
        # resumed one keeps the callbacks it started with.
        self.export_policies_at_checkpoint: bool = False
        self.exported_policy_formats: list[str] = ['onnx']

    def to_yaml_file(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        file_path = directory / 'reinforcement_learning_configuration.yaml'
        configuration_dictionary = {key: value for key, value in self.__dict__.items() if value is not NotProvided}

        with open(file_path, 'w') as file:
            yaml.dump(configuration_dictionary, file)

    def clone(self):
        deep_copy = deepcopy(self)

        for attribute_name in dir(deep_copy):
            if not attribute_name.startswith('_'):
                attribute_value = getattr(deep_copy, attribute_name)
                if type(attribute_value) == type(NotProvided):
                    setattr(deep_copy, attribute_name, NotProvided)

        return deep_copy






