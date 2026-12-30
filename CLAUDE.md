# Maxalaar_Reinforcement_Learning

Thin personal layer over Ray RLlib (configurations, training, evaluation, export, environments), extracted on
2026-10-15 from the thesis repository /media/SSD_1To/Programing_Projects/Python/Clustering_Agent_Latent_Space
(which stays untouched as the thesis archive; thesis-only code stayed there).

## Conventions
- Discuss with the user in French. Names in full, no acronyms in file, folder and identifier names.
- Conda environment `Maxalaar_Reinforcement_Learning` (Python 3.13, /media/SSD_1To/conda/envs/), `pip install -e .`;
  `glib` installed by conda for OpenCV on NixOS; conda variable `TORCH_DISABLE_NATIVE_JIT=1`
  (torch 2.14 routes some GPU ops, such as 1×1 attention, to Triton kernels that need /sbin/ldconfig and a C compiler,
  both absent on NixOS). Ray pinned to 2.54.0 in pyproject.toml.
- Scripts run from the project root (paths like `experiments/` are relative to the working directory).
- experiments/<machine>/<experimentation>/... (decided with Beyond_All_Reason_Reinforcement_Learning's user,
  2026-12-04; utilities/machine.py): the first level is the machine, its host name in lower case, so that the
  machines' experiments sit side by side and are shared without overlapping (synchronize.py).
- Then <training_name>/ ('base', a family of trainings) and version_N/ (a run, a small variation of it), holding
  everything made from that training: <experimentation>/<training_name>/version_N/training/ (Tune's experiment
  folder), .../version_N/videos/; projects add their own folders in version_N/ (the user's choice, 2026-12-21;
  before: reinforcement_learning/<training_name>/version_N/ and videos/episodes/..., still readable through an
  explicit path). Every path from ExperimentationConfiguration's methods (version_path, training_path,
  training_version_path, training_videos_path).
- Configuration files define a variable named like the file (`get_configuration_class` relies on it).

## Decisions
- Environments are lazily imported through `environments/register_environments.py` (name -> "module:attribute");
  optional dependencies are pyproject extras. Only CartPole (the tests) and Atari (Atari_Explainability) are kept
  (the user's choice, 2026-12-22); the thesis's other environments stay in Clustering_Agent_Latent_Space, fetched
  from there when needed.
- The Ray optimizer-restore patch is installed by a .pth file (`scripts/install_ray_patch.py`), not by
  `ray.init(runtime_env=...)`: the user chose to avoid per-actor setup cost. sitecustomize.py does not work with
  conda's Python 3.13, which ships one.
- `ExperimentationConfiguration` only holds reinforcement learning fields; other projects subclass it.
- Curriculum mode (training/curriculum_training.py, scripts/train_curriculum.py): stages are experimentation
  configuration files, each until its stopping_criterion; the next starts from its final checkpoint (weights only).
  State in experiments/<machine>/<curriculum>/version_k/curriculum_state.json; running it again resumes (--new: a new run).
- No game-specific code here (the user's rule): a game's environment, network and experiments live in its own
  repository, which names its environment by class path (environment_name "package.module.Class", registered by
  environments/register_environments.register_environment). Example: Beyond All Reason, in
  /media/SSD_1To/Programing_Projects/Python/Beyond_All_Reason_Reinforcement_Learning (package
  beyond_all_reason_reinforcement_learning), trained from that repository root with the scripts of this one.

- Exported policies (decided with the user, 2026-11-08; export/policy_export.py): an RLlib checkpoint loads only while
  its module class exists under the same import path. With export_policies_at_checkpoint (False by default: it needs
  the "export" extra), each checkpoint gets <checkpoint>/policies/<policy>/policy.onnx (observation leaves -> action
  leaves: forward_inference, then the module's distribution's to_deterministic, Box actions clipped to their bounds;
  no exploration, decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-09: the distribution can
  change without breaking an exported policy) and policy.json (inputs, outputs, spaces, environment configuration,
  module class, commits, files of each format), playable without the code. Only new trainings: a resumed one keeps
  the callbacks it started with; scripts/export_policies.py exports existing checkpoints. An architecture to export
  must not branch on the data (`if mask.any():` breaks torch.export).
- One export, ONNX and ncnn (merged with the thesis export, decided with Beyond_All_Reason_Reinforcement_Learning's
  user, 2026-12-11): PolicyNetwork (forward_inference, no method of the module's own) for both, formats chosen by
  --formats / exported_policy_formats (onnx by default). ncnn (export/ncnn_format.py; inference on small devices,
  batch of 1) ends at the distribution's inputs, pnnx having no argmax, decoded by policy.ncnn.json (categorical,
  diagonal Gaussian; another distribution refused), which also describes the graph for a display (layers, weights of
  each InnerProduct). Recurrent modules in both: the state as inputs and outputs (state_in.*, state_out.*); ncnn keeps
  only the state the action depends on. pnnx (20261020) crashes on an LSTM whose output is unused: DenseLstmPPO's
  _forward_inference runs the actor only. A network with operations ncnn has not (masks: torch.eq, masked_fill;
  Beyond All Reason's module) is refused; TransformerPPO masks by an addition to the attention scores, which passes. The thesis's checkpoint selection (best, v1...vN, manifest.yaml, export/)
  was dropped.

- A critic per group of agents (decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-11-28;
  group_critic/): RLlib 2.54 has none on its new API stack (its MAPPO example, ray PR #56309, is not merged).
  `configuration.group_critic = True` (PPO) puts GroupCriticLearner: GroupAdvantageEstimation in place of RLlib's GAE
  connector computes the critic once per group and time step and GAE on the group's trajectory, every member acting
  then getting the group's advantage (a member that dies gets what follows its death, so agents can be terminated at
  once and batch_mode "truncate_episodes" works); the value loss is weighted by 1 / (members acting then). The
  environment gives each agent's group and time step in its infos (critic_group, critic_time), and the critic's input
  must be the same for every member. The critic's input can come once per group and time step in the infos of one
  member (critic_observation), out of the agents' observations: the connector builds a table of them per update
  (critic_tables) and each row's index (critic_index), and the value loss runs the critic on the table's rows the
  minibatch refers to. The module then needs the critic's observation space apart (its model_config).
  configuration.group_observation_key_spaces: keys the environment leaves out of the agents' observations, in the
  critic's input only; put back for the policy (AddGroupObservationKeys, then GroupCriticLearner from the table).
  configuration.number_critic_only_iterations (PPO, 2026-12-24): the first iterations train the critic only, for a start
  from a checkpoint in a game whose rewards or rules changed; not started again by a resumed training.
  One critic for several policies (decided with the same user, 2026-12-27; PPO): configuration.group_critic_architecture,
  a GroupCriticModule (critic_module.py) named "critic" beside the policies, learner only: one table of every policy's
  rows, the same advantage whatever the policy, its own optimizer; the minibatches are SharedCriticMinibatches' (RLlib's
  would learn the smallest policy many more times). With initialization_checkpoint_path, a module missing from the
  checkpoint starts from its only policy (RLlib ignores the names of weights that do not match: the class must check).
  With APPO (GroupCriticAPPOLearner: V-trace once per group, group_importance_ratio) the critic reads the agents'
  observations: no critic_observation in the infos, and group_observation_key_spaces is refused.

- Evaluation of a self-play (decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-29;
  evaluation/play_against_initial_policy.py): configuration.evaluation_function = play_against_initial_policy, RLlib's
  custom_evaluation_function: evaluation_duration games, without exploration, against the weights the training started
  from (version_N/initial_policy.npz), apart from the league, on the training's runners. Curves
  environment/reward_ (1 victory, 0 draw, -1 defeat), victory_rate_, draw_rate_, defeat_rate_against_initial_policy.
  evaluation_reset_options (2026-12-30): given to the environment's reset for these games only, to measure one start of
  an environment that has several.
  The league keeps 1, 0.5, 0 (other projects use it: Godot_Reinforcement_Learning); every game of it is in games.csv.

- League (decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-20; league/): configuration.league =
  LeagueConfiguration(self_play_share=0.5, checkpoint_frequency=100, number_checkpoints_to_keep=20), the three
  parameters the user wanted; the rest is constants in the code. The word is "checkpoint" (not snapshot nor copy).
  self_play_share of the games are self-play; in the others, one group of agents (critic_group in the infos, else every
  agent is one) is played by a checkpoint of the policy's weights, drawn by (1 - victory rate)^2 (AlphaStar's
  prioritized fictitious self-play) from version_N/league/ (league.json, <checkpoint>.npz). Full, the league drops the
  most beaten one, after 20 games against it at least. The opponent is part of the environment (the user's rule):
  LeagueEnvironment wraps it, registered under its name, and RLlib never sees the opponent's agents (not sampled, not
  counted in train_batch_size). The evaluation plays without the league. Not for recurrent policies. Two curves:
  environment/victory_rate_against_hardest_checkpoint and _easiest_, the first a saw-tooth when all goes well (it falls at each new hardest
  one); it does not measure absolute progress. With several policies, a checkpoint holds them all (<policy>/<parameter> in
  its .npz) and plays them by the policy_mapping_function. Each checkpoint is also
  exported to league/<name>/policies/ with export_policies_at_checkpoint (2026-12-29), kept once it left the league and
  sent to Hugging Face; the rest of the folder is not.

- Restarts without a supervisor (decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-04): only
  train.py and continue_training.py are launched; the configuration
  sets Ray's own options, in full names: ray_memory_usage_threshold (RAY_memory_usage_threshold, set before ray.init),
  maximum_trial_failures (FailureConfig's max_failures, stored in the trial: a resume keeps the value it started with;
  tested by test_a_failed_trial_resumes_from_its_last_checkpoint). RLlib restarts dead environment runners by default,
  which works only with patches/env_runner_restart.py (2026-12-26) when the environment creator is larger than ~100 kB.

- Experiments shared between machines (decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-04;
  synchronization/hugging_face.py, scripts/synchronize.py): a private Hugging Face dataset,
  not GitHub; only results (is_synchronized: result.json, progress.csv, error.txt, params.json, *.yaml,
  checkpoint_*/policies/, evaluations/). The repository has the layout of experiments/, one folder per machine:
  a machine sends its own, receives the others' (never sent back). Three-way against a state in ~/.cache/maxalaar_reinforcement_learning/; what Tune deletes stays on Hugging Face (the history of
  the policies) and is not received back; nothing is deleted there; the commit is made on the revision read.
  scripts/synchronize.py runs it every 10 minutes (--once: one time). The monitoring's curves are in
  ~/.cache/maxalaar_reinforcement_learning/monitoring/<project>, rebuilt from the results: experiments/ holds only
  results.

- Monitoring (decided with Beyond_All_Reason_Reinforcement_Learning's user, 2026-12-10): the curves are defined once
  (monitoring/curves.py: chosen curves, sections ranked by SECTIONS since TensorBoard sorts them by name). Two scripts:
  scripts/monitoring.py, the page here (TensorBoard, one event file per training version appended to; and this
  machine's resources every 5 s, run machine/<host>, since 2026-12-15: system_resource_monitoring.py merged in; the
  graphics processors' power since 2026-12-22); its core is monitoring/page.py (2026-12-22), so that another project
  adds its own runs to the page: show(updates=[...]) calls its functions at each refresh, they write with
  append_events() in runs of their own, and update_logs() deletes only the runs it wrote (Maxalaar_Explainability's
  scripts/monitoring.py: the explainability stages);
  scripts/synchronize.py, everything that leaves the machine, in a loop (--period_seconds, 600): Hugging Face, then
  Weights & Biases (synchronization/weights_and_biases.py: this machine's trainings only, as on Hugging Face, so
  every machine can run it; the runs it sent are deleted and sent again when curves.definition() changes). Pure
  python, no shell script. Trackio (slow page) and MLflow (too many options) were dropped; a Hugging Face Docker Space
  needs a PRO subscription.

## Known issues / follow-ups
- Machine profiles (resources separate from experiments) not done yet; only the cart_pole configurations
  were migrated; cluster/criann scripts updated but not run.
- Lint is limited to real errors (pyproject [tool.ruff.lint]) because the code comes as is from the thesis.
