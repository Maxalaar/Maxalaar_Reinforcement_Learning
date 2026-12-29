# Maxalaar Reinforcement Learning

A thin layer over [Ray RLlib](https://docs.ray.io/en/latest/rllib/): experiment configurations in Python,
training and resuming, watching and filming trained agents, exporting them (ONNX, ncnn), and a set of
environments. It is the reinforcement learning part of the thesis repository `Clustering_Agent_Latent_Space`,
moved out on its own; the thesis analyses (clustering, surrogate policies, latent space, semantic analysis)
stay there.

## Installation

```bash
conda create -n Maxalaar_Reinforcement_Learning python=3.13
conda activate Maxalaar_Reinforcement_Learning
pip install -e ".[development,export]"     # add environment extras as needed, see below
python scripts/install_ray_patch.py         # once per environment, see "Ray patch"
```

On NixOS, OpenCV (imported by Ray) needs `libgthread`, which pip packages cannot find on their own:
`conda install -n Maxalaar_Reinforcement_Learning glib` provides it.

Two environments only: CartPole (the tests) and Atari (the `atari` extra, `pip install -e ".[atari]"`). The thesis's
others (LunarLander, VizDoom, Rocket League, Slime Volley...) stay in its archive, Clustering_Agent_Latent_Space; an
environment of another package is named by its class path ("package.module.Class"). Environments are registered by
name in `environments/register_environments.py` and imported only when used,
so a missing optional dependency only affects its own environment.

## Usage

Scripts are run from the project root; results go to `experiments/<machine>/<experimentation_name>/`
(the machine: its host name in lower case), one folder per family of trainings, then one per run holding everything
made from it:

```
experiments/<machine>/<experimentation_name>/
└── <training_name>/        'base' by default: a family of trainings
    └── version_N/          a new one at each train.py: a run, a small variation of the family
        ├── training/       Tune's experiment folder: configurations, trials, checkpoints
        └── videos/         record_videos.py
```

The scripts that look at a trained agent use the configuration's `training_version` (None: the last version) unless
given `--reinforcement_learning_path` (a `<training_name>/version_N/training` folder, or a training of the older layout
`reinforcement_learning/base/version_N`).

```bash
python scripts/train.py --experimentation_configuration_file configurations/cart_pole/cart_pole.py
python scripts/continue_training.py --experimentation_configuration_file configurations/cart_pole/cart_pole.py
python scripts/display_episodes.py --experimentation_configuration_file ...
python scripts/record_videos.py --experimentation_configuration_file ...
python scripts/export_policies.py experiments/<machine>/cart_pole --formats onnx ncnn   # beside each checkpoint
python scripts/monitoring.py                       # every training and this machine's resources on one page here
python scripts/synchronize.py                      # Hugging Face and Weights & Biases every 10 minutes, see below
```

`synchronize.py` runs every `--period_seconds` (600; `--once`: one time; `--dry_run` shows what would move):
- it shares the results of `experiments/` between machines through a private Hugging Face dataset repository
  (`<account>/<project folder>_experiments` by default, `--repository` otherwise): curves, parameters, failures,
  exported policies and evaluations, not the rest of the checkpoints. The repository has the layout of
  `experiments/`, one folder per machine: a machine sends its own and receives the others';
- it sends the curves of this machine's trainings to the Weights & Biases project named like the project folder
  (`--project` otherwise), the same as `monitoring.py`'s: each machine sends its own.
It needs `pip install -e ".[synchronization]"`, `hf auth login` and `wandb login`.

A configuration file defines an `ExperimentationConfiguration` in a variable named like the file
(`configurations/cart_pole/cart_pole.py` defines `cart_pole`). Weights & Biases logging needs
`./secrets/wandb_api_key.txt`.

## Layout

```
src/maxalaar_reinforcement_learning/
├── configuration/     ExperimentationConfiguration, ReinforcementLearningConfiguration, display and video settings
├── training/          building the RLlib algorithm configuration; learning from a share of the agents only
                       (configuration.learning_agent_share)
├── architectures/     RLModules: dense, CNN, LSTM, transformer (PPO, APPO, DQN)
├── connectors/        connectors logging observations and actions
├── callbacks/         memory usage callback
├── checkpoints/       finding the best checkpoint, reading its configuration
├── group_critic/      a critic per group of agents, for one policy or several (configuration.group_critic,
                       configuration.group_critic_architecture)
├── league/            self-play against earlier checkpoints of the policy (configuration.league)
├── evaluation/        a self-play against the policy it started from (configuration.evaluation_function)
├── export/            exported policies: ONNX and ncnn, beside each checkpoint
├── patches/           Ray fixes (see below)
├── environments/      registry, wrappers, one folder per environment
├── neural_network/    building blocks and network visualizer
├── synchronization/   experiments/ shared between machines (Hugging Face)
└── utilities/         Ray initialisation, versions of runs, saving
scripts/               the programs above
configurations/        experiments: cart_pole
cluster/criann/        CRIANN submission scripts (not yet run from this project, see its README)
tests/                 end-to-end checks on CartPole (they start Ray and train, about a minute)
```

## Ray patch

Resuming a training from a checkpoint could crash with
`ValueError: beta1 as a Tensor is not supported for capturable=False and foreach=True`: RLlib restores Adam's
scalar hyperparameters as tensors. `patches/torch_learner_optimizer_state_restore.py` fixes the faulty method in
memory, in every process. `scripts/install_ray_patch.py` writes a `.pth` file in site-packages so that Python
installs the fix at startup, Ray workers included. It replaces the `sitecustomize.py` of the thesis repository:
conda's Python 3.13 ships its own `sitecustomize.py`, which hid that one. `tests/test_training.py` checks that a
restored training runs on the GPU. After a Ray upgrade, run the tests: if RLlib renames
`TorchLearner._set_optimizer_state`, the patch stops applying.

The same `.pth` file installs `patches/agent_steps_without_sample.py` (an agent without step in a sample counts 0, not
NaN) and `patches/ongoing_episode_chunks.py` (with `truncate_episodes`, an env runner keeps the lengths and returns of a
running episode's past chunks, not their observations: long episodes filled the memory; `prev_episode_chunks` in
`on_episode_end` are these summaries), and `patches/env_runner_restart.py` (an env runner killed, for the
memory for example, is really restarted: Ray had deleted its environment creator, when larger than ~100 kB).

## Known issue

After a restore, an agent using `DensePPO` and evaluated on the local environment runner
(`evaluation_num_environment_runners = 0`) gets its inputs on the GPU and its weights on the CPU, and the
evaluation crashes. It already happens in the thesis repository with Ray 2.48. With at least one evaluation
runner it works. `tests/test_training.py` keeps an expected-failure test that will report when it is fixed.

## Development

```bash
pytest                     # tests
ruff check . && ruff format --check .
```
