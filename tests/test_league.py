"""The league (league/): its checkpoints and results; then trainings of a small game of two teams, the checkpoints'
agents hidden from RLlib."""

import json
import multiprocessing
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import ray
import ray.cloudpickle
import torch
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.tune.registry import ENV_CREATOR, _global_registry, register_env

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.configuration.league_configuration import LeagueConfiguration
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    GROUP_INFORMATION_KEY,
    TIME_INFORMATION_KEY,
)
from maxalaar_reinforcement_learning.league.league import MINIMUM_GAMES, UNIFORM_SHARE, League
from maxalaar_reinforcement_learning.league.league_environment import LeagueEnvironment, checkpoint_weights, policy_weights
from maxalaar_reinforcement_learning.evaluation.play_against_initial_policy import play_against_initial_policy
from maxalaar_reinforcement_learning.monitoring.curves import common_curves
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import build_algorithm_configuration
from maxalaar_reinforcement_learning.training.run_training import (
    create_training_version,
    start_training,
)
from maxalaar_reinforcement_learning.utilities.initialize_ray import initialize_ray

WEIGHTS = {"layer.weight": np.ones((2, 2), np.float32)}


# ── The folder ────────────────────────────────────────────────────────────────


def league_with(directory: Path, rates: dict[str, float], games: int = MINIMUM_GAMES) -> League:
    league = League(directory)
    for name, rate in rates.items():
        league.add(name, WEIGHTS)
        league.record([(name, 1.0)] * round(games * rate) + [(name, 0.0)] * (games - round(games * rate)))
    return league


def test_the_most_beaten_checkpoints_are_removed_with_their_weights(tmp_path: Path):
    league = league_with(tmp_path, {"easy": 0.9, "hard": 0.2, "medium": 0.6})
    league.add("new", WEIGHTS)  # not measured: kept
    league.remove_beaten(2)
    assert [checkpoint.name for checkpoint in League(tmp_path).checkpoints] == ["hard", "new"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["hard.npz", "league.json", "new.npz"]
    assert league.hardest().name == league.easiest().name == "hard"


def test_the_hardest_and_the_easiest(tmp_path: Path):
    league = league_with(tmp_path, {"easy": 0.9, "hard": 0.2, "medium": 0.6}, games=50)
    assert (league.hardest().name, league.easiest().name) == ("hard", "easy")
    assert league.hardest().victory_rate == pytest.approx(11 / 52)
    assert league.easiest().victory_rate == pytest.approx(46 / 52)


def test_every_game_is_kept(tmp_path: Path):
    league = league_with(tmp_path, {"a": 1.0})
    league.record([("a", 1.0), ("removed", 0.0)], iteration=3)
    league.record([("a", 0.5)], iteration=4)
    assert (tmp_path / "games.csv").read_text().split() == [
        "iteration,checkpoint,result", "3,a,1", "3,removed,0", "4,a,0.5"
    ]


def test_a_checkpoint_without_enough_games_is_neither_removed_nor_the_hardest(tmp_path: Path):
    league = league_with(tmp_path, {"a": 0.0, "b": 1.0}, games=MINIMUM_GAMES - 1)
    league.remove_beaten(1)
    assert len(league.checkpoints) == 2
    assert league.hardest() is None


def test_the_checkpoints_that_beat_the_policy_are_drawn_the_most(tmp_path: Path):
    league = league_with(tmp_path, {"easy": 1.0, "hard": 0.0})
    easy, hard = league.probabilities()
    assert easy + hard == pytest.approx(1.0)
    assert hard > 0.9 and easy >= UNIFORM_SHARE / 2  # still checked
    name, weights = league.draw(np.random.default_rng(0))
    assert np.array_equal(weights["layer.weight"], WEIGHTS["layer.weight"])


def test_an_empty_league_gives_no_checkpoint(tmp_path: Path):
    assert League(tmp_path / "none").draw(np.random.default_rng(0)) is None


def test_a_checkpoint_holds_the_weights_of_every_policy(tmp_path: Path):
    other = {"layer.weight": np.zeros((2, 2), np.float32)}
    League(tmp_path).add("checkpoint", checkpoint_weights({"policy": WEIGHTS, "other": other}))
    _, weights = League(tmp_path).draw(np.random.default_rng(0))
    assert np.array_equal(policy_weights(weights, "policy")["layer.weight"], WEIGHTS["layer.weight"])
    assert np.array_equal(policy_weights(weights, "other")["layer.weight"], other["layer.weight"])
    with pytest.raises(ValueError, match="no policy"):
        policy_weights(weights, "third")
    assert policy_weights(WEIGHTS, "any") is WEIGHTS  # made before: its only policy's


# ── A game ────────────────────────────────────────────────────────────────────


class ScriptedOpponent:
    """In place of CheckpointOpponent: action 1 always."""

    def set_weights(self, weights):
        self.weights = weights

    def actions(self, observations, infos):
        return {agent: 1 for agent in observations}


def league_environment(directory: Path, self_play_share: float) -> LeagueEnvironment:
    return LeagueEnvironment(TwoTeams(), directory, self_play_share, lambda environment: ScriptedOpponent())


def play(environment: LeagueEnvironment, action: int) -> set:
    """One game; the agents seen."""
    observations, infos = environment.reset()
    seen = set(observations)
    over = False
    while not over:
        assert set(observations) == set(infos) == set(environment.agents) == seen
        observations, rewards, terminations, truncations, infos = environment.step(dict.fromkeys(observations, action))
        assert set(rewards) == seen
        over = terminations["__all__"]
    return seen


def test_the_agents_of_the_checkpoint_are_never_seen(tmp_path: Path):
    League(tmp_path).add("checkpoint", WEIGHTS)
    environment = league_environment(tmp_path, self_play_share=0.0)
    seen = set()
    for _ in range(20):
        agents = play(environment, action=0)
        assert agents in ({"a1", "a2"}, {"b1", "b2"})  # a group is played whole by one side
        assert environment.league_outcome == ("checkpoint", 0.0)
        seen |= agents
    assert seen == {"a1", "a2", "b1", "b2"}  # each side in turn
    play(environment, action=1)
    assert environment.league_outcome == ("checkpoint", 0.5)


def test_the_agents_that_appear_during_a_game_play_for_their_side(tmp_path: Path):
    class Growing(TwoTeams):
        """One more agent on each side at the fifth step."""

        def reset(self, *, seed=None, options=None):
            self.agents = ["a1", "a2", "b1", "b2"]
            return super().reset()

        def step(self, actions):
            step = super().step(actions)
            if self.time != 5:
                return step
            self.agents = [*self.agents, "a3", "b3"]
            observations, infos = self._state()
            return observations, *step[1:4], infos

    League(tmp_path).add("checkpoint", WEIGHTS)
    environment = LeagueEnvironment(Growing(), tmp_path, 0.0, lambda environment: ScriptedOpponent())
    for _ in range(10):
        observations, _ = environment.reset()
        side = {agent[0] for agent in observations}
        assert len(side) == 1
        over = False
        while not over:
            # Growing checks that the checkpoint plays the new agent of its side.
            observations, _, terminations, _, _ = environment.step(dict.fromkeys(observations, 0))
            assert {agent[0] for agent in observations} == side == {agent[0] for agent in environment.agents}
            over = terminations["__all__"]
        assert len(observations) == 3
        assert environment.league_outcome == ("checkpoint", 0.0)


def test_the_share_of_self_play_is_respected(tmp_path: Path):
    League(tmp_path).add("checkpoint", WEIGHTS)
    for share in (0.0, 0.3, 1.0):
        environment = league_environment(tmp_path, share)
        self_play = np.mean([len(play(environment, action=0)) == 4 for _ in range(400)])
        assert self_play == pytest.approx(share, abs=0.0 if share in (0.0, 1.0) else 0.1)


def test_an_empty_league_is_self_play(tmp_path: Path):
    environment = league_environment(tmp_path, self_play_share=0.0)
    assert len(play(environment, action=0)) == 4
    assert environment.league_outcome is None


def test_a_wrong_share_of_self_play_is_refused():
    with pytest.raises(ValueError, match="self_play_share"):
        LeagueConfiguration(self_play_share=50)


def test_a_single_result_in_an_iteration_is_recorded(tmp_path: Path):
    """RLlib's compiled results give the item instead of a list of one."""
    from types import SimpleNamespace

    from maxalaar_reinforcement_learning.league.league_callback import LeagueCallback

    League(tmp_path).add("checkpoint", WEIGHTS)
    options = {"directory": str(tmp_path), "policy": "policy", "checkpoint_frequency": 10, "number_checkpoints_to_keep": 3}
    algorithm = SimpleNamespace(config=SimpleNamespace(learner_config_dict={"league": options}))
    result = {"training_iteration": 1, "env_runners": {"league": {"outcomes": ("checkpoint", 1.0)}}}
    LeagueCallback().on_train_result(algorithm=algorithm, result=result)
    assert League(tmp_path).checkpoints[0].outcomes == [1.0]
    assert "league" not in result["env_runners"]


# ── Trainings ─────────────────────────────────────────────────────────────────


class TwoTeams(MultiAgentEnv):
    """Two teams of two, ten steps; the team whose agents chose action 1 the most wins (+1, -1, 0 for a draw)."""

    def __init__(self, configuration=None):
        super().__init__()
        self.possible_agents = self.agents = ["a1", "a2", "b1", "b2"]
        self.observation_spaces = {agent: gym.spaces.Box(0.0, 1.0, (1,), np.float32) for agent in self.agents}
        self.action_spaces = {agent: gym.spaces.Discrete(2) for agent in self.agents}

    def _state(self):
        observations = {agent: np.array([self.time / 10], np.float32) for agent in self.agents}
        infos = {agent: {GROUP_INFORMATION_KEY: agent[0], TIME_INFORMATION_KEY: self.time} for agent in self.agents}
        return observations, infos

    def reset(self, *, seed=None, options=None):
        self.time, self.score = 0, {"a": 0, "b": 0}
        self.always_a_draw = (options or {}).get("always_a_draw", False)
        return self._state()

    def step(self, actions):
        assert set(actions) == set(self.agents)  # the checkpoint's agents act too
        self.time += 1
        for agent, action in actions.items():
            self.score[agent[0]] += int(action)
        over = self.time == 10
        difference = np.sign(self.score["a"] - self.score["b"]) if over and not self.always_a_draw else 0
        rewards = {agent: float(difference if agent[0] == "a" else -difference) for agent in self.agents}
        observations, infos = self._state()
        return observations, rewards, {"__all__": over}, {"__all__": False}, infos


def two_teams_configuration(directory: Path, algorithm_name: str, group_critic: bool) -> ExperimentationConfiguration:
    from maxalaar_reinforcement_learning.architectures.dense_ppo import DensePPO

    configuration = ExperimentationConfiguration(experimentation_name="league_test", environment_name="TwoTeams")
    configuration.experimentation_storage_path = directory
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.algorithm_name = algorithm_name
    if algorithm_name == "PPO":
        reinforcement_learning.architecture = DensePPO
        reinforcement_learning.architecture_configuration = {"configuration_hidden_layers": [16]}
        reinforcement_learning.minibatch_size = 100
        reinforcement_learning.number_epochs = 4
    reinforcement_learning.group_critic = group_critic
    reinforcement_learning.is_multi_agents = True
    reinforcement_learning.policies = {"policy"}
    reinforcement_learning.policy_mapping_function = lambda agent_id, episode, **kwargs: "policy"
    reinforcement_learning.count_steps_by = "agent_steps"
    # Not a multiple of the game's length: games are cut by the samples.
    reinforcement_learning.train_batch_size = 1400
    reinforcement_learning.batch_mode = "truncate_episodes"
    reinforcement_learning.learning_rate = 0.003
    reinforcement_learning.number_environment_runners = 2
    reinforcement_learning.number_environment_per_environment_runners = 2
    reinforcement_learning.number_learners = 0
    reinforcement_learning.evaluation_interval = None
    reinforcement_learning.checkpoint_frequency = 2
    reinforcement_learning.checkpoint_score_attribute = None
    reinforcement_learning.league = LeagueConfiguration(self_play_share=0.5, checkpoint_frequency=2, number_checkpoints_to_keep=3)
    return configuration


@pytest.fixture
def two_teams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The environment is defined here, not under a class path the workers could import.
    module = "maxalaar_reinforcement_learning.training.build_algorithm_configuration"
    monkeypatch.setattr(f"{module}.environment_creator", lambda name: lambda configuration: TwoTeams(configuration))
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield tmp_path
    ray.shutdown()
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


@pytest.mark.parametrize(
    "algorithm_name, group_critic", [("PPO", False), ("PPO", True), ("APPO", False)], ids=["ppo", "group_critic", "appo"]
)
def test_the_learner_only_sees_the_policy(two_teams: Path, algorithm_name: str, group_critic: bool):
    configuration = two_teams_configuration(two_teams, algorithm_name, group_critic)
    # None removed: the weights of every checkpoint can be compared.
    configuration.reinforcement_learning_configuration.league.number_checkpoints_to_keep = 100
    initialize_ray(configuration)
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    algorithm = algorithm_configuration.build_algo()
    try:
        for _ in range(8):
            result = algorithm.train()
        runners = algorithm.env_runner_group
        # The checkpoints play with their own weights, whatever the policy became since.
        files = (two_teams / "version_0" / "league").glob("*.npz")
        checkpoints = [policy_weights(dict(np.load(path)), "policy") for path in files]
        opponents = runners.foreach_env_runner(
            lambda runner: [
                environment.unwrapped._opponent._module["policy"].get_state()
                for environment in runner.env.envs
                if environment.unwrapped._opponent is not None
            ],
            local_env_runner=False,
        )
        states = [state for runner in opponents for state in runner]
        assert states
        for state in states:
            assert any(all(np.array_equal(state[key], saved[key]) for key in saved) for saved in checkpoints)
        # RLlib knows the policy alone.
        modules = runners.foreach_env_runner(lambda runner: list(runner.module.keys()), local_env_runner=False)
        assert modules == [["policy"], ["policy"]]
        assert set(algorithm.learner_group.get_state()["learner"]["rl_module"]) == {"policy"}
        assert set(result["learners"]) == {"policy", "__all_modules__"}
        returned = runners.foreach_env_runner(lambda runner: runner.sample(), local_env_runner=False)
        episodes = [episode for sample in returned for episode in sample]
        assert {len(episode.agent_episodes) for episode in episodes} == {2, 4}  # against a checkpoint, and self-play
        # The batch is full of the policy's steps: those of the checkpoints are not counted.
        if algorithm_name == "PPO":
            for sample in returned:
                steps = sum(episode.agent_steps() for episode in sample)
                assert 700 <= steps < 700 + 2 * 4
        assert runners.num_healthy_remote_workers() == 2
        league = League(two_teams / "version_0" / "league")
        assert sum(len(checkpoint.outcomes) for checkpoint in league.checkpoints) > 0
        assert "league" not in result["env_runners"]
        assert result["league"]["number_checkpoints"] == len(league.checkpoints)
    finally:
        algorithm.stop()


@pytest.mark.parametrize("export", [True, False])
def test_the_checkpoints_are_exported_when_asked(two_teams: Path, export: bool):
    onnxruntime = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=True)
    configuration.reinforcement_learning_configuration.export_policies_at_checkpoint = export
    initialize_ray(configuration)
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    algorithm = algorithm_configuration.build_algo()
    directory = two_teams / "version_0" / "league"
    try:
        algorithm.train()
        for process in multiprocessing.active_children():
            process.join(120)
        exported = directory / "iteration_000001" / "policies" / "policy"
        assert exported.exists() == export
        if not export:
            return
        assert json.loads((exported / "policy.json").read_text())["training_iteration"] == 1
        # The same actions as the league's weights.
        module = algorithm.config.get_multi_rl_module_spec(spaces=algorithm.spaces, inference_only=True).build()["policy"].cpu()
        module.set_state(policy_weights(dict(np.load(directory / "iteration_000001.npz")), "policy"))
        observations = np.linspace(0, 1, 11, dtype=np.float32)[:, None]
        with torch.no_grad():
            logits = module.forward_inference({"obs": torch.from_numpy(observations)})["action_dist_inputs"]
        session = onnxruntime.InferenceSession(str(exported / "policy.onnx"))
        (actions,) = session.run(None, {session.get_inputs()[0].name: observations})
        assert np.array_equal(actions, logits.argmax(-1).numpy())
        # Removed from the league, still playable.
        league = League(directory)
        league.record([("iteration_000001", 1.0)] * MINIMUM_GAMES)
        league.add("other", WEIGHTS)
        league.remove_beaten(1)
        assert not (directory / "iteration_000001.npz").exists() and (exported / "policy.onnx").exists()
    finally:
        algorithm.stop()


def test_the_evaluation_plays_without_the_league(two_teams: Path):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=False)
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    algorithm_configuration.validate()
    create = _global_registry.get(ENV_CREATOR, "TwoTeams")
    evaluation = algorithm_configuration.get_evaluation_config_object()
    assert isinstance(create(algorithm_configuration.env_config), LeagueEnvironment)
    assert type(create(evaluation.env_config)).__name__ == "TwoTeams"


@pytest.mark.parametrize("with_league, reset_options", [(True, None), (False, None), (True, {"always_a_draw": True})])
def test_the_evaluation_plays_against_the_initial_policy(two_teams: Path, with_league: bool, reset_options):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=True)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.evaluation_function = play_against_initial_policy
    reinforcement_learning.evaluation_interval = 4
    reinforcement_learning.evaluation_duration = 31  # not a multiple of the runners
    reinforcement_learning.evaluation_reset_options = reset_options
    if not with_league:
        reinforcement_learning.league = None
    initialize_ray(configuration)
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    if not with_league:
        register_env("TwoTeams", lambda env_config: TwoTeams(env_config))  # the league registers it otherwise
    algorithm = algorithm_configuration.build_algo()
    file = two_teams / "version_0" / "initial_policy.npz"
    try:
        initial = policy_weights(dict(np.load(file)), "policy")
        learnt = algorithm.learner_group.get_state(inference_only=True)["learner"]["rl_module"]["policy"]
        assert all(np.array_equal(initial[name], learnt[name]) for name in initial)
        against_itself = algorithm.evaluate()["env_runners"]  # without exploration, the same on both sides: draws
        assert against_itself["games_against_initial_policy"] == 31
        assert against_itself["reward_against_initial_policy"] == 0.0
        assert against_itself["draw_rate_against_initial_policy"] == 1.0
        for iteration in range(1, 9):
            result = algorithm.train()
            assert np.isnan(result["evaluation"]["env_runners"]["reward_against_initial_policy"]) == (iteration % 4 != 0)
            # The training goes on with whole batches after the games.
            assert result["env_runners"]["num_module_steps_sampled"]["policy"] >= 1400
        evaluation = result["evaluation"]["env_runners"]
        assert common_curves(result)["environment/reward_against_initial_policy"] == evaluation["reward_against_initial_policy"]
        rates = [evaluation[f"{kind}_rate_against_initial_policy"] for kind in ("victory", "draw", "defeat")]
        assert sum(rates) == pytest.approx(1.0)
        assert evaluation["reward_against_initial_policy"] == pytest.approx(rates[0] - rates[2])
        # Action 1 always wins: an untrained policy is beaten, or already plays it.
        assert rates[2] == 0.0
        if reset_options is not None:  # given to the games of the evaluation, not to those of the training
            assert rates[1] == 1.0
        assert all(np.array_equal(value, np.load(file)[f"policy/{name}"]) for name, value in initial.items())
        assert algorithm.env_runner_group.num_healthy_remote_workers() == 2
    finally:
        algorithm.stop()


class FailsOnceAtTheSeventhIteration(DefaultCallbacks):
    def on_train_result(self, *, algorithm, result, **kwargs):
        marker = Path(os.environ["FAILURE_MARKER"])
        if result["training_iteration"] == 7 and not marker.exists():
            marker.touch()
            raise RuntimeError("the failure of the test")


def test_a_training_resumed_after_a_failure_keeps_its_league(two_teams: Path):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=True)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.stopping_criterion = {"training_iteration": 12}
    reinforcement_learning.maximum_trial_failures = 1
    reinforcement_learning.callback = FailsOnceAtTheSeventhIteration  # beside the league's
    configuration.ray_environment_variables = {"FAILURE_MARKER": str(two_teams / "failed")}
    initialize_ray(configuration)
    version = create_training_version(configuration)
    outcome = start_training(configuration, version)
    assert (two_teams / "failed").exists(), "the trial did not fail"
    assert outcome.error is None
    assert outcome.last_result["training_iteration"] == 12
    league = League(version / "league")
    names = [checkpoint.name for checkpoint in league.checkpoints]
    assert len(set(names)) == len(names) and "iteration_000012" in names
    assert sorted(path.stem for path in (version / "league").glob("*.npz")) == sorted(names)
    assert outcome.last_result["league/number_checkpoints"] == len(names)
    # The checkpoint holds the policy alone.
    saved = outcome.last_checkpoint_path / "learner_group" / "learner" / "rl_module"
    assert [path.name for path in saved.iterdir() if path.is_dir()] == ["policy"]


def test_the_first_iterations_can_train_the_critic_only(two_teams: Path):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=True)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    reinforcement_learning.number_critic_only_iterations = 2
    initialize_ray(configuration)

    def weights(algorithm) -> dict[str, np.ndarray]:
        state = algorithm.learner_group.get_state()["learner"]["rl_module"]["policy"]
        return {name: np.array(value) for name, value in state.items()}

    def changed(before: dict, after: dict) -> set[bool]:
        """Whether the policy's weights changed, and the critic's: {(critic, changed)}."""
        return {("critic" in name, not np.array_equal(before[name], after[name])) for name in before}

    frozen, learnt = {(False, False), (True, True)}, {(False, True), (True, True)}
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    algorithm = algorithm_configuration.build_algo()
    coefficient = "curr_kl_coeff"
    try:
        start = weights(algorithm)
        result = algorithm.train()
        first = weights(algorithm)
        assert changed(start, first) == frozen
        assert coefficient not in result["learners"]["policy"]  # not halved by a KL of 0
        checkpoint = str(algorithm.save_to_path(two_teams / "saved"))
    finally:
        algorithm.stop()

    # A resumed training goes on where it was: one iteration of the critic only is left.
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    algorithm = algorithm_configuration.build_algo()
    try:
        algorithm.restore_from_path(checkpoint)
        assert not any(change for _, change in changed(first, weights(algorithm)))
        algorithm.train()
        second = weights(algorithm)
        assert changed(first, second) == frozen
        result = algorithm.train()
        assert changed(second, weights(algorithm)) == learnt
        assert coefficient in result["learners"]["policy"]
    finally:
        algorithm.stop()


def test_critic_only_iterations_need_ppo_with_a_group_critic(two_teams: Path):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=False)
    configuration.reinforcement_learning_configuration.number_critic_only_iterations = 2
    with pytest.raises(ValueError, match="group_critic"):
        build_algorithm_configuration(configuration, two_teams / "version_0")
