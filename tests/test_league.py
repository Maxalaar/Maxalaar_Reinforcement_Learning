"""The league (league/): its checkpoints and results; then trainings of a small game of two teams, the checkpoints'
agents hidden from RLlib."""

import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import ray
import ray.cloudpickle
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.tune.registry import ENV_CREATOR, _global_registry

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.configuration.league_configuration import LeagueConfiguration
from maxalaar_reinforcement_learning.group_critic.group_critic_table import (
    GROUP_INFORMATION_KEY,
    TIME_INFORMATION_KEY,
)
from maxalaar_reinforcement_learning.league.league import MINIMUM_GAMES, UNIFORM_SHARE, League
from maxalaar_reinforcement_learning.league.league_environment import LeagueEnvironment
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
    assert league.hardest().name == "hard"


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
        return self._state()

    def step(self, actions):
        assert set(actions) == set(self.agents)  # the checkpoint's agents act too
        self.time += 1
        for agent, action in actions.items():
            self.score[agent[0]] += int(action)
        over = self.time == 10
        difference = np.sign(self.score["a"] - self.score["b"]) if over else 0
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
        checkpoints = [dict(np.load(path)) for path in (two_teams / "version_0" / "league").glob("*.npz")]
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


def test_the_evaluation_plays_without_the_league(two_teams: Path):
    configuration = two_teams_configuration(two_teams, "PPO", group_critic=False)
    _, algorithm_configuration = build_algorithm_configuration(configuration, two_teams / "version_0")
    algorithm_configuration.validate()
    create = _global_registry.get(ENV_CREATOR, "TwoTeams")
    evaluation = algorithm_configuration.get_evaluation_config_object()
    assert isinstance(create(algorithm_configuration.env_config), LeagueEnvironment)
    assert type(create(evaluation.env_config)).__name__ == "TwoTeams"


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
