"""The attention network over entities (architectures/transformer_ppo.py), without Ray nor training."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from ray.rllib.core.columns import Columns

from maxalaar_reinforcement_learning.architectures import transformer_ppo
from maxalaar_reinforcement_learning.architectures.transformer_ppo import TransformerPPO
from maxalaar_reinforcement_learning.export.policy_export import export_policy, sample_observations

ACTION_SPACE = gym.spaces.Dict(
    {'jump': gym.spaces.Discrete(2), 'speed': gym.spaces.Box(-1.0, 1.0, (1,), np.float32)}
)


def observation_space(number_players: int) -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            'player': gym.spaces.Box(-np.inf, np.inf, (number_players, 5), np.float32),
            'player_mask': gym.spaces.MultiBinary(number_players),
            'ball': gym.spaces.Box(-np.inf, np.inf, (1, 3), np.float32),
            'ball_mask': gym.spaces.MultiBinary(1),
            'self': gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
        }
    )


def network(number_players: int = 3) -> TransformerPPO:
    torch.manual_seed(0)
    return TransformerPPO(
        observation_space=observation_space(number_players),
        action_space=ACTION_SPACE,
        model_config={'decision_token_key': 'self'},
    )


def outputs(module: TransformerPPO, observations: dict) -> torch.Tensor:
    batch = {Columns.OBS: {key: torch.from_numpy(value) for key, value in observations.items()}}
    with torch.no_grad():
        return torch.cat([module.forward_inference(batch)[Columns.ACTION_DIST_INPUTS],
                          module.compute_values(batch)[:, None]], dim=-1)


def observations_of(number_players: int = 3) -> dict:
    observations = sample_observations(observation_space(number_players), batch_size=16, seed=0)
    observations['player_mask'][:] = 1
    observations['ball_mask'][:] = 1
    return observations


def test_an_entity_counts_and_an_empty_slot_does_not():
    module, observations = network(), observations_of()
    reference = outputs(module, observations)
    changed = {**observations, 'player': observations['player'].copy()}
    changed['player'][:, 2] += 1.0
    assert not torch.allclose(outputs(module, changed), reference, atol=1e-5)

    masked = observations['player_mask'].copy()
    masked[:, 2] = 0
    torch.testing.assert_close(
        outputs(module, {**changed, 'player_mask': masked}), outputs(module, {**observations, 'player_mask': masked})
    )


def test_the_order_of_the_entities_does_not_count():
    module, observations = network(), observations_of()
    shuffled = {**observations, 'player': observations['player'][:, [2, 0, 1]].copy()}
    torch.testing.assert_close(outputs(module, shuffled), outputs(module, observations), atol=1e-5, rtol=1e-4)


def test_the_weights_go_on_with_more_slots():
    small, large = network(1), network(5)
    large.load_state_dict(small.state_dict())
    few = observations_of(1)
    many = observations_of(5)
    many.update({key: few[key] for key in ('self', 'ball', 'ball_mask')})
    many['player'][:, 0] = few['player'][:, 0]
    many['player_mask'][:, 1:] = 0
    torch.testing.assert_close(outputs(large, many), outputs(small, few), atol=1e-5, rtol=1e-4)


def test_every_weight_learns():
    module = network()
    batch = {Columns.OBS: {key: torch.from_numpy(value) for key, value in observations_of().items()}}
    loss = module.forward_train(batch)[Columns.ACTION_DIST_INPUTS].square().sum() + module.compute_values(batch).sum()
    loss.backward()
    assert not [name for name, weight in module.named_parameters() if weight.grad is None or not weight.grad.any()]


def test_the_values_of_a_large_batch_are_computed_by_chunks(monkeypatch):
    """The same values and gradients as in one pass."""
    module = network()
    batch = {Columns.OBS: {key: torch.from_numpy(value) for key, value in observations_of().items()}}  # 16 steps

    def values_and_gradients():
        module.zero_grad()
        values = module.compute_values(batch)
        values.square().sum().backward()
        return [values.detach(), *(weight.grad.clone() for weight in module.critic_encoder.parameters())]

    whole = values_and_gradients()
    monkeypatch.setattr(transformer_ppo, 'VALUES_CHUNK_SIZE', 5)
    for expected, obtained in zip(whole, values_and_gradients(), strict=True):
        torch.testing.assert_close(obtained, expected, atol=1e-5, rtol=1e-4)


def test_it_is_exported(tmp_path: Path):
    """The export checks itself that ncnn and ONNX play as PyTorch."""
    for package in ('onnxruntime', 'onnxscript', 'ncnn', 'pnnx'):
        pytest.importorskip(package)
    export_policy(network(), tmp_path, formats=('onnx', 'ncnn'))
    assert (tmp_path / 'policy.ncnn.param').is_file() and (tmp_path / 'policy.onnx').is_file()


def test_the_ncnn_file_takes_any_number_of_entities(tmp_path: Path):
    """One file: the number of entities of the observation space is not in the graph."""
    ncnn = pytest.importorskip('ncnn')
    pytest.importorskip('pnnx')
    export_policy(network(3), tmp_path, formats=('ncnn',))
    inputs = json.loads((tmp_path / 'policy.ncnn.json').read_text())['inputs']
    assert {entry['name'] for entry in inputs if entry.get('variable_size')} == {'player', 'player_mask', 'ball', 'ball_mask'}

    net = ncnn.Net()
    net.load_param(str(tmp_path / 'policy.ncnn.param'))
    net.load_model(str(tmp_path / 'policy.ncnn.bin'))
    for number_players in (1, 3, 9):
        module = network(number_players)
        module.load_state_dict(network(3).state_dict())
        observations = {key: value[:1] for key, value in observations_of(number_players).items()}
        extractor = net.create_extractor()
        for entry in inputs:
            extractor.input(entry['blob'], ncnn.Mat(observations[entry['name']][0].astype(np.float32)).clone())
        obtained = torch.from_numpy(np.array(extractor.extract('out0')[1]).reshape(-1))
        torch.testing.assert_close(obtained, outputs(module, observations)[0, :-1], atol=1e-3, rtol=1e-3)


def test_the_decision_token_is_required():
    with pytest.raises(ValueError, match='decision_token_key'):
        TransformerPPO(
            observation_space=observation_space(1), action_space=ACTION_SPACE, model_config={'decision_token_key': 'ball'}
        )
