"""A NaN or infinite gradient: one error per update, with the parameters' names, a count, and zeros in its place."""

import logging
from types import SimpleNamespace

import torch

from maxalaar_reinforcement_learning.training.invalid_gradients import INVALID_GRADIENTS_KEY, InvalidGradientsReported


class RLlibLearner:
    def postprocess_gradients_for_module(self, *, module_id, config, module_gradients_dict):
        return module_gradients_dict


class Learner(InvalidGradientsReported, RLlibLearner):
    def __init__(self):
        self.network = torch.nn.Linear(2, 1)
        self.module = {"policy": SimpleNamespace(unwrapped=lambda: self.network)}
        self._weights_seq_no = 1
        self.logged = []
        self.metrics = SimpleNamespace(log_value=lambda key, value, reduce: self.logged.append((key, value, reduce)))

    def process(self, weight, bias):
        gradients = {self.network.weight: torch.tensor([weight]), self.network.bias: torch.tensor([bias])}
        result = self.postprocess_gradients_for_module(module_id="policy", config=None, module_gradients_dict=gradients)
        return result[self.network.weight].tolist(), result[self.network.bias].tolist()


def test_a_finite_gradient_is_left_as_it_is_without_a_message(caplog):
    learner = Learner()
    assert learner.process([1.0, 2.0], 3.0) == ([[1.0, 2.0]], [3.0])
    assert learner.logged == [(("policy", INVALID_GRADIENTS_KEY), 0, "sum")]
    assert not caplog.records


def test_an_invalid_gradient_is_an_error_once_per_update_and_counted_each_time(caplog):
    learner = Learner()
    assert learner.process([float("nan"), 2.0], 3.0) == ([[0.0, 2.0]], [3.0])
    learner.process([float("inf"), 2.0], 3.0)
    assert [value for _, value, _ in learner.logged] == [1, 1]
    assert [record.levelno for record in caplog.records] == [logging.ERROR]
    assert "weight" in caplog.text and "bias" not in caplog.text
    learner._weights_seq_no = 2
    learner.process([1.0, 2.0], float("-inf"))
    assert len(caplog.records) == 2 and "bias" in caplog.records[1].getMessage()
