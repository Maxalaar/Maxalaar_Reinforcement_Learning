"""The minibatches of PPO with several policies and one critic (critic_module.py).

RLlib's MiniBatchCyclicIterator gives each module minibatch_size rows and goes on until every module has seen its rows
num_epochs times: the policy with the fewest rows then starts again and again (a policy of one agent among fifty would
be learned from fifty times more than the other). Here a minibatch is a part of the whole batch:

    - as many minibatches as with one policy: num_epochs x the rows of all the policies / minibatch_size;
    - each policy sees its rows num_epochs times exactly, in equal parts over the minibatches;
    - the critic gets minibatch_size entries of its table (a group and time step each) in each of them: as many as with
      a policy holding the critic, whose minibatch refers to about one entry per row.

The rows are drawn again at each epoch.
"""

import math
from typing import Dict, Iterator

from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.framework import try_import_torch

from maxalaar_reinforcement_learning.group_critic.group_critic_table import select_rows

torch, _ = try_import_torch()


class ShuffledRows:
    """Rows 0 to ``number`` - 1, each once per epoch, in a new order at each epoch, without end."""

    def __init__(self, number: int):
        if number < 1:
            raise ValueError("a module without any row to learn from")
        self._number = number
        self._waiting = torch.randperm(number)

    def take(self, count: int) -> "torch.Tensor":
        while len(self._waiting) < count:
            self._waiting = torch.cat([self._waiting, torch.randperm(self._number)])
        taken, self._waiting = self._waiting[:count], self._waiting[count:]
        return taken


class SharedCriticMinibatches:
    def __init__(
        self,
        batch: MultiAgentBatch,
        *,
        critic: str,
        num_epochs: int,
        minibatch_size: int,
        num_total_minibatches: int = 0,
    ):
        """``num_total_minibatches``: given by RLlib with several learners, 0 otherwise."""
        self._batches: Dict[str, SampleBatch] = batch.policy_batches
        self._environment_steps = len(batch)
        self._critic = critic
        self._epochs = num_epochs
        self._critic_size = minibatch_size
        rows = sum(len(policy_batch) for name, policy_batch in self._batches.items() if name != critic)
        self.number_of_minibatches = num_total_minibatches or math.ceil(num_epochs * rows / minibatch_size)

    def _size(self, name: str, minibatch: int) -> int:
        """The rows of ``name`` in the minibatch number ``minibatch``: the parts add up to num_epochs epochs."""
        if name == self._critic:
            return min(self._critic_size, len(self._batches[name]))
        total = self._epochs * len(self._batches[name])
        size = (minibatch + 1) * total // self.number_of_minibatches - minibatch * total // self.number_of_minibatches
        return max(size, 1)  # never empty, with fewer rows than minibatches

    def __iter__(self) -> Iterator[MultiAgentBatch]:
        rows = {name: ShuffledRows(len(module_batch)) for name, module_batch in self._batches.items()}
        for minibatch in range(self.number_of_minibatches):
            yield MultiAgentBatch(
                {
                    name: _selected(module_batch, rows[name].take(self._size(name, minibatch)))
                    for name, module_batch in self._batches.items()
                },
                self._environment_steps,
            )


def _selected(batch: SampleBatch, rows: "torch.Tensor") -> SampleBatch:
    return SampleBatch({column: select_rows(values, rows) for column, values in batch.items()})
