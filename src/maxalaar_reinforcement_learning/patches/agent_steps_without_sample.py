"""Ray RLlib patch: an agent with no step in a sample counts 0 agent steps, not NaN.

MultiAgentEnvRunner logs the agent steps of each agent under (num_agent_steps_sampled, agent_id), reduced with a sum at
every get_metrics(). An agent seen in an earlier sample and with no step in this one (a unit that died in an episode
still running, with terminate_dead_agents) keeps its key, and the sum of no value is NaN (SeriesStats.reduce).
synchronous_parallel_sample then adds int() of every agent's count, when the batch is counted in agent steps
(count_steps_by "agent_steps"): "ValueError: cannot convert float NaN to integer" kills the trial.

It happens as soon as an episode spans two samples of an env runner and an agent ends before the second: in
Beyond_All_Reason_Reinforcement_Learning's large arena (2026-12-15), ~225 decisions per game, ~24 per env runner and
iteration. In its arena (~36 decisions per game, ~72 per env runner and iteration) each sample starts new episodes
where every agent acts, so it never happened in 6820 iterations.

The patch drops, from the metrics get_metrics() returns, the agent and module step counts that are NaN: such an entry
stands for no step, and the counts of the agents that did act are unchanged. Installed by an import hook (as
torch_learner_optimizer_state_restore), in every process.
"""

import importlib.abc
import importlib.util
import math
import sys

_TARGET_MODULE_NAME = 'ray.rllib.env.multi_agent_env_runner'
_PATCH_MARKER = '_agent_steps_without_sample_patched'


def _is_nan(stat) -> bool:
    try:
        return math.isnan(float(stat))
    except (TypeError, ValueError):
        return False


def drop_counts_without_step(metrics: dict) -> dict:
    """Removes the NaN entries of the per-agent and per-module step counts of a reduced metrics dict, in place."""
    from ray.rllib.utils.metrics import NUM_AGENT_STEPS_SAMPLED, NUM_MODULE_STEPS_SAMPLED

    for key in (NUM_AGENT_STEPS_SAMPLED, NUM_MODULE_STEPS_SAMPLED):
        counts = metrics.get(key)
        if isinstance(counts, dict):
            for identifier in [identifier for identifier, stat in counts.items() if _is_nan(stat)]:
                del counts[identifier]
    return metrics


def _patch_multi_agent_env_runner_module(module) -> None:
    runner_class = module.MultiAgentEnvRunner
    if getattr(runner_class, _PATCH_MARKER, False):
        return

    original_get_metrics = runner_class.get_metrics

    def _patched_get_metrics(self):
        return drop_counts_without_step(original_get_metrics(self))

    runner_class.get_metrics = _patched_get_metrics
    setattr(runner_class, _PATCH_MARKER, True)


class _PatchedLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader):
        self._wrapped_loader = wrapped_loader

    def create_module(self, spec):
        return self._wrapped_loader.create_module(spec)

    def exec_module(self, module) -> None:
        self._wrapped_loader.exec_module(module)
        _patch_multi_agent_env_runner_module(module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET_MODULE_NAME:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchedLoader(spec.loader)
        return spec


def install() -> None:
    if any(isinstance(finder, _PatchFinder) for finder in sys.meta_path):
        return
    if _TARGET_MODULE_NAME in sys.modules:
        _patch_multi_agent_env_runner_module(sys.modules[_TARGET_MODULE_NAME])
        return
    sys.meta_path.insert(0, _PatchFinder())
