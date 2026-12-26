"""Ray RLlib patch: of an episode still running, an env runner keeps the lengths and returns of its past chunks, not
their data.

With batch_mode "truncate_episodes", MultiAgentEnvRunner cuts the running episodes at each sample, returns the chunks to
the learner and keeps each of them in _ongoing_episodes_for_metrics until its episode ends, with every observation, only
to add up lengths, returns and durations in get_metrics(). A long episode of many agents is then whole in memory: in
Beyond_All_Reason_Reinforcement_Learning (2026-12-24, games of 20 to 30 minutes, up to 100 units per side), the
runners reached 2.5 to 5.5 GB each, 18 of them filled a machine of 188 GB in 3 hours.

The patch replaces, at the end of each sample, the kept chunks by their ChunkSummary: the same metrics. The chunks
returned to the learner are untouched. The callbacks' prev_episode_chunks (on_episode_end) are these summaries: no
observation, action nor info in them. Installed by an import hook (as agent_steps_without_sample), in every process.
"""

import importlib.abc
import importlib.util
import sys

_TARGET_MODULE_NAME = 'ray.rllib.env.multi_agent_env_runner'
_PATCH_MARKER = '_ongoing_episode_chunks_patched'


class AgentChunkSummary:
    """What get_metrics() reads of an agent's part of a chunk (SingleAgentEpisode)."""

    __slots__ = ('agent_id', 'module_id', '_length', '_return')

    def __init__(self, agent_episode):
        self.agent_id = agent_episode.agent_id
        self.module_id = agent_episode.module_id
        self._length = len(agent_episode)
        self._return = agent_episode.get_return()

    def __len__(self) -> int:
        return self._length

    def get_return(self) -> float:
        return self._return


class ChunkSummary:
    """What get_metrics() reads of a chunk of an episode (MultiAgentEpisode)."""

    __slots__ = ('id_', 'agent_episodes', '_length', '_return', '_duration_s')

    def __init__(self, episode):
        self.id_ = episode.id_
        self.agent_episodes = {
            agent_id: AgentChunkSummary(agent_episode) for agent_id, agent_episode in episode.agent_episodes.items()
        }
        self._length = len(episode)
        self._return = episode.get_return()
        self._duration_s = episode.get_duration_s()

    def __len__(self) -> int:
        return self._length

    def get_return(self) -> float:
        return self._return

    def get_duration_s(self) -> float:
        return self._duration_s


def summarize_chunks(ongoing_episodes_for_metrics: dict) -> None:
    """Replaces the kept chunks by their summaries, in place."""
    for chunks in ongoing_episodes_for_metrics.values():
        chunks[:] = [chunk if isinstance(chunk, ChunkSummary) else ChunkSummary(chunk) for chunk in chunks]


def _patch_multi_agent_env_runner_module(module) -> None:
    runner_class = module.MultiAgentEnvRunner
    if getattr(runner_class, _PATCH_MARKER, False):
        return

    original_sample = runner_class._sample

    def _patched_sample(self, *args, **kwargs):
        episodes = original_sample(self, *args, **kwargs)
        summarize_chunks(self._ongoing_episodes_for_metrics)
        return episodes

    runner_class._sample = _patched_sample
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
        # The other patches of this module have their own finder: importlib.util.find_spec goes through them.
        position = sys.meta_path.index(self)
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(position, self)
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
