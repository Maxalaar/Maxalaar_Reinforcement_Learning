"""Ray RLlib patch: a killed env runner can really be restarted.

RLlib restarts a dead env runner (restart_failed_env_runners, True by default) by letting Ray create the actor again,
with the same constructor arguments. Ray moves an argument of more than ~100 kB to its object store and deletes it once
the actor is created: the restart then fails in the constructor ("The object has already been deleted by the reference
counting protocol", https://github.com/ray-project/ray/issues/53727), and Ray never tries again. RLlib keeps a reference
to the configuration, not to the environment creator, which holds the environment's configuration with a league: in
Beyond_All_Reason_Reinforcement_Learning (425 kB, 2026-12-25), 3 runners killed for the memory were lost for the rest
of the training.

The patch passes the environment creator (and validate_env, spaces) to the remote runners by a reference that the
EnvRunnerGroup keeps. Installed by an import hook (as agent_steps_without_sample), in every process.
"""

import importlib.abc
import importlib.util
import sys

_TARGET_MODULE_NAME = 'ray.rllib.env.env_runner_group'
_PATCH_MARKER = '_env_runner_restart_patched'
_ARGUMENTS = ('env_creator', 'validate_env', 'spaces')


def _kept_reference(group, name: str, value):
    """A reference to ``value`` in Ray's object store, one for all the runners, kept as long as ``group``."""
    import ray

    kept = group.__dict__.setdefault('_kept_constructor_arguments', {})
    key = (name, id(value))
    if key not in kept:
        kept[key] = (value, ray.put(value))  # the value too: its id stays its own
    return kept[key][1]


def _patch_env_runner_group_module(module) -> None:
    group_class = module.EnvRunnerGroup
    if getattr(group_class, _PATCH_MARKER, False):
        return

    original_make_worker = group_class._make_worker

    def _patched_make_worker(self, *, worker_index: int, **kwargs):
        if worker_index != 0:  # 0: the local runner, no actor
            for name in _ARGUMENTS:
                if kwargs.get(name) is not None:
                    kwargs[name] = _kept_reference(self, name, kwargs[name])
        return original_make_worker(self, worker_index=worker_index, **kwargs)

    group_class._make_worker = _patched_make_worker
    setattr(group_class, _PATCH_MARKER, True)


class _PatchedLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader):
        self._wrapped_loader = wrapped_loader

    def create_module(self, spec):
        return self._wrapped_loader.create_module(spec)

    def exec_module(self, module) -> None:
        self._wrapped_loader.exec_module(module)
        _patch_env_runner_group_module(module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET_MODULE_NAME:
            return None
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
        _patch_env_runner_group_module(sys.modules[_TARGET_MODULE_NAME])
        return
    sys.meta_path.insert(0, _PatchFinder())
