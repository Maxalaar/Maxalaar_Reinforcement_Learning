"""Environment names usable in an ExperimentationConfiguration, registered in Ray.

Each name points to "module:attribute" and the module is only imported when an environment is created,
so an environment whose optional dependencies are not installed does not prevent the others from working (Atari:
`pip install -e ".[atari]"`). Only CartPole (the tests) and Atari (Atari_Explainability) are here; the thesis's other
environments (LunarLander, VizDoom, Rocket League, Slime Volley...) stay in its archive,
/media/SSD_1To/Programing_Projects/Python/Clustering_Agent_Latent_Space.

An environment of another package needs no entry: its class path ("package.module.Class") is a valid name, registered
by register_environment when an algorithm is built (build_algorithm_configuration) or a checkpoint is watched.
"""

import importlib
from typing import Callable

from ray.tune.registry import register_env

ENVIRONMENTS: dict[str, str] = {
    'CartPoleRllib': 'maxalaar_reinforcement_learning.environments.cart_pole.cart_pole:CartPole',
    'AtariRllib': 'maxalaar_reinforcement_learning.environments.atari.atari:Atari',
}


def load_environment_creator(name: str) -> Callable:
    """The class or function that creates the environment named ``name``: an entry of ENVIRONMENTS, or a class path."""
    if name in ENVIRONMENTS:
        module_name, attribute = ENVIRONMENTS[name].split(':')
    else:
        module_name, _, attribute = name.rpartition('.')
        if not module_name:
            raise ValueError(f"Unknown environment {name!r}: neither an entry of ENVIRONMENTS nor a class path.")
    return getattr(importlib.import_module(module_name), attribute)


def environment_creator(name: str) -> Callable:
    """The creator of the environment named ``name``, its module imported when it is called."""
    def create(environment_configuration):
        return load_environment_creator(name)(environment_configuration)

    return create


def register_environment(name: str):
    """Register ``name`` (an entry of ENVIRONMENTS or a class path) in Ray; its module is imported lazily."""
    register_env(name=name, env_creator=environment_creator(name))


def register_environments():
    for name in ENVIRONMENTS:
        register_environment(name)
