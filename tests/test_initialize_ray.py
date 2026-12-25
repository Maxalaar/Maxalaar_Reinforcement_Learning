"""Ray bound to the loopback interface: a change of network (Wi-Fi) does not cut it off from its own processes."""

import ray

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.utilities.initialize_ray import initialize_ray


def test_ray_is_bound_to_the_loopback_interface():
    configuration = ExperimentationConfiguration('initialize_ray_test', 'CartPoleRllib')
    assert configuration.ray_bind_to_localhost
    initialize_ray(configuration)
    try:
        @ray.remote
        def node_address() -> str:
            from ray._private import services
            return services.get_node_ip_address()

        assert ray.get(node_address.remote()) == '127.0.0.1'
        assert {node['NodeManagerAddress'] for node in ray.nodes()} == {'127.0.0.1'}
    finally:
        ray.shutdown()
