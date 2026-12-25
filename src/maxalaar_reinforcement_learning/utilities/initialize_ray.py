import os
from typing import Optional

import ray
from ray._private import ray_constants

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration


def initialize_ray(experimentation_configuration: ExperimentationConfiguration, local_mode: Optional[bool] = None):
    os.environ.update(experimentation_configuration.ray_environment_variables)
    if experimentation_configuration.ray_memory_usage_threshold is not None:
        # Read by the raylet that ray.init starts from this process.
        os.environ['RAY_memory_usage_threshold'] = str(experimentation_configuration.ray_memory_usage_threshold)

    system_config = None
    if experimentation_configuration.ray_bind_to_localhost:
        # Ray turns 127.0.0.1 into the address of the network interface (resolve_ip_for_localhost) unless its clusters
        # are disabled: on that address, a change of Wi-Fi network cut Ray off from its own processes and stopped a
        # training (2026-12-25, Mario Bros, after 15 M steps). Disabled for this process (the constant, read at each
        # call) and the ones Ray starts (the variable).
        os.environ[ray_constants.ENABLE_RAY_CLUSTERS_ENV_VAR] = '0'
        ray_constants.ENABLE_RAY_CLUSTER = False
        system_config = {
            'health_check_period_ms': experimentation_configuration.ray_health_check_period_ms,
            'health_check_failure_threshold': experimentation_configuration.ray_health_check_failure_threshold,
        }

    ray.init(
        local_mode=experimentation_configuration.ray_local_mode if local_mode is None else local_mode,
        _temp_dir=experimentation_configuration.ray_temporary_directory,
        object_store_memory=experimentation_configuration.ray_object_store_memory,
        _node_ip_address='127.0.0.1' if experimentation_configuration.ray_bind_to_localhost else None,
        _system_config=system_config,
        runtime_env={'env_vars': experimentation_configuration.ray_environment_variables},
    )
