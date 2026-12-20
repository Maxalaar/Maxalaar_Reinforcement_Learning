"""patches/agent_steps_without_sample.py: an agent with no step in a sample counts 0 agent steps, not NaN."""

from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner
from ray.rllib.utils.metrics import NUM_AGENT_STEPS_SAMPLED, NUM_MODULE_STEPS_SAMPLED
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger

from maxalaar_reinforcement_learning.patches.agent_steps_without_sample import drop_counts_without_step


def log_steps(metrics: MetricsLogger, agents: list[str]) -> None:
    for agent in agents:
        metrics.log_value((NUM_AGENT_STEPS_SAMPLED, agent), 1, reduce="sum")
        metrics.log_value((NUM_MODULE_STEPS_SAMPLED, "shared_policy"), 1, reduce="sum")


def test_an_agent_without_step_is_dropped_the_others_kept():
    metrics = MetricsLogger()
    log_steps(metrics, ["unit_0", "unit_1"])
    metrics.reduce()
    # unit_1 died in the first sample: RLlib keeps its key, and the sum of no value is NaN.
    log_steps(metrics, ["unit_0", "unit_0"])
    result = metrics.reduce()
    try:
        sum(int(stat) for stat in result[NUM_AGENT_STEPS_SAMPLED].values())
        raised = False
    except ValueError:
        raised = True
    assert raised, "RLlib no longer gives NaN for an agent without step: the patch may be removed"

    drop_counts_without_step(result)
    assert sum(int(stat) for stat in result[NUM_AGENT_STEPS_SAMPLED].values()) == 2
    assert set(result[NUM_AGENT_STEPS_SAMPLED]) == {"unit_0"}
    assert int(result[NUM_MODULE_STEPS_SAMPLED]["shared_policy"]) == 2


def test_the_patch_is_installed_on_the_env_runner():
    # By the .pth of scripts/install_ray_patch.py, in every process.
    assert getattr(MultiAgentEnvRunner, "_agent_steps_without_sample_patched", False)
