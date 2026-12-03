"""V-trace on trajectories of different lengths, laid out as [time step, trajectory] with padding after their ends.

RLlib's vtrace_torch takes trajectories of one length, cut from fixed fragments of a single agent; the trajectories of
groups (group_trajectory_columns.py) start and end anywhere. As in RLlib (and IMPALA's paper), lambda is 1 (the traces
are the truncated ratios), and nothing is backpropagated through the results.
"""

from ray.rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()


def group_vtrace(
    *,
    log_rhos: "torch.Tensor",
    rewards: "torch.Tensor",
    values: "torch.Tensor",
    bootstrap_values: "torch.Tensor",
    lengths: "torch.Tensor",
    gamma: float,
    clip_rho_threshold: float = 1.0,
    clip_pg_rho_threshold: float | None = 1.0,
):
    """V-trace targets and policy-gradient advantages of each step.

    Args:
        log_rhos: [T, G] log of the importance ratio (target / behaviour policy) of each step's action.
        rewards: [T, G] each step's reward.
        values: [T, G] the critic's value of each step's state.
        bootstrap_values: [G] the value of the state after each trajectory's last step (0 when it ended).
        lengths: [G] the number of steps of each trajectory; the steps after are padding, ignored.
        gamma: the discount.
        clip_rho_threshold: rho bar, the truncation of the ratios in the targets.
        clip_pg_rho_threshold: the truncation of the ratios in the policy-gradient advantages; None: no ratio in
            them (the caller weights each agent's by its own, GroupCriticAPPOLearner).

    Returns:
        vs: [T, G] the V-trace targets (0 on padding).
        pg_advantages: [T, G] clip(rho) * (r + gamma * v_{s+1} - V(x_s)) (0 on padding).
    """
    values = values.detach()
    number_of_steps = values.shape[0]
    steps = torch.arange(number_of_steps, device=values.device).unsqueeze(1)  # [T, 1]
    valid = (steps < lengths.unsqueeze(0)).to(values.dtype)  # [T, G]
    last = steps == (lengths.unsqueeze(0) - 1)  # [T, G]
    continues = (steps < (lengths.unsqueeze(0) - 1)).to(values.dtype)  # a next step in the trajectory

    def following(column: "torch.Tensor") -> "torch.Tensor":
        """The value at the next step: the next row inside the trajectory, the bootstrap value after its last."""
        shifted = torch.cat([column[1:], torch.zeros_like(column[:1])], dim=0)
        return torch.where(last, bootstrap_values.unsqueeze(0).expand_as(column), shifted)

    rhos = torch.exp(log_rhos)
    clipped_rhos = torch.clamp(rhos, max=clip_rho_threshold)
    traces = torch.clamp(rhos, max=1.0)
    deltas = clipped_rhos * (rewards + gamma * following(values) - values) * valid

    accumulated = torch.zeros_like(bootstrap_values)
    vs_minus_values = []
    for step in reversed(range(number_of_steps)):
        accumulated = deltas[step] + gamma * traces[step] * continues[step] * accumulated
        vs_minus_values.append(accumulated)
    vs = (torch.stack(vs_minus_values[::-1]) + values) * valid

    pg_advantages = (rewards + gamma * following(vs) - values) * valid
    if clip_pg_rho_threshold is not None:
        pg_advantages = torch.clamp(rhos, max=clip_pg_rho_threshold) * pg_advantages
    return vs.detach(), pg_advantages.detach()
