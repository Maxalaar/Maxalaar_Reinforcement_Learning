"""The returns of group trajectories (group_critic_table.py, TableLayout): GAE for PPO, V-trace for APPO.

Both take trajectories of different lengths, laid out as [time step, trajectory] with padding after their ends; the
trajectories of groups start and end anywhere. Nothing is backpropagated through the results.
"""

from ray.rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()


def _layout(values: "torch.Tensor", lengths: "torch.Tensor"):
    """valid (a step of the trajectory), last (its last step), continues (a next step in it): [T, G]."""
    steps = torch.arange(values.shape[0], device=values.device).unsqueeze(1)  # [T, 1]
    valid = (steps < lengths.unsqueeze(0)).to(values.dtype)
    last = steps == (lengths.unsqueeze(0) - 1)
    continues = (steps < (lengths.unsqueeze(0) - 1)).to(values.dtype)
    return valid, last, continues


def _following(column: "torch.Tensor", bootstrap_values: "torch.Tensor", last: "torch.Tensor") -> "torch.Tensor":
    """The value at the next step: the next row inside the trajectory, the bootstrap value after its last."""
    shifted = torch.cat([column[1:], torch.zeros_like(column[:1])], dim=0)
    return torch.where(last, bootstrap_values.unsqueeze(0).expand_as(column), shifted)


def group_gae(
    *,
    rewards: "torch.Tensor",
    values: "torch.Tensor",
    bootstrap_values: "torch.Tensor",
    lengths: "torch.Tensor",
    gamma: float,
    lambda_: float,
) -> "torch.Tensor":
    """Generalized advantage estimation of each step: [T, G] (0 on padding), the arguments as group_vtrace's."""
    values = values.detach()
    bootstrap_values = bootstrap_values.detach()
    valid, last, continues = _layout(values, lengths)
    deltas = (rewards + gamma * _following(values, bootstrap_values, last) - values) * valid
    accumulated = torch.zeros_like(bootstrap_values)
    advantages = []
    for step in reversed(range(values.shape[0])):
        accumulated = deltas[step] + gamma * lambda_ * continues[step] * accumulated
        advantages.append(accumulated)
    if not advantages:
        return torch.zeros_like(values)
    return torch.stack(advantages[::-1]) * valid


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
    """V-trace targets and policy-gradient advantages of each step. As in RLlib (and IMPALA's paper), lambda is 1: the
    traces are the truncated ratios.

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
    bootstrap_values = bootstrap_values.detach()
    number_of_steps = values.shape[0]
    valid, last, continues = _layout(values, lengths)

    rhos = torch.exp(log_rhos)
    clipped_rhos = torch.clamp(rhos, max=clip_rho_threshold)
    traces = torch.clamp(rhos, max=1.0)
    deltas = clipped_rhos * (rewards + gamma * _following(values, bootstrap_values, last) - values) * valid

    accumulated = torch.zeros_like(bootstrap_values)
    vs_minus_values = []
    for step in reversed(range(number_of_steps)):
        accumulated = deltas[step] + gamma * traces[step] * continues[step] * accumulated
        vs_minus_values.append(accumulated)
    if not vs_minus_values:
        return torch.zeros_like(values), torch.zeros_like(values)
    vs = (torch.stack(vs_minus_values[::-1]) + values) * valid

    pg_advantages = (rewards + gamma * _following(vs, bootstrap_values, last) - values) * valid
    if clip_pg_rho_threshold is not None:
        pg_advantages = torch.clamp(rhos, max=clip_pg_rho_threshold) * pg_advantages
    return vs.detach(), pg_advantages.detach()
