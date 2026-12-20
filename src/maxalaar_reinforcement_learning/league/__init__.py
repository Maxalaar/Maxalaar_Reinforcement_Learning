"""Self-play against earlier checkpoints of the policy (configuration.league, LeagueConfiguration).

A policy trained only against itself can forget how to beat what it used to beat. Here, a share of the games
(self_play_share) is plain self-play; in the others, one group of agents is played by the policy and the rest by a
checkpoint of it taken earlier, the checkpoints that beat it the most drawn the most often (the prioritized fictitious
self-play of AlphaStar).

    league.py              the checkpoints and their results: the folder version_N/league/
    league_environment.py  wraps the environment: draws the checkpoint and plays its agents, unseen by RLlib
    league_callback.py     in the algorithm: adds the checkpoints, records the results, removes the beaten ones

A checkpoint of the league holds the weights of the policy only; those of checkpoint_<number>/, saved by RLlib, resume
a training.

Only the groups of agents are asked of the environment: GROUP_INFORMATION_KEY in each agent's infos at the reset, as
for the critic per group; without it, every agent is a group of its own. A group wins when its agents' mean return is
higher than the other groups'. Every agent must be there at the reset: one that comes later is played by the policy.
The folder must be readable by every environment runner (one machine, or a shared disk). Not for recurrent policies.
"""
