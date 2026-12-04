"""A critic per group of agents, one pipeline for PPO and APPO (group_critic_algorithms.py): the critic table
(group_critic_table.py), the observation keys once per group (group_observation.py), then GAE for PPO
(group_advantage_estimation.py, group_critic_learner.py) or V-trace for APPO (group_critic_appo_learner.py), both in
group_estimators.py."""
