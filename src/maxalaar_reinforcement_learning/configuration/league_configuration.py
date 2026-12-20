from dataclasses import dataclass


@dataclass
class LeagueConfiguration:
    """Self-play against earlier checkpoints of the policy too (league/): configuration.league = LeagueConfiguration()."""

    # The share of the games the policy plays against itself, from 0 to 1; the others are against a checkpoint.
    self_play_share: float = 0.5
    # A checkpoint of the policy joins the league every that many iterations (and one after the first).
    checkpoint_frequency: int = 100
    # How many checkpoints are kept: the ones the policy beats the least.
    number_checkpoints_to_keep: int = 20

    def __post_init__(self):
        if not 0 <= self.self_play_share <= 1:
            raise ValueError('LeagueConfiguration: self_play_share is between 0 and 1')
        if self.checkpoint_frequency < 1 or self.number_checkpoints_to_keep < 1:
            raise ValueError('LeagueConfiguration: checkpoint_frequency and number_checkpoints_to_keep are at least 1')
