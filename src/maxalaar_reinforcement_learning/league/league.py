"""The league's folder: the weights of the checkpoints (<name>.npz), their latest results (league.json) and
every game played against them (games.csv: iteration, checkpoint, result).

Written by the algorithm only (LeagueCallback); the environment runners read it at each new game.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

LEAGUE_FILE_NAME = 'league.json'
GAMES_FILE_NAME = 'games.csv'
# The victory rate against a checkpoint is over the latest games against it: the policy changes.
WINDOW = 50
# Games against a checkpoint before its victory rate is trusted (to remove it, to show it).
MINIMUM_GAMES = 20
# The share of the draws spread over every checkpoint alike, so that the beaten ones are still checked.
UNIFORM_SHARE = 0.1


@dataclass
class LeagueCheckpoint:
    """The policy at one iteration; outcomes: the policy's latest results against it, 1 victory, 0.5 draw, 0 defeat."""

    name: str
    outcomes: list[float] = field(default_factory=list)

    @property
    def is_measured(self) -> bool:
        return len(self.outcomes) >= MINIMUM_GAMES

    @property
    def victory_rate(self) -> float:
        """The policy's, a draw counting for half. Two games at 50 % are added, so that it starts from there."""
        return (sum(self.outcomes) + 1.0) / (len(self.outcomes) + 2.0)


class League:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.checkpoints: list[LeagueCheckpoint] = []
        file = self.directory / LEAGUE_FILE_NAME
        if file.exists():
            self.checkpoints = [LeagueCheckpoint(**checkpoint) for checkpoint in json.loads(file.read_text())]

    # ── The algorithm ─────────────────────────────────────────────────────────
    def add(self, name: str, weights: dict[str, np.ndarray]) -> None:
        """A new checkpoint; one of the same name (a training resumed from before it) is replaced."""
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f'{name}.temporary'
        with open(temporary, 'wb') as file:
            np.savez(file, **weights)
        os.replace(temporary, self._weights_path(name))
        self.checkpoints = [checkpoint for checkpoint in self.checkpoints if checkpoint.name != name] + [LeagueCheckpoint(name)]
        self._save()

    def record(self, outcomes: list[tuple[str, float]], iteration: Optional[int] = None) -> None:
        """The policy's results against checkpoints; those against one removed meanwhile count only in games.csv,
        written when ``iteration`` is given (a training resumed after a failure plays some iterations again)."""
        if iteration is not None:
            file = self.directory / GAMES_FILE_NAME
            new = not file.exists()
            with open(file, 'a') as opened:
                if new:
                    opened.write('iteration,checkpoint,result\n')
                opened.writelines(f'{iteration},{name},{outcome:g}\n' for name, outcome in outcomes)
        by_name = {checkpoint.name: checkpoint for checkpoint in self.checkpoints}
        for name, outcome in outcomes:
            if name in by_name:
                by_name[name].outcomes = (by_name[name].outcomes + [float(outcome)])[-WINDOW:]
        self._save()

    def remove_beaten(self, number_to_keep: int) -> None:
        """Down to ``number_to_keep`` checkpoints, the most beaten first. One not measured yet is never removed: the
        league can hold a few more meanwhile."""
        removed = []
        while len(self.checkpoints) > number_to_keep:
            measured = [checkpoint for checkpoint in self.checkpoints if checkpoint.is_measured]
            if not measured:
                break
            removed.append(max(measured, key=lambda checkpoint: checkpoint.victory_rate))
            self.checkpoints.remove(removed[-1])
        if removed:
            self._save()
            for checkpoint in removed:
                self._weights_path(checkpoint.name).unlink(missing_ok=True)

    def hardest(self) -> Optional[LeagueCheckpoint]:
        """The measured checkpoint the policy beats the least."""
        measured = [checkpoint for checkpoint in self.checkpoints if checkpoint.is_measured]
        return min(measured, key=lambda checkpoint: checkpoint.victory_rate) if measured else None

    def easiest(self) -> Optional[LeagueCheckpoint]:
        """The measured checkpoint the policy beats the most."""
        measured = [checkpoint for checkpoint in self.checkpoints if checkpoint.is_measured]
        return max(measured, key=lambda checkpoint: checkpoint.victory_rate) if measured else None

    # ── The environment runners ───────────────────────────────────────────────
    def probabilities(self) -> np.ndarray:
        """Each checkpoint's chance to be drawn: (1 - victory rate)^2, normalized, and UNIFORM_SHARE for all alike."""
        difficulties = np.array([(1.0 - checkpoint.victory_rate) ** 2 for checkpoint in self.checkpoints])
        return (1.0 - UNIFORM_SHARE) * difficulties / difficulties.sum() + UNIFORM_SHARE / len(self.checkpoints)

    def draw(self, generator: np.random.Generator) -> Optional[tuple[str, dict[str, np.ndarray]]]:
        """The name and the weights of a checkpoint to play against; None without any."""
        if not self.checkpoints:
            return None
        name = self.checkpoints[generator.choice(len(self.checkpoints), p=self.probabilities())].name
        try:
            with np.load(self._weights_path(name), allow_pickle=False) as weights:
                return name, dict(weights)
        except FileNotFoundError:
            return None  # removed since league.json was read

    def _weights_path(self, name: str) -> Path:
        return self.directory / f'{name}.npz'

    def _save(self) -> None:
        """Replaced at once: a runner never reads half a file."""
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f'{LEAGUE_FILE_NAME}.temporary'
        temporary.write_text(json.dumps([asdict(checkpoint) for checkpoint in self.checkpoints], indent=1))
        os.replace(temporary, self.directory / LEAGUE_FILE_NAME)
