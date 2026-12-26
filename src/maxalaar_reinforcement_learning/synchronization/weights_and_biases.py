"""The curves of this machine's trainings sent to Weights & Biases (decided with Beyond_All_Reason_Reinforcement_
Learning's user, 2026-12-10): the page online, the same curves as the page here (monitoring/curves.py).

The project is named like the project folder (the one holding experiments/), in the account logged in (wandb login),
private (a new project of a personal account is). One run per training version, named by its path in experiments/
(<machine>/<experimentation>/<training>/version_N), grouped by experimentation, tagged with its machine; its step is the
training iteration. Only the curves: no system statistics, console, code or files.

Each machine sends only its own trainings (experiments/<machine>/), as on Hugging Face: several machines can send at
once, none sends the same points twice. What was sent, the last iteration of each run, is kept in
~/.cache/maxalaar_reinforcement_learning/weights_and_biases/<project>.json. When the curves change
(curves.definition()), the runs this machine sent are deleted online and sent again in full.
The project is a copy of each machine's trainings (decided with Beyond_All_Reason_Reinforcement_Learning's user,
2026-12-15): a run tagged with this machine whose training version is no longer here (deleted by hand) is deleted
online. No training of this machine here while it has runs online (a script run from the wrong folder) is refused.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from maxalaar_reinforcement_learning.monitoring import curves
from maxalaar_reinforcement_learning.utilities.machine import machine_name

STATE_DIRECTORY = Path.home() / '.cache' / 'maxalaar_reinforcement_learning' / 'weights_and_biases'


@dataclass
class Sending:
    page: str
    # Training version (its run name) -> the number of iterations sent (or that would be).
    sent: dict[str, int] = field(default_factory=dict)
    deleted: list[str] = field(default_factory=list)
    # Runs of this machine whose training version is no longer here: deleted online.
    removed: list[str] = field(default_factory=list)


def _run_identifier(run: str, definition: str, first_result: dict) -> str:
    """A training's run online: fixed for a definition of the curves and a training. The time of its first result tells
    apart two trainings of the same name, the first one deleted: Weights & Biases never takes a deleted run's
    identifier again (2026-12-24)."""
    start = str(first_result.get('timestamp', ''))
    return hashlib.sha256((definition + run + start).encode()).hexdigest()[:24]


def send(project: str | None = None, machine: str | None = None, dry_run: bool = False) -> Sending:
    """Sends to Weights & Biases the iterations of this machine's trainings it has not received yet.

    project: the Weights & Biases project, the project folder's name by default; machine: this machine's folder in
    experiments/, utilities.machine.machine_name() by default.
    """
    import wandb

    project = project or Path.cwd().name
    machine = machine or machine_name()
    api = wandb.Api()
    entity = api.default_entity
    sending = Sending(page=f'https://wandb.ai/{entity}/{project}')
    state_file = STATE_DIRECTORY / f'{project}.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    definition = curves.definition()

    def save():
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(state, indent=1))

    if state.get('definition') != definition:
        for run, known in state.get('runs', {}).items():
            if not dry_run:
                try:
                    api.run(f'{entity}/{project}/{known["identifier"]}').delete()
                except wandb.errors.CommError:
                    pass  # already deleted online
            sending.deleted.append(run)
        if not dry_run:
            state = {'definition': definition, 'runs': {}}
            save()

    # A copy of this machine: its runs online whose training version is no longer here are deleted.
    versions = [version for version in curves.trainings() if curves.run_name(version).split('/')[0] == machine]
    here = {curves.run_name(version) for version in versions}
    gone = [
        online_run
        for online_run in api.runs(f'{entity}/{project}', filters={'tags': {'$in': [machine]}})
        if online_run.name not in here
    ]
    if gone and not here:
        raise RuntimeError(
            f'No training of {machine} here while Weights & Biases has {len(gone)}: refused rather than deleted there '
            f'(run from the folder holding experiments/)'
        )
    for online_run in gone:
        if not dry_run:
            try:
                online_run.delete()
            except wandb.errors.CommError:
                pass  # already deleted online
            state.get('runs', {}).pop(online_run.name, None)
            save()
        sending.removed.append(online_run.name)

    extra = curves.project_curves()
    for version in versions:
        run = curves.run_name(version)
        known = state.get('runs', {}).get(run, {}) if state.get('definition') == definition else {}
        size = curves.results_size(version)
        if known.get('size') == size:
            continue
        new = curves.results(version, known.get('iteration', 0))
        points = [(int(result['training_iteration']), curves.page_curves(result, extra)) for result in new]
        points = [(step, values) for step, values in points if values]
        if points:
            sending.sent[run] = len(points)
        if dry_run:
            continue
        # Not known: `new` starts at the training's first result.
        identifier = known.get('identifier') or _run_identifier(run, definition, new[0] if new else {})
        if not new and not known:
            continue  # no result yet
        if points:
            online_run = wandb.init(
                project=project, entity=entity, id=identifier, name=run, group=run.split('/')[1], tags=[machine],
                resume='allow', dir=str(STATE_DIRECTORY),  # its own files out of the project folder
                settings=wandb.Settings(
                    x_disable_stats=True, console='off', save_code=False, disable_git=True,
                    disable_job_creation=True, silent=True,
                ),
            )
            for step, values in points:
                online_run.log(values, step=step)
            online_run.finish()
        state['runs'][run] = {
            'identifier': identifier,
            'size': size,
            'iteration': points[-1][0] if points else known.get('iteration', 0),
        }
        save()
    return sending
