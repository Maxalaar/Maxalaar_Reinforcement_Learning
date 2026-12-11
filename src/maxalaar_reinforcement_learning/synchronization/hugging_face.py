"""The results of experiments/ shared between machines through a private Hugging Face dataset repository.

The repository has the layout of experiments/: one folder per machine, experiments/<machine>/<experimentation>/...
(utilities/machine.py, decided with the user, 2026-12-04). A machine sends its own folder and receives the others'
(never sent back): no file is written by two machines, a configuration can train on several.

What is shared (is_synchronized): the curves (result.json, progress.csv), the failures (error.txt), the parameters
(params.json, *.yaml), the exported policies of the checkpoints (checkpoint_*/policies/) and the evaluations
(evaluations/). The rest of a checkpoint (optimizer, env runners' state) and Tune's state stay on the machine that trains.

Each file is compared on both sides with what it was at the last synchronization (a state kept in
~/.cache/maxalaar_reinforcement_learning/experiments_synchronization/):
    - changed here only: sent; changed there only: received;
    - changed on both sides (or present on both, different, never synchronized): a collision, left untouched and reported
      (only possible if another machine took this one's name); a file of another machine is never sent: what changed
      there is received, what was changed here is overwritten;
    - deleted here after a synchronization (Tune's purge of old checkpoints): kept on Hugging Face, not received again.
Nothing is ever deleted from Hugging Face: it keeps every policy ever sent. The commit is made on the revision read
(parent_commit): if the other machine sent something meanwhile, it is refused, and running again settles it.

Files of the repository at its root (.gitattributes) are ignored.
"""

import glob
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

from maxalaar_reinforcement_learning.utilities.machine import machine_name

SYNCHRONIZED_FILE_NAMES = {'result.json', 'progress.csv', 'error.txt', 'params.json'}
STATE_DIRECTORY = Path.home() / '.cache' / 'maxalaar_reinforcement_learning' / 'experiments_synchronization'


def is_synchronized(path: str) -> bool:
    """Whether a file of experiments/ (its path relative to experiments/, with "/") is shared."""
    parts = PurePosixPath(path).parts
    folders, name = parts[:-1], parts[-1]
    if any(part.startswith('.') for part in parts) or (folders and folders[0] == 'trackio'):
        return False
    if name in SYNCHRONIZED_FILE_NAMES or name.endswith('.yaml') or 'evaluations' in folders:
        return True
    return any(
        folder.startswith('checkpoint_') and index + 1 < len(folders) and folders[index + 1] == 'policies'
        for index, folder in enumerate(folders)
    )


@dataclass
class Plan:
    send: list[str] = field(default_factory=list)
    receive: list[str] = field(default_factory=list)
    collisions: list[str] = field(default_factory=list)
    # Same content on both sides without a state yet: only recorded.
    record: list[str] = field(default_factory=list)


def plan(
    changed_here: dict[str, bool],
    remote: dict[str, str],
    last_remote: dict[str, str],
    same_content: Callable[[str], bool],
) -> Plan:
    """What to do with each file.

    changed_here: the shared files of this machine, each with whether it changed since the last synchronization (True
    when there was none); remote: the shared files on Hugging Face, each with its identifier (its git blob id);
    last_remote: the identifier of each file at the last synchronization; same_content(path): whether the file here and
    the one on Hugging Face are the same (asked only when both changed, or both are there without a state).
    """
    result = Plan()
    for path in sorted(changed_here.keys() | remote.keys()):
        known = path in last_remote
        if path not in remote:
            result.send.append(path)
        elif path not in changed_here:
            # Deleted here after a synchronization and unchanged there: Hugging Face keeps it.
            if not (known and remote[path] == last_remote[path]):
                result.receive.append(path)
        else:
            changed_there = not known or remote[path] != last_remote[path]
            if changed_here[path] and changed_there:
                (result.record if same_content(path) else result.collisions).append(path)
            elif changed_here[path]:
                result.send.append(path)
            elif changed_there:
                result.receive.append(path)
    return result


def machine_of(path: str) -> str | None:
    """The machine a file of experiments/ belongs to: its first folder (None for a file at the root)."""
    parts = PurePosixPath(path).parts
    return parts[0] if len(parts) > 1 else None


def _hashes(path: Path) -> tuple[str, str]:
    """The sha256 of a file (what Hugging Face gives for a file stored in LFS / Xet) and its git blob id (for the
    others)."""
    sha256 = hashlib.sha256()
    git = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with open(path, 'rb') as file:
        while chunk := file.read(1 << 20):
            sha256.update(chunk)
            git.update(chunk)
    return sha256.hexdigest(), git.hexdigest()


def _same_as_remote(path: Path, remote_file) -> bool:
    sha256, git = _hashes(path)
    lfs = getattr(remote_file, 'lfs', None)
    return sha256 == lfs.sha256 if lfs is not None else git == remote_file.blob_id


def _state_file(repository: str, experiments: Path) -> Path:
    place = hashlib.sha256(str(experiments.resolve()).encode()).hexdigest()[:12]
    return STATE_DIRECTORY / f'{repository.replace("/", "__")}__{place}.json'


def synchronize(
    experiments: Path, repository: str | None = None, dry_run: bool = False, machine: str | None = None
) -> Plan:
    """Synchronizes experiments/ with the Hugging Face dataset repository (created private if missing).

    machine: this machine's folder in experiments/ and there, utilities.machine.machine_name() by default. The plan's
    paths are relative to experiments/, as the repository's.

    repository: "namespace/name", or "name" in the namespace of the account logged in (hf auth login); by default
    "<account>/<project folder>_experiments", the project folder being the one holding experiments/.
    """
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download
    from huggingface_hub.hf_api import RepoFile

    machine = machine or machine_name()
    if not machine or '/' in machine or machine.startswith('.'):
        raise ValueError(f'Not a machine name: {machine!r}')
    api = HfApi()
    if repository is None:
        repository = f'{experiments.resolve().parent.name}_experiments'
    if '/' not in repository:
        repository = f'{api.whoami()["name"]}/{repository}'
    if not dry_run:
        api.create_repo(repository, repo_type='dataset', private=True, exist_ok=True)
    try:
        revision = api.repo_info(repository, repo_type='dataset').sha
    except Exception:
        if not dry_run:
            raise
        revision = None  # the repository does not exist yet
    remote_files = {}
    if revision is not None:
        for entry in api.list_repo_tree(repository, recursive=True, revision=revision, repo_type='dataset'):
            if isinstance(entry, RepoFile) and machine_of(entry.path) is not None and is_synchronized(entry.path):
                remote_files[entry.path] = entry

    state_file = _state_file(repository, experiments)
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    local_files = {
        path.relative_to(experiments).as_posix(): path
        for path in experiments.rglob('*')
        if path.is_file() and not path.is_symlink() and is_synchronized(path.relative_to(experiments).as_posix())
    }

    def changed_here(relative: str, path: Path) -> bool:
        if machine_of(relative) != machine:
            return False  # another machine's file: what Hugging Face has wins
        known = state.get(relative)
        if known is None:
            return True
        status = path.stat()
        if [status.st_size, status.st_mtime_ns] == known['local'][:2]:
            return False
        return _hashes(path)[0] != known['local'][2]

    result = plan(
        {relative: changed_here(relative, path) for relative, path in local_files.items()},
        {relative: entry.blob_id for relative, entry in remote_files.items()},
        {relative: known['remote'] for relative, known in state.items()},
        lambda relative: _same_as_remote(local_files[relative], remote_files[relative]),
    )
    # Only this machine's files are sent (another machine's missing on Hugging Face, removed there, is not sent back).
    result.send = [relative for relative in result.send if machine_of(relative) == machine]
    if dry_run:
        return result

    def remember(relative: str, path: Path, remote_identifier: str, sha256: str | None = None):
        status = path.stat()
        state[relative] = {
            'local': [status.st_size, status.st_mtime_ns, sha256 or _hashes(path)[0]],
            'remote': remote_identifier,
        }

    with tempfile.TemporaryDirectory(prefix='hugging_face_synchronization_') as temporary:
        temporary = Path(temporary)
        if result.receive:
            received = temporary / 'received'
            snapshot_download(
                repository,
                repo_type='dataset',
                revision=revision,
                local_dir=received,
                allow_patterns=[glob.escape(relative) for relative in result.receive],
            )
            for relative in result.receive:
                destination = experiments / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(received / relative, destination)
                remember(relative, destination, remote_files[relative].blob_id)

        sent = {}
        if result.send:
            # A copy of each file, so that what is sent is what is recorded even while a training writes it.
            copies = temporary / 'sent'
            operations = []
            for relative in result.send:
                copy = copies / relative
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_files[relative], copy)
                sent[relative] = (copy, _hashes(copy)[0])
                operations.append(
                    CommitOperationAdd(path_in_repo=relative, path_or_fileobj=str(copy))
                )
            commit = api.create_commit(
                repository,
                operations,
                commit_message=f'{len(operations)} files from {machine}',
                repo_type='dataset',
                parent_commit=revision,
            )
            new_remote = {
                entry.path: entry.blob_id
                for entry in api.list_repo_tree(repository, recursive=True, revision=commit.oid, repo_type='dataset')
                if isinstance(entry, RepoFile)
            }
            for relative, (copy, sha256) in sent.items():
                status = copy.stat()
                state[relative] = {'local': [status.st_size, status.st_mtime_ns, sha256], 'remote': new_remote[relative]}

        for relative in result.record:
            remember(relative, local_files[relative], remote_files[relative].blob_id)

    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=1))
    return result
