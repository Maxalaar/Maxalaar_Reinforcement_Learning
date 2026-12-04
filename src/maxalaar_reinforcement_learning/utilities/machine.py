"""The machine a training runs on: the first level of experiments/ (decided with the user, 2026-12-04).

experiments/<machine>/<experimentation>/..., so that the experiments of several machines sit side by side and are
shared through Hugging Face without overlapping (synchronization/experiments_synchronization.py).
"""

import socket


def machine_name() -> str:
    """This machine's name in experiments/: its host name, in lower case."""
    return socket.gethostname().split('.')[0].lower()


def experiments_path():
    """experiments/<machine>/ of the working directory (the project root)."""
    from pathlib import Path

    return Path.cwd() / 'experiments' / machine_name()
