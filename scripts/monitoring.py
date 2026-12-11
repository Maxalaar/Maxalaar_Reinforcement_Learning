"""Every training of a project on one page here, in TensorBoard (light theme).

From the folder of the project whose trainings to show (the one holding experiments/), in its environment (pip install
-e "../Maxalaar_Reinforcement_Learning[monitoring]"):
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py

What it does:
    1. reads the results of every training in experiments/ (only what changed since the last time) and writes its
       curves (monitoring/curves.py), and only them, into ~/.cache/maxalaar_reinforcement_learning/monitoring/<project
       folder>/logs/: one TensorBoard run per training version, named by its path in experiments/ (<machine>/
       <experimentation>/<training>/version_N), one event file each, appended to;
    2. starts TensorBoard on them and opens the page (light theme, the time series);
    3. reads experiments/ again every --refresh_seconds (60 by default), until Ctrl+C.
The trainings of other machines are there too once received by scripts/synchronize.py, which also sends the same curves
online (Weights & Biases).
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from maxalaar_reinforcement_learning.monitoring import curves

STORE = Path.home() / '.cache' / 'maxalaar_reinforcement_learning' / 'monitoring' / Path.cwd().name
LOGS = STORE / 'logs'
STATE_FILE = STORE / 'imported.json'
# How the trainings are laid out in the logs: changed, everything is written again (as when the curves change).
LAYOUT = 'one run per training version named by its path in experiments/, one event file appended to, ranked sections'
EVENT_FILE = 'events.out.tfevents.0.monitoring'
# What TensorBoard keeps of each curve (sampled evenly): enough for the eye, light for the page.
POINTS_PER_CURVE = 1000


def _append_events(path: Path, events: list) -> None:
    """Appends TensorBoard events to the event file at ``path`` (created with its version record)."""
    from tensorboard.compat.proto import event_pb2
    from tensorboard.summary.writer.record_writer import RecordWriter

    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'ab') as file:
        writer = RecordWriter(file)
        if new:
            writer.write(event_pb2.Event(wall_time=time.time(), file_version='brain.Event:2').SerializeToString())
        for event in events:
            writer.write(event.SerializeToString())


def _events(result: dict, extra: dict) -> list:
    from tensorboard.compat.proto import event_pb2, summary_pb2

    values = [summary_pb2.Summary.Value(tag=name, simple_value=value) for name, value in curves.page_curves(result, extra).items()]
    if not values:
        return []
    return [
        event_pb2.Event(
            wall_time=float(result.get('timestamp') or time.time()),
            step=int(result['training_iteration']),
            summary=summary_pb2.Summary(value=values),
        )
    ]


def update_logs() -> None:
    """Writes into the logs what changed in experiments/."""
    extra = curves.project_curves()
    definition = LAYOUT + curves.definition()
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    if state.get('definition') != definition:
        shutil.rmtree(LOGS, ignore_errors=True)
        state = {}
    state['definition'] = definition
    known_trainings = state.setdefault('trainings', {})
    for version in curves.trainings():
        run = curves.run_name(version)
        size = curves.results_size(version)
        known = known_trainings.get(run, {})
        if known.get('size') == size:
            continue
        new = curves.results(version, known.get('iteration', 0))
        if new:
            _append_events(LOGS / run / EVENT_FILE, [event for result in new for event in _events(result, extra)])
            print(f'{run}: {len(new)} iterations added', flush=True)
        known_trainings[run] = {'size': size, 'iteration': int(new[-1]['training_iteration']) if new else known.get('iteration', 0)}
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=1))


def show(port: int, refresh_seconds: float) -> None:
    server = subprocess.Popen([
        sys.executable, '-m', 'tensorboard.main', '--logdir', str(LOGS), '--host', '127.0.0.1', '--port', str(port),
        '--reload_interval', '30', '--samples_per_plugin', f'scalars={POINTS_PER_CURVE}',
    ])
    address = f'http://127.0.0.1:{port}'
    for _ in range(60):
        try:
            urllib.request.urlopen(address, timeout=1)
            break
        except OSError:
            time.sleep(1)
    # darkMode=false: the light theme, whatever the system's.
    page = f'{address}/?darkMode=false#timeseries'
    webbrowser.open_new(page)
    print(f'\n{page}\nCtrl+C to stop.', flush=True)
    try:
        while True:
            time.sleep(refresh_seconds)
            update_logs()
    except KeyboardInterrupt:
        server.terminate()
        print('\nStopped.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--refresh_seconds', type=float, default=60.0, help='how often experiments/ is read again')
    parser.add_argument('--port', type=int, default=6006, help='the port of the page')
    arguments = parser.parse_args()
    if not curves.EXPERIMENTS.is_dir():
        raise SystemExit(f'No experiments/ in {Path.cwd()}: run it from the folder of the project whose trainings to show')
    update_logs()
    if not LOGS.is_dir():
        raise SystemExit('No training in experiments/')
    show(arguments.port, arguments.refresh_seconds)
