"""Every training of a project, and the resources of this machine, on one page here, in TensorBoard (light theme).

From the folder of the project whose trainings to show (the one holding experiments/), in its environment (pip install
-e "../Maxalaar_Reinforcement_Learning[monitoring]"):
    python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py

What it does:
    1. reads the results of every training in experiments/ (only what changed since the last time) and writes its
       curves (monitoring/curves.py), and only them, into ~/.cache/maxalaar_reinforcement_learning/monitoring/<project
       folder>/logs/: one TensorBoard run per training version, named by its path in experiments/ (<machine>/
       <experimentation>/<training>/version_N/training, or <experimentation>/<training>/version_N for the older
       layout), one event file each, appended to;
    2. measures this machine every --resources_seconds (5 by default): processor, memory, and each NVIDIA graphics
       processor and its memory, written to the run machine/<host name> (section MACHINE_SECTION), kept from one
       launch to the next (the history of a night shows) and never sent elsewhere;
    3. starts TensorBoard on them and opens the page (light theme, the time series; TensorBoard reads its files again
       every 30 seconds);
    4. reads experiments/ again every --refresh_seconds (60 by default), until Ctrl+C.
The trainings of other machines are there too once received by scripts/synchronize.py, which also sends the same curves
online (Weights & Biases).
"""

import argparse
import json
import shutil
import socket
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
# The resources of this machine, in a folder of LOGS kept when the trainings' curves are written again.
MACHINE_DIRECTORY = 'machine'
MACHINE_RUN = f'{MACHINE_DIRECTORY}/{socket.gethostname().lower()}'
MACHINE_SECTION = f'{len(curves.SECTIONS) + 1}_machine'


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
        for run in LOGS.iterdir() if LOGS.is_dir() else []:
            if run.name != MACHINE_DIRECTORY:
                shutil.rmtree(run)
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


def _graphics_processors() -> list:
    """The NVIDIA graphics processors (none when nvidia-smi is missing)."""
    import GPUtil

    try:
        return GPUtil.getGPUs()
    except Exception:
        return []


def record_machine() -> None:
    """Writes the resources of this machine now (the processor's use since the previous call)."""
    import psutil
    from tensorboard.compat.proto import event_pb2, summary_pb2

    memory = psutil.virtual_memory()
    values = {
        'processor_percent': psutil.cpu_percent(),
        'memory_used_percent': memory.percent,
        'memory_used_gigabytes': (memory.total - memory.available) / 1e9,
    }
    for index, graphics_processor in enumerate(_graphics_processors()):
        values[f'graphics_processor_{index}_percent'] = graphics_processor.load * 100.0
        values[f'graphics_processor_{index}_memory_used_percent'] = graphics_processor.memoryUtil * 100.0
    now = time.time()
    event = event_pb2.Event(
        wall_time=now,
        step=int(now),  # seconds since 1970: the steps of every launch follow each other
        summary=summary_pb2.Summary(value=[
            summary_pb2.Summary.Value(tag=f'{MACHINE_SECTION}/{name}', simple_value=value) for name, value in values.items()
        ]),
    )
    _append_events(LOGS / MACHINE_RUN / EVENT_FILE, [event])


def show(port: int, refresh_seconds: float, resources_seconds: float) -> None:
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
        next_update = time.monotonic() + refresh_seconds
        while True:
            time.sleep(resources_seconds)
            record_machine()
            if time.monotonic() >= next_update:
                update_logs()
                next_update = time.monotonic() + refresh_seconds
    except KeyboardInterrupt:
        server.terminate()
        print('\nStopped.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--refresh_seconds', type=float, default=60.0, help='how often experiments/ is read again')
    parser.add_argument('--resources_seconds', type=float, default=5.0, help="how often this machine's resources are measured")
    parser.add_argument('--port', type=int, default=6006, help='the port of the page')
    arguments = parser.parse_args()
    if not curves.EXPERIMENTS.is_dir():
        raise SystemExit(f'No experiments/ in {Path.cwd()}: run it from the folder of the project whose trainings to show')
    update_logs()
    record_machine()
    show(arguments.port, arguments.refresh_seconds, arguments.resources_seconds)
