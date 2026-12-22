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
from pathlib import Path

from maxalaar_reinforcement_learning.monitoring import curves
from maxalaar_reinforcement_learning.monitoring.page import record_machine, show, update_logs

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
