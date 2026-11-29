#!/usr/bin/env bash
# The MLflow web interface on the trainings' curves (experiments/mlflow.db of the working directory), from the conda
# environment MLflow_Interface (the full mlflow, of the version of the "mlflow" extra; created by
#     conda create -n MLflow_Interface python=3.13 && conda activate MLflow_Interface && pip install mlflow==3.17.2).
# From the repository whose experiments/ to show:
#     bash ../Maxalaar_Reinforcement_Learning/scripts/mlflow_interface.sh [port]      then http://localhost:<port>
set -euo pipefail
PORT=${1:-5000}
STORE=$(pwd)/experiments/mlflow.db
[ -f "$STORE" ] || { echo "No MLflow store at $STORE: run scripts/synchronize_mlflow.py first" >&2; exit 1; }
eval "$(conda shell.bash hook)"
conda activate MLflow_Interface
export MLFLOW_DISABLE_AGENT_HINT=1
exec mlflow ui --backend-store-uri "sqlite:///$STORE" --host 127.0.0.1 --port "$PORT"
