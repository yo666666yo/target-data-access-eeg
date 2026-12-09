#!/bin/bash
# Launch the full paper experiment matrix on the GPU server.
# Detaches via nohup so the SSH session can close.
#
# Usage (from /home/USER/other-project):
#   bash experiments/launch_remote.sh [--block A|B|C|D|E] [--dry]
#
# Logs go to:
#   logs/<run_id>.json         structured results per run
#   logs/<run_id>.stdout.txt   raw stdout per run
#   logs/launcher.log          top-level launcher trace
#   logs/launcher.pid          PID of the launcher process

set -u
PY=/data/envs/USER/bin/python
BLOCK_FLAG="--all"
EPOCHS=50
PARALLEL=8
DATASET=BNCI2014_001
GPUS="0 1 2 3 4 5 6 7"
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --block) BLOCK_FLAG="--block $2"; shift 2 ;;
    --epochs) EPOCHS=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --dataset) DATASET=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done

mkdir -p logs

CMD="$PY experiments/run_all.py $BLOCK_FLAG --dataset $DATASET \
  --epochs $EPOCHS --parallel $PARALLEL --gpus $GPUS"

if [ "$DRY" = "1" ]; then
  echo "[dry] $CMD --dry-run"
  eval "$CMD --dry-run"
  exit 0
fi

echo "[launch] $(date)" | tee -a logs/launcher.log
echo "[cmd] $CMD" | tee -a logs/launcher.log

nohup bash -c "$CMD" > logs/launcher.log 2>&1 &
PID=$!
echo $PID > logs/launcher.pid
echo "[pid] $PID"
echo "[tail] tail -f logs/launcher.log"
