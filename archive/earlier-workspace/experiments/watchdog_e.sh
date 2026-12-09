#!/bin/bash
# Wait for (prefetch_data.py exits) AND (paper_runner.py from blocks A-D exits),
# then launch run_all.py --block E on GPUs 0-5.
set -u
LOG=/home/USER/other-project/logs/watchdog_e.log
RUNE_LOG=/home/USER/other-project/logs/launcher_e.log
PY=/data/envs/USER/bin/python
cd /home/USER/other-project

echo "[watchdog_e $(date)] starting; will wait for prefetch + blocks A-D to finish" >> "$LOG"

while pgrep -f prefetch_data.py > /dev/null; do
  sleep 120
  echo "[watchdog_e $(date)] prefetch still running, cache=$(du -sh /home/USER/mne_data 2>/dev/null | cut -f1)" >> "$LOG"
done
echo "[watchdog_e $(date)] prefetch done" >> "$LOG"

while pgrep -f paper_runner.py > /dev/null; do
  sleep 120
  echo "[watchdog_e $(date)] blocks A-D still running (paper_runner alive)" >> "$LOG"
done
echo "[watchdog_e $(date)] blocks A-D done, launching block E" >> "$LOG"

nohup $PY experiments/run_all.py --block E --epochs 50 --parallel 6 --gpus 0 1 2 3 4 5 \
  > "$RUNE_LOG" 2>&1 &
PID=$!
echo $PID > logs/launcher_e.pid
echo "[watchdog_e $(date)] launcher_e PID $PID" >> "$LOG"
