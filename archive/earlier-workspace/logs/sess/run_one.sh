#!/usr/bin/env bash
IFS='|' read -r cond s dset src flags rid <<< "$1"
ROOT=/home/USER/eeg-eval
OUT=$ROOT/results/v4_sess_2a
mkdir -p "$OUT"
[ -f "$OUT/$rid.json" ] && exit 0
G=$(( (RANDOM % 4) + 2 ))
LOG=$ROOT/logs/sess/${cond}_s${s}.log
echo "[$(date +%H:%M:%S) gpu$G] start sess $cond s$s"
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 $ROOT/.venv/bin/python $ROOT/experiments/paper_runner.py \
  --variant eegnet --weighting equal --dataset "$dset" $src \
  --normalization outer_train_scaler --target_split session $flags \
  --seed "$s" --epochs 50 --log_dir "$OUT" --run_id "$rid" > "$LOG" 2>&1 \
  && echo "[$(date +%H:%M:%S)] done  sess $cond s$s" \
  || echo "[$(date +%H:%M:%S)] FAIL  sess $cond s$s -> $LOG"
