#!/usr/bin/env bash
IFS='|' read -r ds cond cap s dset src flags rid <<< "$1"
ROOT=/home/USER/eeg-eval
OUT=$ROOT/results/v4_dose_$ds
mkdir -p "$OUT"
[ -f "$OUT/$rid.json" ] && exit 0
G=$(( (RANDOM % 3) + 3 ))
LOG=$ROOT/logs/dose/${ds}_${cond}_cap${cap}_s${s}.log
echo "[$(date +%H:%M:%S) gpu$G] start $ds $cond cap$cap s$s"
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 $ROOT/.venv/bin/python $ROOT/experiments/paper_runner.py \
  --variant eegnet --weighting equal --dataset "$dset" $src \
  --normalization outer_train_scaler $flags --available_trials "$cap" \
  --seed "$s" --epochs 50 --log_dir "$OUT" --run_id "$rid" > "$LOG" 2>&1 \
  && echo "[$(date +%H:%M:%S)] done  $ds $cond cap$cap s$s" \
  || echo "[$(date +%H:%M:%S)] FAIL  $ds $cond cap$cap s$s -> $LOG"
