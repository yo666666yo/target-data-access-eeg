#!/usr/bin/env bash
IFS='|' read -r ds cond s dset src flags norm rid <<< "$1"
ROOT=/home/USER/eeg-eval
OUT=$ROOT/results/v4_ref_$ds
mkdir -p "$OUT"
[ -f "$OUT/$rid.json" ] && exit 0
G=$(( (RANDOM % 4) + 2 ))
LOG=$ROOT/logs/ref/${ds}_${cond}_s${s}.log
echo "[$(date +%H:%M:%S) gpu$G] start ref $ds $cond s$s"
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 $ROOT/.venv/bin/python $ROOT/experiments/paper_runner.py \
  --variant braindecode-eegnet --weighting equal --dataset "$dset" $src \
  --normalization "$norm" $flags --seed "$s" --epochs 50 \
  --log_dir "$OUT" --run_id "$rid" > "$LOG" 2>&1 \
  && echo "[$(date +%H:%M:%S)] done  ref $ds $cond s$s" \
  || echo "[$(date +%H:%M:%S)] FAIL  ref $ds $cond s$s -> $LOG"
