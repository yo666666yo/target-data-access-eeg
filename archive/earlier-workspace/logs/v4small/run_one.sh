#!/usr/bin/env bash
set -u
ROOT=/home/USER/eeg-eval
PY=$ROOT/.venv/bin/python
RUNNER=$ROOT/experiments/paper_runner.py
LOGROOT=$LOGROOT_ENV
IFS='|' read -r _ key cname seed dataset dsargs cargs norm outdir rid <<< "$1"
GPUS=($GPU_POOL_ENV)
# Pick a slot deterministically from the shell PID so concurrent workers spread
# across the pool without needing a shared counter.
gpu=${GPUS[$(( $$ % ${#GPUS[@]} ))]}
out="$LOGROOT/${key}_${cname}_s${seed}.log"
echo "[$(date +%H:%M:%S) gpu$gpu] start $key $cname s$seed"
CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  "$PY" "$RUNNER" --variant eegnet --weighting equal \
    --dataset "$dataset" $dsargs $cargs \
    --normalization "$norm" --seed "$seed" --epochs ${V4_EPOCHS:-50} \
    --log_dir "$outdir" > "$out" 2>&1
if [ -f "$outdir/$rid.json" ]; then
  echo "[$(date +%H:%M:%S) gpu$gpu] done  $key $cname s$seed"
else
  echo "[$(date +%H:%M:%S) gpu$gpu] FAIL  $key $cname s$seed -> $out"
fi
