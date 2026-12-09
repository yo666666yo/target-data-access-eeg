#!/bin/bash
# Ladder v3: every rung scores the same reserved test trials of one held-out
# subject, so the arms are comparable on the same statistical object. The base
# normalization is the flat outer-train scaler, which makes POOL differ from
# CLEAN in fit scope alone.
#
# Usage: DATASET=<name> SOURCE=<moabb|official-gdf> OUTTAG=<tag> bash run_v3.sh
set -uo pipefail
cd /home/USER/eeg-eval
export PYTHONPATH=/home/USER/eeg-eval
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

DATASET="${DATASET:?set DATASET}"
SOURCE="${SOURCE:-moabb}"
OUTTAG="${OUTTAG:?set OUTTAG}"
OUT="/home/USER/eeg-eval/results/ladder_v3_${OUTTAG}"
P=/home/USER/eeg-eval/.venv/bin/python
GDF=/home/USER/eeg-eval/.cache/bciciv_2a
BASE=outer_train_scaler
EPOCHS=50
GPUS=(0 7 3 4)
MAXPAR=4

mkdir -p "$OUT" logs

# rung|legacy_loso|normalization|split_level|euclidean_alignment
RUNGS=(
  "CLEAN|0|$BASE|subject|0"
  "ALIGN|0|$BASE|subject|1"
  "POOL|0|pooled_all_subject_scaler|subject|0"
  "SEL|1|$BASE|subject|0"
  "SPLIT|0|$BASE|trial|0"
)

i=0
for spec in "${RUNGS[@]}"; do
  IFS='|' read -r rung legacy norm split align <<<"$spec"
  for seed in 0 1 2; do
    while (( $(jobs -rp | wc -l) >= MAXPAR )); do wait -n; done
    gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
    i=$((i+1))
    extra=()
    [ "$legacy" = "1" ] && extra+=(--legacy_loso)
    [ "$align" = "1" ] && extra+=(--euclidean_alignment)
    [ "$SOURCE" = "official-gdf" ] && extra+=(--official-gdf-root "$GDF")
    echo "[launch] gpu=$gpu $DATASET $rung seed=$seed"
    CUDA_VISIBLE_DEVICES=$gpu nohup $P -u -m experiments.paper_runner \
      --variant eegnet --weighting equal --dataset "$DATASET" \
      --data-source "$SOURCE" --normalization "$norm" --split_level "$split" \
      --seed "$seed" --epochs "$EPOCHS" --log_dir "$OUT" "${extra[@]}" \
      > "logs/v3_${OUTTAG}_${rung}_s${seed}.out" 2>&1 &
  done
done
wait
echo "V3_DONE $DATASET -> $OUT"
