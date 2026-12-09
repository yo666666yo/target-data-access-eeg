#!/bin/bash
# Leakage severity ladder, 5 rungs x 3 seeds = 15 identities.
# Pinned to the idle GPUs on this shared box; all are A100-SXM4-80GB, so the
# comparison stays within one hardware generation on one node.
set -uo pipefail
cd /home/USER/eeg-eval
export PYTHONPATH=/home/USER/eeg-eval
P=/home/USER/eeg-eval/.venv/bin/python
GDF=/home/USER/eeg-eval/.cache/bciciv_2a
OUT=/home/USER/eeg-eval/results/ladder_logs_weakbase
mkdir -p "$OUT"

GPUS=(0 3 4)
BASE=within_trial
EPOCHS=50

# rung|legacy|normalization|split|align
RUNGS=(
  "L0-clean|0|$BASE|subject|0"
  "LA-alignment|0|$BASE|subject|1"
  "L2-normalization|0|pooled_all_subject_scaler|subject|0"
  "L1-selection|1|$BASE|subject|0"
  "L3-split|0|$BASE|trial|0"
)

i=0
for spec in "${RUNGS[@]}"; do
  IFS="|" read -r rung legacy norm split align <<<"$spec"
  for seed in 0 1 2; do
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}
    i=$((i+1))
    extra=()
    [ "$legacy" = "1" ] && extra+=(--legacy_loso)
    [ "$align" = "1" ] && extra+=(--euclidean_alignment)
    CUDA_VISIBLE_DEVICES=$gpu nohup $P -u -m experiments.paper_runner \
      --variant eegnet --weighting equal --dataset BNCI2014_001 \
      --data-source official-gdf --official-gdf-root "$GDF" \
      --normalization "$norm" --split_level "$split" \
      --seed "$seed" --epochs "$EPOCHS" \
      --log_dir "$OUT" --overwrite "${extra[@]}" \
      > "/home/USER/eeg-eval/logs/${rung}_s${seed}.out" 2>&1 &
    # Three at a time: one per idle GPU.
    if (( i % ${#GPUS[@]} == 0 )); then wait; fi
  done
done
wait
echo "LADDER_DONE"
