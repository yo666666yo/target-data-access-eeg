#!/bin/bash
# Remaining BNCI2014_002 identities: L0, L2, L1, L3 (LA is already running).
#
# Concurrency is set from measurement, not guesswork. Each run holds every
# subject block plus a per-fold concatenated copy, about 11 GB resident, so the
# ceiling here is RAM rather than GPU: eight concurrent runs exhausted memory
# and starved the jobs already training. Five leaves headroom alongside the
# three LA runs still in flight, and this is a shared box whose load is mostly
# other people's work.
set -uo pipefail
cd /home/USER/eeg-eval
export PYTHONPATH=/home/USER/eeg-eval
P=/home/USER/eeg-eval/.venv/bin/python
# Cap the CPU thread pools: BNCI2014_002 trials are 2561 samples, so the CPU-side
# preprocessing is heavy enough that torch and numpy each open a pool sized to the
# whole machine. Five such jobs took 146 of 256 cores and ran 30 min per fold.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_NUM_THREADS=4
DATASET="${DATASET:-BNCI2014_002}"
OUTTAG="${OUTTAG:-002}"
OUT=/home/USER/eeg-eval/results/ladder_logs_${OUTTAG}
mkdir -p "$OUT" logs

GPUS=(0 7 3 4)
MAXPAR=5
BASE=outer_train_scaler
EPOCHS=50

# rung|legacy|normalization|split|align   (LA deliberately absent)
RUNGS=(
  "L0-clean|0|$BASE|subject|0"
  "L2-normalization|0|pooled_all_subject_scaler|subject|0"
  "L1-selection|1|$BASE|subject|0"
  "L3-split|0|$BASE|trial|0"
)

i=0
for spec in "${RUNGS[@]}"; do
  IFS='|' read -r rung legacy norm split align <<<"$spec"
  for seed in 0 1 2; do
    # paper_runner writes its log only on completion, so an existing log means
    # the identity is genuinely finished and can be skipped on a re-run.
    if compgen -G "$OUT/*_s${seed}__*" >/dev/null 2>&1 && \
       ls "$OUT"/*_s${seed}__* 2>/dev/null | grep -q "$( [ "$split" = trial ] && echo split-trial || echo "normalization-${norm}" )"; then
      echo "[skip] $rung seed=$seed already complete"; continue
    fi
    while (( $(jobs -rp | wc -l) >= MAXPAR )); do wait -n; done
    gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
    i=$((i+1))
    extra=()
    [ "$legacy" = "1" ] && extra+=(--legacy_loso)
    [ "$align" = "1" ] && extra+=(--euclidean_alignment)
    echo "[launch] gpu=$gpu $rung seed=$seed"
    CUDA_VISIBLE_DEVICES=$gpu nohup $P -u -m experiments.paper_runner \
      --variant eegnet --weighting equal --dataset "$DATASET" \
      --data-source moabb \
      --normalization "$norm" --split_level "$split" \
      --seed "$seed" --epochs "$EPOCHS" \
      --log_dir "$OUT" "${extra[@]}" \
      > "logs/${OUTTAG}_${rung}_s${seed}.out" 2>&1 &
  done
done
wait
echo "LADDER_DONE $DATASET"
