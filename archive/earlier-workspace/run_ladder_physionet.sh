#!/bin/bash
# The same five-rung ladder on PhysionetMI.
#
# 105 usable subjects against 2a's nine, which is the point: paired intervals
# scale with sqrt(n_subjects), so this is what tightens the split rung's
# interval from [+2.4,+21.6] into something a reviewer can act on. Data comes
# from MOABB here rather than an official archive, so these runs are tagged
# into their own log directory and never mixed with the 2a manifest.
set -uo pipefail
cd /home/USER/eeg-eval
export PYTHONPATH=/home/USER/eeg-eval
P=/home/USER/eeg-eval/.venv/bin/python
OUT=/home/USER/eeg-eval/results/ladder_logs_physionet
mkdir -p "$OUT" logs

GPUS=(0 3 4)
BASE=within_trial_global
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
      --variant eegnet --weighting equal --dataset PhysionetMI \
      --data-source moabb \
      --normalization "$norm" --split_level "$split" \
      --seed "$seed" --epochs "$EPOCHS" \
      --log_dir "$OUT" --overwrite "${extra[@]}" \
      > "logs/phys_${rung}_s${seed}.out" 2>&1 &
    if (( i % ${#GPUS[@]} == 0 )); then wait; fi
  done
done
wait
echo "PHYSIONET_LADDER_DONE"
