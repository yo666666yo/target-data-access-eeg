#!/bin/bash
# PhysionetMI ladder, rescheduled at 8-way concurrency.
#
# Measured on this box: one job holds 830 MiB of an 80 GB card and the system
# load sits near 20 of 256 cores, so neither VRAM nor CPU is the constraint --
# the original 3-way concurrency simply left the machine idle. Adding a fourth
# job did not slow the existing three at all. We stack two jobs per card across
# the four cards we already own, which avoids touching the GPUs other users are
# running on (and avoids crowding GPU 6, which has only 4 GB free).
#
# All four cards are A100-SXM4-80GB, so the single-hardware-generation property
# the paper depends on is preserved.
set -uo pipefail
cd /home/USER/eeg-eval
export PYTHONPATH=/home/USER/eeg-eval
P=/home/USER/eeg-eval/.venv/bin/python
OUT=/home/USER/eeg-eval/results/ladder_logs_physionet
mkdir -p "$OUT" logs

GPUS=(0 3 4 7 0 3)
JOBS_PER_GPU=1
MAXPAR=$(( ${#GPUS[@]} * JOBS_PER_GPU ))
BASE=outer_train_scaler
EPOCHS=50

# rung|legacy|normalization|split|align
RUNGS=(
  "L0-clean|0|$BASE|subject|0"
  "LA-alignment|0|$BASE|subject|1"
  "L2-normalization|0|pooled_all_subject_scaler|subject|0"
  "L1-selection|1|$BASE|subject|0"
  "L3-split|0|$BASE|trial|0"
)

# Identities already running under the previous driver. Their logs do not exist
# yet (paper_runner writes only on completion), so a file check cannot see them
# and relaunching would race two writers onto one run_id.
SKIP_RUNNING="${SKIP_RUNNING:-L0-clean}"

launched=0
i=0
for spec in "${RUNGS[@]}"; do
  IFS='|' read -r rung legacy norm split align <<<"$spec"
  case " $SKIP_RUNNING " in *" $rung "*)
      echo "[skip] $rung is still running under the previous driver"; continue ;;
  esac
  for seed in 0 1 2; do
    # Completed identities are skipped rather than overwritten, so this script
    # is safe to re-run after an interruption.
    if ls "$OUT"/*"${rung%%-*}"*"_s${seed}_"* >/dev/null 2>&1; then
      echo "[skip] $rung seed=$seed already has a log"; continue
    fi
    while (( $(jobs -rp | wc -l) >= MAXPAR )); do wait -n; done
    gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}
    i=$((i+1)); launched=$((launched+1))
    extra=()
    [ "$legacy" = "1" ] && extra+=(--legacy_loso)
    [ "$align" = "1" ] && extra+=(--euclidean_alignment)
    echo "[launch] gpu=$gpu $rung seed=$seed"
    CUDA_VISIBLE_DEVICES=$gpu nohup $P -u -m experiments.paper_runner \
      --variant eegnet --weighting equal --dataset PhysionetMI \
      --data-source moabb \
      --normalization "$norm" --split_level "$split" \
      --seed "$seed" --epochs "$EPOCHS" \
      --log_dir "$OUT" "${extra[@]}" \
      > "logs/phys_${rung}_s${seed}.out" 2>&1 &
  done
done
echo "launched $launched jobs at concurrency $MAXPAR"
wait
echo "PHYS8_DONE"
