#!/usr/bin/env bash
# Label control for the supervised arm: SUP with the target loss masked.
#
# The masked arm draws the held-out subject's available trials into the same
# batches at the same declared share as SUP, so the network sees their signals
# and the source draws per epoch fall by the same amount, but no target label
# reaches the loss.  SUP minus the masked arm is then the label gradient alone;
# analysis/label_control.py reads the results.
#
#   MASK  --target_supervised --target_label_mode masked   (the new arm)
#   SUP   --target_supervised                              (a repeat of the
#         main-grid arm under this source snapshot, to pair within snapshot
#         and to check that the default path still reproduces)
#
# SRC is not re-run: it never touches the available half, so the label mode
# cannot change it, and the analysis takes it from the main grid, as the
# calibration-budget analysis does.
#
# Queue order puts the PhysionetMI masked runs first (the longest, at several
# GPU-hours each), then the small datasets, then the optional PhysionetMI SUP
# repeat.  Jobs whose run log already exists are skipped, so the script can be
# re-launched after an interruption.
#
# Environment overrides:
#   PROJECT_ROOT  repository root (default: the checkout holding this script)
#   PY            python with the training stack (default: $ROOT/.venv/bin/python)
#   BCI2A_ROOT    official BCI IV 2a archives (default: $ROOT/.cache/bciciv_2a)
#   LC_GPUS       GPU ids to use (default "0 1 2 3")
#   LC_NSLOTS     concurrent jobs (default 4)
#   LC_SEEDS      seeds (default "0 1 2")
#   LC_ONLY       datasets to run, any of "physionet 2a 002" (default all)
#   LC_RERUN_SUP_PHYSIONET=1  also repeat SUP on PhysionetMI (off by default)
#   LC_DRY_RUN=1  print the queue and exit without launching anything

set -u

ROOT=${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PY:-$ROOT/.venv/bin/python}
RUNNER=$ROOT/experiments/paper_runner.py
BCI2A_ROOT=${BCI2A_ROOT:-$ROOT/.cache/bciciv_2a}
GPU_POOL=${LC_GPUS:-"0 1 2 3"}
NSLOTS=${LC_NSLOTS:-4}
SEEDS=${LC_SEEDS:-"0 1 2"}
ONLY=${LC_ONLY:-"physionet 2a 002"}
NORM=outer_train_scaler
LOGROOT=$ROOT/logs/label_control
mkdir -p "$LOGROOT"

# key|dataset|extra runner args|result dir
DATASETS=(
  "physionet|PhysionetMI||$ROOT/results/v4_mask_physionet"
  "2a|BNCI2014_001|--data-source official-gdf --official-gdf-root $BCI2A_ROOT|$ROOT/results/v4_mask_2a"
  "002|BNCI2014_002||$ROOT/results/v4_mask_002"
)

# Lower runs first.
priority() {
  case "$1|$2" in
    physionet\|MASK) echo 0 ;;
    *\|MASK)         echo 1 ;;
    physionet\|SUP)  echo 3 ;;
    *)               echo 2 ;;
  esac
}

QUEUE=$LOGROOT/queue.txt
: > "$QUEUE"
NQ=0
for ds in "${DATASETS[@]}"; do
  IFS='|' read -r key dataset dsargs outdir <<< "$ds"
  printf '%s\n' $ONLY | grep -qx "$key" || continue
  mkdir -p "$outdir"
  for arm in MASK SUP; do
    if [ "$arm" = "SUP" ] && [ "$key" = "physionet" ] \
        && [ "${LC_RERUN_SUP_PHYSIONET:-0}" != "1" ]; then
      continue
    fi
    case $arm in
      MASK) cargs="--target_supervised --target_label_mode masked"; mode=masked ;;
      SUP)  cargs="--target_supervised"; mode=supervised ;;
    esac
    for seed in $SEEDS; do
      rid=$(PYTHONPATH="$ROOT" "$PY" -c '
import sys
from experiments.schema import build_run_id, protocol_id_v4
dataset, seed, norm, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
print(build_run_id("eegnet", "equal", dataset, seed, protocol_id_v4(
    False, True, norm, False, target_label_mode=mode)))
' "$dataset" "$seed" "$NORM" "$mode") || { echo "[error] cannot build run id"; exit 1; }
      if [ -f "$outdir/$rid.json" ]; then
        echo "[skip] $key $arm s$seed"
        continue
      fi
      printf '%s|%s|%s|%s|%s|%s|%s|%s|%s\n' \
        "$(priority "$key" "$arm")" "$key" "$arm" "$seed" "$dataset" \
        "$dsargs" "$cargs" "$outdir" "$rid" >> "$QUEUE"
      NQ=$((NQ + 1))
    done
  done
done

sort -t'|' -k1,1n -o "$QUEUE" "$QUEUE"
echo "[plan] $NQ job(s) across $NSLOTS slot(s) on GPUs: $GPU_POOL"
[ "$NQ" -eq 0 ] && exit 0
if [ "${LC_DRY_RUN:-0}" = "1" ]; then
  cut -d'|' -f2-4,9 "$QUEUE" | tr '|' ' '
  exit 0
fi

cat > "$LOGROOT/run_one.sh" <<'ONEEOF'
#!/usr/bin/env bash
set -u
IFS='|' read -r _ key arm seed dataset dsargs cargs outdir rid <<< "$1"
GPUS=($LC_GPU_POOL)
gpu=${GPUS[$(( $$ % ${#GPUS[@]} ))]}
out="$LC_LOGROOT/${key}_${arm}_s${seed}.log"
echo "[$(date +%H:%M:%S) gpu$gpu] start $key $arm s$seed"
CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  "$LC_PY" "$LC_RUNNER" --variant eegnet --weighting equal \
    --dataset "$dataset" $dsargs $cargs \
    --normalization outer_train_scaler --seed "$seed" --epochs 50 \
    --log_dir "$outdir" > "$out" 2>&1
if [ -f "$outdir/$rid.json" ]; then
  echo "[$(date +%H:%M:%S) gpu$gpu] done  $key $arm s$seed"
else
  echo "[$(date +%H:%M:%S) gpu$gpu] FAIL  $key $arm s$seed -> $out"
fi
ONEEOF
chmod +x "$LOGROOT/run_one.sh"

export LC_GPU_POOL="$GPU_POOL" LC_LOGROOT="$LOGROOT" LC_PY="$PY" LC_RUNNER="$RUNNER"
xargs -a "$QUEUE" -d '\n' -I{} -P "$NSLOTS" "$LOGROOT/run_one.sh" {}
echo "[all done] $(date)"
echo "next: $PY $ROOT/analysis/label_control.py"
