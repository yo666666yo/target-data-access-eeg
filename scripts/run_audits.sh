#!/usr/bin/env bash
# Control audit of the five conditions on each dataset, run before any of the
# extended runs (results/extended/PLAN.md).  It also builds the decoded-trial
# cache for this source snapshot, so the queued runs do not all decode at once.
#
#   scripts/run_audits.sh
#
# Arguments go through job files (scripts/job.py), so the process table shows
# no dataset names.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-/home/USER/eeg-eval/.venv/bin/python}
DATA=${DATA:-/home/USER/eeg-eval/data}
A=$ROOT/results/extended/audit
mkdir -p "$A/jobs"
export MNE_DATA=$DATA MNE_DATASETS_BNCI_PATH=$DATA MNE_DATASETS_EEGBCI_PATH=$DATA
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8

GDF="--data-source official-gdf --official-gdf-root $ROOT/.cache/bciciv_2a"
i=0
while IFS='|' read -r name args; do
  i=$((i + 1))
  job=$A/jobs/$i.args
  printf -- '--entry=experiments/verify_controls.py %s --out %s\n' \
    "$args" "$A/$name.json" > "$job"
  "$PY" "$ROOT/scripts/job.py" "$job" > "$A/$name.out" 2>&1 &
done <<EOF
a1|--dataset BNCI2014_001 $GDF
a2|--dataset BNCI2014_002
a3|--dataset PhysionetMI
a4|--dataset BNCI2014_001 $GDF --target_sample_weight 0.156
a5|--dataset PhysionetMI --target_sample_weight 0.012
EOF
wait
for f in "$A"/a*.out; do
  printf '%s: %s\n' "$(basename "$f" .out)" "$(grep -E '^(PASS|.*ControlViolation)' "$f" | head -1)"
done
