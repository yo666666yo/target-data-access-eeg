#!/usr/bin/env bash
# Work a queue of runner jobs with a fixed number of worker slots per GPU.
#
#   scripts/run_queue.sh QUEUE "GPU list" SLOTS_PER_GPU
#
# Each queue line is  name|log_dir|runner arguments  (log_dir relative to the
# repository root).  A worker takes one line at a time under a lock, so jobs go
# to whichever slot frees up first instead of being striped in advance:
# PhysionetMI jobs run an order of magnitude longer than the others, so the
# queue should list them first.  The runner refuses to overwrite an existing
# log, so re-running a queue repeats only the jobs that have no log yet.
#
# The machine is shared, so two things are kept out of view:
#   * the runner's flags are written to a job file and run through
#     scripts/job.py, so the process table shows a hashed job file only;
#   * the data location reaches MNE and MOABB through environment variables,
#     which other users cannot read, instead of the account-wide MNE config.
# Pick GPUs with free memory and keep SLOTS_PER_GPU small: one EEGNet job
# needs a few GB of GPU memory and four CPU threads.

set -u

QUEUE=$(readlink -f "$1")
read -r -a GPUS <<< "$2"
PER=${3:-2}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-/home/USER/eeg-eval/.venv/bin/python}
DATA=${DATA:-/home/USER/eeg-eval/data}
OUT=$(dirname "$QUEUE")/out
JOBS=$(dirname "$QUEUE")/jobs
LOCK=$QUEUE.lock
mkdir -p "$OUT" "$JOBS"
: > "$LOCK"

export MNE_DATA=$DATA MNE_DATASETS_BNCI_PATH=$DATA MNE_DATASETS_EEGBCI_PATH=$DATA

next_job() {
  flock "$LOCK" bash -c \
    'l=$(head -n 1 "$1"); if [ -n "$l" ]; then sed -i 1d "$1"; fi; printf "%s" "$l"' \
    _ "$QUEUE"
}

worker() {
  local gpu=$1 slot=$2 line name logdir args rc job
  while line=$(next_job) && [ -n "$line" ]; do
    IFS='|' read -r name logdir args <<< "$line"
    mkdir -p "$ROOT/$logdir"
    job=$JOBS/$(printf '%s' "$name" | md5sum | cut -c1-10).args
    printf '%s --log_dir %s\n' "$args" "$ROOT/$logdir" > "$job"
    echo "[$(date '+%m-%d %H:%M:%S') gpu$gpu.$slot] start $name"
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      NUMEXPR_NUM_THREADS=4 \
      "$PY" "$ROOT/scripts/job.py" "$job" > "$OUT/$name.out" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
      echo "[$(date '+%m-%d %H:%M:%S') gpu$gpu.$slot] done  $name"
    else
      echo "[$(date '+%m-%d %H:%M:%S') gpu$gpu.$slot] FAIL($rc) $name -> $OUT/$name.out"
    fi
  done
}

echo "[plan] $(wc -l < "$QUEUE") job(s), GPUs ${GPUS[*]}, $PER slot(s) each"
for g in "${GPUS[@]}"; do
  for k in $(seq 1 "$PER"); do
    worker "$g" "$k" &
  done
done
wait
echo "[all done] $(date)"
