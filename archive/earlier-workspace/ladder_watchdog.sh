#!/bin/bash
# Self-pacing driver for the remaining PhysionetMI ladder identities.
#
# This box is shared and its load is dominated by other users. Measured
# behaviour: at load ~70 a fold takes 60-95 s, at load ~275 it takes 185-650 s,
# and adding our own concurrency under high external load slows every one of
# our runs rather than speeding the set up (each fold concatenates ~2.3 GB, so
# the binding resource is memory bandwidth, not CPU time or GPU).
#
# So concurrency is chosen from the observed load rather than fixed, and the
# script simply waits when the machine is busy. It exits once all fifteen
# identities have a completed log.
set -uo pipefail
cd /home/USER/eeg-eval
export PYTHONPATH=/home/USER/eeg-eval
P=/home/USER/eeg-eval/.venv/bin/python
OUT=/home/USER/eeg-eval/results/ladder_logs_physionet
STATUS=/home/USER/eeg-eval/logs/watchdog_status.txt
mkdir -p "$OUT" logs

GPUS=(0 7 3 4)
EPOCHS=50
BASE=within_trial_global
PROTO=cross-subject-loso-v2
INTERVAL=${INTERVAL:-600}

# rung|legacy|normalization|split|align|log-suffix
RUNGS=(
  "L0-clean|0|$BASE|subject|0|selection-inner_train_trials-normalization-$BASE"
  "LA-alignment|0|$BASE|subject|1|selection-inner_train_trials-normalization-$BASE-align-euclidean"
  "L2-normalization|0|pooled_all_subject_scaler|subject|0|selection-inner_train_trials-normalization-pooled_all_subject_scaler"
  "L1-selection|1|$BASE|subject|0|selection-heldout_subject-normalization-$BASE"
  "L3-split|0|$BASE|trial|0|selection-inner_train_trials-normalization-$BASE-split-trial"
)

# Concurrency ceiling as a function of external load. Three is the only level
# observed to make steady progress on a busy machine.
target_concurrency() {
  local load; load=$(awk '{printf "%d", $1}' /proc/loadavg)
  if   (( load < 80  )); then echo 6
  elif (( load < 150 )); then echo 4
  else                        echo 3
  fi
}

# An identity is "in flight" if a process carries its exact parameter set;
# paper_runner writes its log only on completion, so a file check alone would
# relaunch a running job and race two writers onto one run_id.
is_running() {
  local seed="$1" norm="$2" split="$3" align="$4" legacy="$5" pid cmd
  for pid in $(pgrep -f "dataset PhysionetMI" 2>/dev/null); do
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue
    [[ "$cmd" == *"--seed $seed "* ]] || continue
    [[ "$cmd" == *"--normalization $norm "* ]] || continue
    [[ "$cmd" == *"--split_level $split "* ]] || continue
    if [ "$align" = 1 ]; then [[ "$cmd" == *euclidean_alignment* ]] || continue
    else                      [[ "$cmd" == *euclidean_alignment* ]] && continue; fi
    if [ "$legacy" = 1 ]; then [[ "$cmd" == *legacy_loso* ]] || continue
    else                       [[ "$cmd" == *legacy_loso* ]] && continue; fi
    return 0
  done
  return 1
}

while :; do
  done_n=0; run_n=0; launched=0
  target=$(target_concurrency)
  # pgrep -c prints 0 and also exits non-zero when nothing matches, so a
  # "|| echo 0" fallback would append a second line and break arithmetic.
  running=$(pgrep -cf "dataset PhysionetMI" 2>/dev/null | tr -dc "0-9")
  running=${running:-0}

  for spec in "${RUNGS[@]}"; do
    IFS='|' read -r rung legacy norm split align suffix <<<"$spec"
    for seed in 0 1 2; do
      log="$OUT/eegnet_equal_PhysionetMI_s${seed}__${PROTO}-${suffix}.json"
      if [ -s "$log" ]; then done_n=$((done_n+1)); continue; fi
      if is_running "$seed" "$norm" "$split" "$align" "$legacy"; then
        run_n=$((run_n+1)); continue
      fi
      (( running >= target )) && continue
      gpu=${GPUS[$(( (done_n + run_n + launched) % ${#GPUS[@]} ))]}
      extra=()
      [ "$legacy" = 1 ] && extra+=(--legacy_loso)
      [ "$align"  = 1 ] && extra+=(--euclidean_alignment)
      CUDA_VISIBLE_DEVICES=$gpu nohup "$P" -u -m experiments.paper_runner \
        --variant eegnet --weighting equal --dataset PhysionetMI \
        --data-source moabb \
        --normalization "$norm" --split_level "$split" \
        --seed "$seed" --epochs "$EPOCHS" \
        --log_dir "$OUT" "${extra[@]}" \
        > "logs/phys_${rung}_s${seed}.out" 2>&1 &
      disown
      running=$((running+1)); launched=$((launched+1))
      echo "$(date '+%F %T') launch gpu=$gpu $rung seed=$seed" >> logs/watchdog.log
    done
  done

  {
    echo "updated   $(date '+%F %T')"
    echo "complete  $done_n/15"
    echo "running   $run_n"
    echo "load      $(cut -d' ' -f1-3 /proc/loadavg)  target_concurrency=$target"
    echo "launched_this_tick $launched"
  } > "$STATUS"

  if (( done_n >= 15 )); then
    echo "$(date '+%F %T') all 15 identities complete" >> logs/watchdog.log
    exit 0
  fi
  sleep "$INTERVAL"
done
