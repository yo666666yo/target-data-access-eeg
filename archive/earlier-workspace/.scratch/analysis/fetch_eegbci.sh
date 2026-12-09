#!/bin/bash
# Parallel fetch of exactly the runs MOABB PhysionetMI needs.
#
# MOABB pulls runs [1,2] (baseline) + [4,8,12] (hands) + [6,10,14] (feet) --
# 8 of the 14 recorded runs per subject. Its own loader fetches them one file
# at a time, and a single connection to physionet.org sustains only ~110 KB/s
# from here, so 872 sequential files take most of a day. Aggregate throughput
# saturates near 290 KB/s, which 8 concurrent transfers already reach.
set -u
BASE=https://physionet.org/files/eegmmidb/1.0.0
DEST=/home/USER/mne_data/MNE-eegbci-data/files/eegmmidb/1.0.0
RUNS="01 02 04 06 08 10 12 14"
CONCURRENCY=8

mkdir -p "$DEST"
queue=()
for s in $(seq -w 1 109); do
  subj="S$s"
  for r in $RUNS; do
    # An earlier partial run left files in place; skip anything already
    # present and non-empty rather than refetching the whole set.
    [ -s "$DEST/$subj/${subj}R${r}.edf" ] || queue+=("$subj|$r")
  done
done
echo "to fetch: ${#queue[@]} files"

i=0
for item in "${queue[@]}"; do
  IFS="|" read -r subj run <<<"$item"
  mkdir -p "$DEST/$subj"
  (
    curl -sS --max-time 300 --retry 3 --retry-delay 2 -f \
         -o "$DEST/$subj/${subj}R${run}.edf" \
         "$BASE/$subj/${subj}R${run}.edf" \
      || { echo "FAIL $subj R$run"; rm -f "$DEST/$subj/${subj}R${run}.edf"; }
  ) &
  i=$((i+1))
  if (( i % CONCURRENCY == 0 )); then wait; echo "progress $i/${#queue[@]}"; fi
done
wait
echo "have: $(find "$DEST" -name "*.edf" -size +0 | wc -l) files"
echo "FETCH_DONE"
