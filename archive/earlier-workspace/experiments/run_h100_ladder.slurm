#!/bin/bash
#SBATCH --job-name=bci-ladder
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --export=NONE
#SBATCH --time=24:00:00
#SBATCH -o /cluster/USER/eeg-eval/logs/%x-%j.out
#SBATCH -e /cluster/USER/eeg-eval/logs/%x-%j.err

# The leakage severity ladder: 5 rungs x 3 seeds = 15 identities.
#
# Ordered by what the held-out subject exposes -- nothing, then signals, then
# labels, then labelled training trials:
#
#   L0 clean         leave-one-subject-out, selection on inner train trials
#   LA alignment     per-subject Euclidean Alignment  (signals, no labels)
#   L2 normalization scaler fitted including the held-out subject (signals, no labels)
#   L1 selection     checkpoint chosen on the held-out subject   (labels)
#   L3 split         pooled trials cut at random         (labelled training trials)
#
# LA is not a leak in the usual sense -- it is the standard cross-subject motor
# imagery transform, and it is on the ladder precisely because much of the
# published cross-subject literature uses it while still calling the result
# zero-calibration.
#
# Each rung differs from L0 in exactly one dimension, so the effects are
# attributable. All 12 run on ONE GPU of ONE node, sequentially, which is what
# makes the comparison free of the hardware boundary that confounded the
# previous evidence bundle. Do not "speed this up" by splitting rungs across
# nodes or GPU types.
#
# Set BASE_NORMALIZATION and EPOCHS/LR_SCHEDULE from whatever run_h100_reference
# selected, e.g.:
#   sbatch --export=ALL,BASE_NORMALIZATION=within_trial_global,EPOCHS=500,LR_SCHEDULE=cosine \
#          experiments/run_h100_ladder.slurm

set -Eeuo pipefail

PROJECT_ROOT=/cluster/USER/eeg-eval
ENV_PREFIX=/cluster/USER/conda_envs/eeg-eval
GDF_ROOT="${PROJECT_ROOT}/.cache/bciciv_2a"
LOG_DIR="${PROJECT_ROOT}/results/ladder_logs"

BASE_NORMALIZATION="${BASE_NORMALIZATION:-within_trial_global}"
EPOCHS="${EPOCHS:-500}"
LR_SCHEDULE="${LR_SCHEDULE:-cosine}"
PATIENCE="${PATIENCE:-${EPOCHS}}"
SEEDS="${SEEDS:-0 1 2}"

mkdir -p "${PROJECT_ROOT}/logs" "${LOG_DIR}"
cd "${PROJECT_ROOT}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "This script must be submitted through sbatch." >&2
    exit 2
fi

if ! command -v module >/dev/null 2>&1; then
    for module_init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
        if [[ -r "${module_init}" ]]; then
            source "${module_init}"
            break
        fi
    done
fi

module purge
module load anaconda3-2024.10-1
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY
unset http_proxy https_proxy all_proxy no_proxy
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job_id=${SLURM_JOB_ID} node=${SLURM_JOB_NODELIST}"
echo "base_normalization=${BASE_NORMALIZATION} epochs=${EPOCHS} schedule=${LR_SCHEDULE} seeds=${SEEDS}"
nvidia-smi --query-gpu=index,name --format=csv,noheader

# rung|legacy_loso|normalization|split_level|euclidean_alignment
RUNGS=(
    "L0-clean|0|${BASE_NORMALIZATION}|subject|0"
    "LA-alignment|0|${BASE_NORMALIZATION}|subject|1"
    "L2-normalization|0|pooled_all_subject_scaler|subject|0"
    "L1-selection|1|${BASE_NORMALIZATION}|subject|0"
    "L3-split|0|${BASE_NORMALIZATION}|trial|0"
)

failures=0
for spec in "${RUNGS[@]}"; do
    IFS='|' read -r rung legacy norm split align <<<"${spec}"
    for seed in ${SEEDS}; do
        extra=()
        if [[ "${legacy}" == "1" ]]; then
            extra+=(--legacy_loso)
        fi
        if [[ "${align}" == "1" ]]; then
            extra+=(--euclidean_alignment)
        fi
        echo "=== ${rung} seed=${seed} norm=${norm} split=${split} align=${align} ==="
        # paper_runner refuses to overwrite an existing log, so a requeued job
        # resumes by skipping identities that already completed.
        if ! python -u -m experiments.paper_runner \
                --variant eegnet \
                --weighting equal \
                --dataset BNCI2014_001 \
                --data-source official-gdf \
                --official-gdf-root "${GDF_ROOT}" \
                --normalization "${norm}" \
                --split_level "${split}" \
                --lr_schedule "${LR_SCHEDULE}" \
                --epochs "${EPOCHS}" \
                --patience "${PATIENCE}" \
                --seed "${seed}" \
                --log_dir "${LOG_DIR}" \
                "${extra[@]}"; then
            echo "[FAIL] ${rung} seed=${seed}" >&2
            failures=$((failures + 1))
        fi
    done
done

echo "=== ladder summary ==="
python - <<'PY'
import json, pathlib, statistics as st
from collections import defaultdict
root = pathlib.Path("/cluster/USER/eeg-eval/results/ladder_logs")
by_protocol = defaultdict(list)
for log in sorted(root.glob("*.json")):
    d = json.loads(log.read_text())
    p = d["protocol"]
    key = (p["selection_mode"], p["normalization_mode"],
           p.get("split_level", "subject"), bool(p.get("euclidean_alignment", False)))
    by_protocol[key].append(st.mean(v["main_accuracy"] for v in d["per_subject"].values()))
for key, accs in sorted(by_protocol.items()):
    sel, norm, split, align = key
    sd = st.pstdev(accs) if len(accs) > 1 else 0.0
    print(f"selection={sel:<20} norm={norm:<28} split={split:<8} align={int(align)} "
          f"acc={st.mean(accs):.4f} sd={sd:.4f} n_seeds={len(accs)}")
PY

if (( failures > 0 )); then
    echo "${failures} identities failed; the ladder is incomplete" >&2
    exit 1
fi
echo "ladder complete"
