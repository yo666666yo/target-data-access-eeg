#!/bin/bash
#SBATCH --job-name=bci-reference
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --export=NONE
#SBATCH --time=06:00:00
#SBATCH -o /cluster/USER/eeg-eval/logs/%x-%j.out
#SBATCH -e /cluster/USER/eeg-eval/logs/%x-%j.err

# Reference-strength control.
#
# The paper cannot claim anything about protocol leakage until its clean
# reference pipeline is credible. Local diagnosis showed the historical setting
# (50 epochs, StepLR(15, 0.5)) is budget-bound: the selected epoch clusters at
# 36-50 out of 50, and the schedule has already halved the rate three times by
# then. This job separates the two levers -- training budget and normalization
# -- so the ladder can be anchored on whichever clean configuration is strongest.
#
# Stage 1 sweeps budget/schedule at a fixed normalization.
# Stage 2 sweeps normalization at the historical budget, for comparability.
# Every configuration writes to its own log_dir, because run_id encodes protocol
# but NOT the training budget, so a shared directory would collide.

set -Eeuo pipefail

PROJECT_ROOT=/cluster/USER/eeg-eval
ENV_PREFIX=/cluster/USER/conda_envs/eeg-eval
GDF_ROOT="${PROJECT_ROOT}/.cache/bciciv_2a"
OUT_ROOT="${PROJECT_ROOT}/.scratch/reference"

mkdir -p "${PROJECT_ROOT}/logs" "${OUT_ROOT}"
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
nvidia-smi --query-gpu=index,name --format=csv,noheader

run_cell() {
    local tag="$1" norm="$2" epochs="$3" sched="$4" patience="$5" seed="$6"
    local out="${OUT_ROOT}/${tag}"
    # Resume-friendly: paper_runner refuses to overwrite an existing log, so a
    # requeued job skips cells that already finished instead of redoing them.
    if compgen -G "${out}/*.json" >/dev/null 2>&1; then
        echo "[skip] ${tag} already complete"
        return 0
    fi
    echo "[run ] ${tag} norm=${norm} epochs=${epochs} sched=${sched} seed=${seed}"
    python -u -m experiments.paper_runner \
        --variant eegnet \
        --weighting equal \
        --dataset BNCI2014_001 \
        --data-source official-gdf \
        --official-gdf-root "${GDF_ROOT}" \
        --normalization "${norm}" \
        --split_level subject \
        --lr_schedule "${sched}" \
        --epochs "${epochs}" \
        --patience "${patience}" \
        --seed "${seed}" \
        --log_dir "${out}"
}

echo "=== stage 1: training budget and schedule ==="
# patience is set to the full budget so early stopping cannot silently truncate
# the sweep; the selected epoch is still recorded per fold.
run_cell budget_e50_step    within_trial_global  50 step    10  0
run_cell budget_e200_cosine within_trial_global 200 cosine 200  0
run_cell budget_e500_cosine within_trial_global 500 cosine 500  0

echo "=== stage 2: normalization at the historical budget ==="
run_cell norm_within_trial        within_trial        50 step 10 0
run_cell norm_within_trial_global within_trial_global 50 step 10 0
run_cell norm_outer_train_scaler  outer_train_scaler  50 step 10 0

echo "=== summary ==="
python - <<'PY'
import json, pathlib, statistics as st
root = pathlib.Path("/cluster/USER/eeg-eval/.scratch/reference")
rows = []
for cell in sorted(root.iterdir()):
    for log in cell.glob("*.json"):
        d = json.loads(log.read_text())
        acc = [v["main_accuracy"] for v in d["per_subject"].values()]
        sel = [v.get("selected_epoch") for v in d["per_subject"].values()]
        cfg = d.get("config", {})
        rows.append((cell.name, st.mean(acc), st.pstdev(acc),
                     cfg.get("lr_schedule"), d.get("epochs") or cfg.get("num_epochs"),
                     max(x for x in sel if x is not None)))
for name, mean, sd, sched, ep, maxsel in rows:
    print(f"{name:<24} acc={mean:.4f} sd={sd:.4f} sched={sched} epochs={ep} max_selected_epoch={maxsel}")
PY

echo "reference sweep OK"
