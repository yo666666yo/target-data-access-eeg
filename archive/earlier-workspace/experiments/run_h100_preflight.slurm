#!/bin/bash
#SBATCH --job-name=bci-preflight
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --export=NONE
#SBATCH --time=00:30:00
#SBATCH -o /cluster/USER/eeg-eval/logs/%x-%j.out
#SBATCH -e /cluster/USER/eeg-eval/logs/%x-%j.err

# Preflight gate. Proves CUDA, the official-GDF data contract, and one real
# training fold before any full matrix is queued on a contended partition.

set -Eeuo pipefail

PROJECT_ROOT=/cluster/USER/eeg-eval
ENV_PREFIX=/cluster/USER/conda_envs/eeg-eval
GDF_ROOT="${PROJECT_ROOT}/.cache/bciciv_2a"

mkdir -p "${PROJECT_ROOT}/logs"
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

# Compute nodes have no external network. Make that explicit so nothing hangs
# on a silent download attempt instead of failing fast.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY
unset http_proxy https_proxy all_proxy no_proxy
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job_id=${SLURM_JOB_ID}"
echo "node=${SLURM_JOB_NODELIST}"
echo "partition=${SLURM_JOB_PARTITION}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "python=$(command -v python)"

python --version
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

echo "=== [1/3] CUDA reachable inside the allocation ==="
python - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside the Slurm allocation")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY

echo "=== [2/3] official GDF contract holds for all 9 subjects ==="
python - <<PY
from experiments.official_bciciv_2a import OfficialBCICIV2aSource
src = OfficialBCICIV2aSource("${GDF_ROOT}")
prov = src.provenance()
print("source_sha256:", prov["source_sha256"])
for archive in prov["archives"]:
    print("  archive:", archive["name"], archive["bytes"], archive["sha256"][:16])
X, y, _ = src.get_data(list(range(1, 10)))
print("pooled trials:", X.shape, "labels:", sorted(set(y.tolist())))
assert X.shape == (5184, 22, 1001), f"unexpected trial tensor {X.shape}"
PY

echo "=== [3/3] one real training fold end to end ==="
python -u -m experiments.paper_runner \
    --variant eegnet \
    --weighting equal \
    --dataset BNCI2014_001 \
    --data-source official-gdf \
    --official-gdf-root "${GDF_ROOT}" \
    --normalization within_trial_global \
    --split_level subject \
    --seed 0 \
    --epochs 5 \
    --max_subjects 2 \
    --log_dir "${PROJECT_ROOT}/.scratch/preflight" \
    --overwrite

echo "preflight OK"
