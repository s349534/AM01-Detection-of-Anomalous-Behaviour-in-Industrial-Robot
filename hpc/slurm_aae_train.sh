#!/bin/bash
#
# slurm_aae_train.sh — SLURM batch job for final AAE training (§4.2)
#
# Runs the final training with validated hyperparameters across 5 seeds
# (same seeds as slurm_ae_train.sh -> paired AE vs AAE comparison),
# saves the AAE checkpoint, and writes aae_final_metrics.csv.
#
# Usage:
#   SEEDS="42 123 7 5 17" ./hpc_connect.sh batch hpc/slurm_aae_train.sh
# ==============================================================================

# ── SLURM Directives ────────────────────────────────────────────────────────
#SBATCH --job-name=am01_aae_train
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=64GB
#SBATCH --output=logs/%x_%j.log
#SBATCH --error=logs/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --exclude=compute-5-11

# ── Environment ─────────────────────────────────────────────────────────────
set -euo pipefail
module purge 2>/dev/null || true
module load cuda 2>/dev/null || true

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export SCRATCH_PROJECT="am01"
# Keep `uv run` from re-syncing/building the project (no PyPI access on the cluster)
export UV_NO_SYNC=1
export PATH="/share/apps/miniconda3/bin:$HOME/.local/bin:$PATH"

echo "Allocated GPU (SLURM GRES): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# ── Working directory on scratch ────────────────────────────────────────────
SCRATCH_DIR="${SCRATCH:-${HOME}/scratch}"
mkdir -p "${SCRATCH_DIR}/${SCRATCH_PROJECT}"
cd "${SCRATCH_DIR}/${SCRATCH_PROJECT}"
mkdir -p logs

# ── Sync project code from home ─────────────────────────────────────────────
if [[ -d "${HOME}/am01_project" ]]; then
    rsync -a \
        --exclude='.venv/' \
        --exclude='.git/' \
        --exclude='__pycache__/' \
        --exclude='.ipynb_checkpoints/' \
        --exclude='*.pth' --exclude='*.pt' --exclude='*.ckpt' \
        "${HOME}/am01_project/" "${SCRATCH_DIR}/${SCRATCH_PROJECT}/"
    echo "Synced project to scratch."

    # Content-based re-sync of the sources (--checksum)
    rsync -a --checksum \
        --include='*/' --include='*.py' --include='*.yaml' --include='*.sh' --exclude='*' \
        "${HOME}/am01_project/src/" "${SCRATCH_DIR}/${SCRATCH_PROJECT}/src/"
    rsync -a --checksum \
        --include='*/' --include='*.yaml' --include='*.sh' --exclude='*' \
        "${HOME}/am01_project/config/" "${SCRATCH_DIR}/${SCRATCH_PROJECT}/config/"
    echo "Sources re-synced with --checksum."
fi

# ── Activate uv environment ─────────────────────────────────────────────────
unset VIRTUAL_ENV 2>/dev/null || true

if command -v uv &>/dev/null; then
    echo "--- Syncing frozen deps on scratch ---"
    uv sync --frozen --no-install-project --quiet
fi

# ── Preprocessing (always, like slurm_ae_train.sh) ───────────────────────────
# data/processed/ on scratch may be stale (e.g. 86-feature version): regenerate it
# so AE and AAE are trained on exactly the same preprocessed data.
uv run python -m src.data.preprocessing --config config/params_validated.yaml

# ── Phase 4.2: Final AAE training with validated HPs (5 seeds) ──────────────
SEEDS="${SEEDS:-42 123 7 5 17}"
# Remove AAE checkpoints of previous runs on scratch (e.g. other seeds)
rm -f reports/checkpoints/aae_final*.pth
echo "=== Phase 4.2: Final AAE training (seeds=${SEEDS}) ==="
uv run python -m src.models.train_aae \
    --config config/params_validated.yaml \
    --seeds ${SEEDS}

# ── Verify outputs ──────────────────────────────────────────────────────────
echo "=== Outputs ==="
ls -lh reports/checkpoints/aae_final.pth reports/tables/aae_final_metrics.csv reports/figures/aae_confusion_matrix.png 2>/dev/null || true

# ── Fetch results back to $HOME ─────────────────────────────────────────────
RESULTS_DIR="${SCRATCH_DIR}/${SCRATCH_PROJECT}"
HOME_PROJECT="${HOME}/am01_project"

# Debug: verify figures exist before sync ────────────────────────────────────
echo "=== Debug: figures on scratch ==="
ls -la "${RESULTS_DIR}/reports/figures/" 2>/dev/null || echo "No figures dir on scratch"

mkdir -p "${HOME_PROJECT}/reports/checkpoints" "${HOME_PROJECT}/reports/tables" \
         "${HOME_PROJECT}/reports/figures" "${HOME_PROJECT}/logs"

# No --ignore-existing: new results must overwrite stale ones
# --delete ensures stale artifacts are removed
# Use --info=progress2 for visibility, no head truncation
rsync -a --delete --info=progress2 \
    "${RESULTS_DIR}/reports/checkpoints/" "${HOME_PROJECT}/reports/checkpoints/"
rsync -a --delete --info=progress2 --exclude='chronological/' --exclude='control_w64/' --exclude='aae_latent/' \
    "${RESULTS_DIR}/reports/tables/" "${HOME_PROJECT}/reports/tables/"
rsync -a --delete --info=progress2 --exclude='chronological/' --exclude='control_w64/' --exclude='aae_latent/' \
    "${RESULTS_DIR}/reports/figures/" "${HOME_PROJECT}/reports/figures/"

# Sync processed data
rsync -a --delete --info=progress2 --include='*.npy' --include='*.pkl' --include='*.json' --exclude='*' \
    "${RESULTS_DIR}/data/processed/" "${HOME_PROJECT}/data/processed/"

# Log — SLURM writes to ~/jobs/logs/ (relative to sbatch submission dir), not to scratch
cp ~/jobs/logs/am01_aae_train_*.log "${HOME_PROJECT}/logs/" 2>/dev/null || true

# Debug: verify figures synced to home
echo "=== Debug: figures on home ==="
ls -la "${HOME_PROJECT}/reports/figures/" 2>/dev/null || echo "No figures dir on home"

echo "=== Results fetched to ${HOME_PROJECT}/reports/ ==="
echo "Job completed."
