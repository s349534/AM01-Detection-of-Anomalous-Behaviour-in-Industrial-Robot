#!/bin/bash
#
# slurm_ae_control_w64.sh — CONTROL ABLATION: AE with the AAE's window (W=64)
#
# The main comparison uses each model's validated configuration
# (AE: W=32, latent=8 | AAE: W=64, latent=8). This job trains the AE with
# W=64 and latent=8, i.e. the AAE architecture without the discriminator,
# so AE vs AAE can also be compared at the SAME window: the only difference
# left is the adversarial term. latent=8 is also the AE's own best latent at
# W=64 in validation_results_ae.csv (config W=64/latent=8).
#
# Same preprocessing command as the main jobs -> identical scaler/data as the
# AAE final training. Runs in its own scratch dir (${SCRATCH}/am01_ctrl),
# main results untouched. Results go to:
#   ~/am01_project/reports/tables/control_w64/   (ae_final_metrics.csv)
#   ~/am01_project/reports/figures/control_w64/  (confusion matrix)
#
# Usage:
#   ./hpc_connect.sh batch hpc/slurm_ae_control_w64.sh
#   SEEDS="42 123 7" ./hpc_connect.sh batch hpc/slurm_ae_control_w64.sh
# ==============================================================================

# ── SLURM Directives ────────────────────────────────────────────────────────
#SBATCH --job-name=am01_ctrl
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00              # 7 seeds x ~130 s (~15-20 min expected)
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
export SCRATCH_PROJECT="am01_ctrl"
export UV_NO_SYNC=1
export PATH="/share/apps/miniconda3/bin:$HOME/.local/bin:$PATH"

echo "Allocated GPU (SLURM GRES): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
# Same 7 seeds as the main AE/AAE final training
SEEDS="${SEEDS:-42 123 7 5 17 99 2024}"
echo "SEEDS: ${SEEDS}"

# ── Working directory on scratch (separate from the main am01 dir) ──────────
SCRATCH_DIR="${SCRATCH:-${HOME}/scratch}"
WORK="${SCRATCH_DIR}/${SCRATCH_PROJECT}"
mkdir -p "${WORK}"
cd "${WORK}"

rsync -a --delete \
    --exclude='.venv/' --exclude='.git/' --exclude='__pycache__/' \
    --exclude='.ipynb_checkpoints/' \
    --exclude='*.pth' --exclude='*.pt' --exclude='*.ckpt' \
    --exclude='reports/' --exclude='data/processed/' --exclude='logs/' \
    "${HOME}/am01_project/" "${WORK}/"
mkdir -p logs reports/tables reports/figures reports/checkpoints data/processed
echo "Synced project to ${WORK}."

unset VIRTUAL_ENV 2>/dev/null || true
# Reuse the venv of the main scratch dir (already synced by the other jobs)
MAIN_VENV="${SCRATCH_DIR}/am01/.venv"
if [[ -d "${MAIN_VENV}" ]]; then
    export UV_PROJECT_ENVIRONMENT="${MAIN_VENV}"
    echo "Using venv ${MAIN_VENV}"
elif command -v uv &>/dev/null; then
    echo "--- Syncing frozen deps on scratch ---"
    uv sync --frozen --no-install-project --quiet
fi

# ── Preprocessing: SAME command as slurm_ae_train.sh / slurm_aae_train.sh ───
uv run python -m src.data.preprocessing --config config/params_validated.yaml

# ── Config: validated params, AE window and latent set to the AAE ones ──────
uv run python - <<'PY'
import yaml
with open("config/params_validated.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
aae_w = (cfg.get("aae") or {}).get("data", {}).get("window_size", cfg["data"]["window_size"])
cfg["data"]["window_size"] = int(aae_w)
# latent_dim is shared by AE and AAE (the AAE inherits model.latent_dim)
cfg.get("aae", {}).pop("data", None)
with open("config/params_control_w64.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("params_control_w64.yaml: AE W=%s latent=%s (AAE architecture without discriminator)"
      % (cfg["data"]["window_size"], cfg["model"]["latent_dim"]))
assert cfg["data"]["window_size"] == 64, "expected the AAE window W=64"
PY

# ── AE training with W=64 (same seeds as the main runs) ─────────────────────
echo "=== Control: AE training at W=64 (seeds=${SEEDS}) ==="
uv run python -m src.models.train_ae --config config/params_control_w64.yaml --seeds ${SEEDS}

# ── Copy results to home (separate subfolders, main results untouched) ──────
HOME_PROJECT="${HOME}/am01_project"
OUT_TABLES="${HOME_PROJECT}/reports/tables/control_w64"
OUT_FIGS="${HOME_PROJECT}/reports/figures/control_w64"
mkdir -p "${OUT_TABLES}" "${OUT_FIGS}" "${HOME_PROJECT}/logs"

cp reports/tables/ae_final_metrics.csv "${OUT_TABLES}/"
cp config/params_control_w64.yaml "${OUT_TABLES}/"
cp reports/figures/ae_confusion_matrix.png "${OUT_FIGS}/" 2>/dev/null || true
cp ~/jobs/logs/am01_ctrl_*.log "${HOME_PROJECT}/logs/" 2>/dev/null || true

echo "=== Results ==="
ls -la "${OUT_TABLES}" "${OUT_FIGS}"
echo "Job completed."
