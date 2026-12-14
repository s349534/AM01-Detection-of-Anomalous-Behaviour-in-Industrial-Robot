#!/bin/bash
#
# slurm_aae_latent.sh — COMPARISON: the colleague's AAE configuration (main, b8e26ae)
# trained in THIS pipeline, on the same 7 seeds as the main runs.
#
# Colleague's AAE (config/params_validated.yaml on main):
#   - latent-space discriminator (Makhzani: MLP [16, 8] on z vs N(0, I), BCE)
#   - W=64, latent_dim=16
#   - loss and anomaly score: MAE
#   - adversarial_weight=0.02, discriminator_lr_factor=0.1
#   - Adam betas (0.5, 0.999) for the generator too
#   - early stopping patience 15
# Everything else is this branch's pipeline (same data, split, preprocessing,
# grad clip 1.0, threshold calibration, seeds), so the result is directly
# comparable with the output-space AAE (reports/tables/aae_final_metrics.csv).
#
# Runs in its own scratch dir (${SCRATCH}/am01_latent), main results untouched:
#   ~/am01_project/reports/tables/aae_latent/   (aae_final_metrics.csv)
#   ~/am01_project/reports/figures/aae_latent/  (confusion matrix)
#
# Usage:
#   ./hpc_connect.sh batch hpc/slurm_aae_latent.sh
#   SEEDS="42 123 7" ./hpc_connect.sh batch hpc/slurm_aae_latent.sh
# ==============================================================================

# ── SLURM Directives ────────────────────────────────────────────────────────
#SBATCH --job-name=am01_latent
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00              # 7 seeds x up to 300 epochs (~30-45 min expected)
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
export SCRATCH_PROJECT="am01_latent"
export UV_NO_SYNC=1
export PATH="/share/apps/miniconda3/bin:$HOME/.local/bin:$PATH"

echo "Allocated GPU (SLURM GRES): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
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
MAIN_VENV="${SCRATCH_DIR}/am01/.venv"
if [[ -d "${MAIN_VENV}" ]]; then
    export UV_PROJECT_ENVIRONMENT="${MAIN_VENV}"
    echo "Using venv ${MAIN_VENV}"
elif command -v uv &>/dev/null; then
    echo "--- Syncing frozen deps on scratch ---"
    uv sync --frozen --no-install-project --quiet
fi

# ── Preprocessing: SAME command as the main jobs (identical data/scaler) ────
uv run python -m src.data.preprocessing --config config/params_validated.yaml

# ── Config: this pipeline + the colleague's AAE hyperparameters ─────────────
uv run python - <<'PY'
import yaml
with open("config/params_validated.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["model"]["latent_dim"] = 16
cfg["training"]["loss"] = "mae"
cfg["training"]["reconstruction_metric"] = "mae"
cfg["training"]["early_stopping"]["patience"] = 15
aae = cfg.setdefault("aae", {})
aae["data"] = {"window_size": 64}
aae.setdefault("discriminator", {}).update(
    {"mode": "latent", "hidden_layers": [16, 8], "activation": "leaky_relu"})
aae.setdefault("training", {}).update({
    "reconstruction_weight": 1.0,
    "adversarial_weight": 0.02,
    "discriminator_lr_factor": 0.1,
    "discriminator_updates_per_gen": 1,
    "generator_betas": [0.5, 0.999],
})
with open("config/params_aae_latent.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("params_aae_latent.yaml: mode=latent W=64 latent=16 loss/score=mae adv_w=0.02 "
      "gen_betas=(0.5, 0.999) patience=15")
PY

# ── AAE training (latent discriminator), same seeds as the main runs ────────
echo "=== Colleague AAE config (latent discriminator), seeds=${SEEDS} ==="
uv run python -m src.models.train_aae --config config/params_aae_latent.yaml --seeds ${SEEDS}

# ── Copy results to home (separate subfolders, main results untouched) ──────
HOME_PROJECT="${HOME}/am01_project"
OUT_TABLES="${HOME_PROJECT}/reports/tables/aae_latent"
OUT_FIGS="${HOME_PROJECT}/reports/figures/aae_latent"
mkdir -p "${OUT_TABLES}" "${OUT_FIGS}" "${HOME_PROJECT}/logs"

cp reports/tables/aae_final_metrics.csv "${OUT_TABLES}/"
cp config/params_aae_latent.yaml "${OUT_TABLES}/"
cp reports/figures/aae_confusion_matrix.png "${OUT_FIGS}/" 2>/dev/null || true
cp ~/jobs/logs/am01_latent_*.log "${HOME_PROJECT}/logs/" 2>/dev/null || true

echo "=== Results ==="
ls -la "${OUT_TABLES}" "${OUT_FIGS}"
echo "Job completed."
