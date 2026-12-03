#!/bin/bash
#
# slurm_chronological.sh — ABLATION: chronological split instead of interleaved
#
# Retrains AE and AAE with the SAME validated hyperparameters
# (config/params_validated.yaml: AE W/latent, AAE adv_w + aae.data.window_size)
# but with data.partitioning.mode = chronological (contiguous blocks:
# normal = first 70% train / 15% val / last 15% test;
# slow = first half val_anomaly / second half test_anomaly).
# No re-validation: the hyperparameters come from the interleaved protocol.
#
# Isolation: runs in its own scratch dir (${SCRATCH}/am01_chrono) with its own
# data/processed, so the main results/data on scratch are NOT touched.
# Results are written to:
#   ~/am01_project/reports/tables/chronological/   (ae/aae_final_metrics.csv)
#   ~/am01_project/reports/figures/chronological/  (confusion matrices)
# and fetched to local by `hpc_connect.sh batch` (reports/tables, reports/figures).
#
# Usage:
#   ./hpc_connect.sh batch hpc/slurm_chronological.sh
#   SEEDS="42 123 7" ./hpc_connect.sh batch hpc/slurm_chronological.sh
# ==============================================================================

# ── SLURM Directives ────────────────────────────────────────────────────────
#SBATCH --job-name=am01_chrono
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00              # AE + AAE, 3 seeds x 300 epochs (~1h expected)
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
export SCRATCH_PROJECT="am01_chrono"
export UV_NO_SYNC=1
export PATH="/share/apps/miniconda3/bin:$HOME/.local/bin:$PATH"

echo "Allocated GPU (SLURM GRES): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
SEEDS="${SEEDS:-42 123 7}"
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
# Reuse the venv of the main scratch dir (already synced by the other jobs):
# no new environment to build, no PyPI access needed.
MAIN_VENV="${SCRATCH_DIR}/am01/.venv"
if [[ -d "${MAIN_VENV}" ]]; then
    export UV_PROJECT_ENVIRONMENT="${MAIN_VENV}"
    echo "Using venv ${MAIN_VENV}"
elif command -v uv &>/dev/null; then
    echo "--- Syncing frozen deps on scratch ---"
    uv sync --frozen --no-install-project --quiet
fi

# ── Config: validated HPs + chronological split ─────────────────────────────
uv run python - <<'PY'
import yaml
with open("config/params_validated.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["data"]["partitioning"]["mode"] = "chronological"
with open("config/params_chronological.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
aae_w = (cfg.get("aae") or {}).get("data", {}).get("window_size")
print("params_chronological.yaml: mode=chronological, AE W=%s latent=%s, AAE W=%s adv_w=%s"
      % (cfg["data"]["window_size"], cfg["model"]["latent_dim"],
         aae_w or cfg["data"]["window_size"], cfg["aae"]["training"]["adversarial_weight"]))
PY

# ── Preprocessing (chronological partitions, own data/processed) ────────────
uv run python -m src.data.preprocessing --params config/params_chronological.yaml

# ── Training AE + AAE (same seeds -> paired comparison) ─────────────────────
echo "=== Chronological ablation: AE training (seeds=${SEEDS}) ==="
uv run python -m src.models.train_ae --config config/params_chronological.yaml --seeds ${SEEDS}

echo "=== Chronological ablation: AAE training (seeds=${SEEDS}) ==="
uv run python -m src.models.train_aae --config config/params_chronological.yaml --seeds ${SEEDS}

# ── Copy results to home (separate subfolders, main results untouched) ──────
HOME_PROJECT="${HOME}/am01_project"
OUT_TABLES="${HOME_PROJECT}/reports/tables/chronological"
OUT_FIGS="${HOME_PROJECT}/reports/figures/chronological"
mkdir -p "${OUT_TABLES}" "${OUT_FIGS}" "${HOME_PROJECT}/logs"

cp reports/tables/ae_final_metrics.csv reports/tables/aae_final_metrics.csv "${OUT_TABLES}/"
cp data/processed/manifest.json "${OUT_TABLES}/manifest_chronological.json"
cp config/params_chronological.yaml "${OUT_TABLES}/"
cp reports/figures/ae_confusion_matrix.png reports/figures/aae_confusion_matrix.png "${OUT_FIGS}/" 2>/dev/null || true
cp ~/jobs/logs/am01_chrono_*.log "${HOME_PROJECT}/logs/" 2>/dev/null || true

echo "=== Results ==="
ls -la "${OUT_TABLES}" "${OUT_FIGS}"
echo "Job completed."
