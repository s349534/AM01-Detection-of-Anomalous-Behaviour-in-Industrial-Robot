"""Baseline banali sul test set del paper (W=64). Numeri usati in study/orale, non nel paper.

Dalla root:  uv run python study/orale/baseline_extra.py   (CPU, meno di un minuto)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.partitioning import plan_from_config
from src.evaluation.metrics import calculate_metrics, find_optimal_threshold
from src.models.autoencoder import SequenceAutoencoder
from src.utils.config import load_config
from src.utils.seed import set_seed

LATE_START = 22528  # inizio della parte tardiva della registrazione lenta
cfg = load_config(ROOT / "config/config.yaml", ROOT / "config/params_validated.yaml")
W = cfg["data"]["window_size"]
proc = ROOT / "data/processed"
normal, slow = np.load(proc / "normal_scaled.npy"), np.load(proc / "slow_scaled.npy")
names = [str(c) for c in np.load(proc / "selected_columns.npy", allow_pickle=True)]
plan = {**plan_from_config(cfg, "normal", len(normal), len(slow)),
        **plan_from_config(cfg, "slow", len(normal), len(slow))}


def windows(part):
    data = slow if "anomaly" in part else normal
    return np.stack([data[i:i + W] for i in plan[part]])


val = np.concatenate([windows("val_normal"), windows("val_anomaly")])
test = np.concatenate([windows("test_normal"), windows("test_anomaly")])
n_val, n_test = len(plan["val_normal"]), len(plan["test_normal"])
y_val, y_test = np.arange(len(val)) >= n_val, np.arange(len(test)) >= n_test
early = np.r_[np.ones(n_test, bool), plan["test_anomaly"] < LATE_START]


def report(name, score):
    """Soglia max-F1 scelta su validation, come nel paper."""
    s_val, s = score(val), score(test)
    tau, _ = find_optimal_threshold(y_val, s_val)
    f1 = calculate_metrics(y_test, s >= tau)["f1"]
    row = (roc_auc_score(y_test, s), average_precision_score(y_test, s),
           roc_auc_score(y_test[early], s[early]), f1)
    print(f"{name:34s} ROC {row[0]:.3f}  PR {row[1]:.3f}  ROC iniziale {row[2]:.3f}  F1 {row[3]:.3f}")
    return row


report("norma ingresso", lambda x: (x ** 2).mean((1, 2)))
report("poco movimento, tutti i canali", lambda x: -(np.diff(x, axis=1) ** 2).mean((1, 2)))
gyro = [i for i, c in enumerate(names) if "Gyro" in c]
report("poco movimento, giroscopi", lambda x: -(np.diff(x[:, :, gyro], axis=1) ** 2).mean((1, 2)))

mask = np.zeros(len(normal), bool)
for i in plan["train"]:
    mask[i:i + W] = True
mu = normal[mask].mean(0)
_, _, V = np.linalg.svd(normal[mask][::4] - mu, full_matrices=False)
P = V[:32].T @ V[:32]
report("PCA 32 componenti", lambda x: ((x - mu - (x - mu) @ P) ** 2).mean((1, 2)))

rows = []
for seed in (42, 123, 7, 5, 17):
    set_seed(seed)
    model = SequenceAutoencoder.from_config(cfg).eval()

    def untrained(x, m=model):
        t = torch.from_numpy(x)
        return torch.cat([m.compute_reconstruction_error(b, "sample", "mse") for b in t.split(256)]).numpy()

    rows.append(report(f"AE non addestrato, seed {seed}", untrained))
print("AE non addestrato, media:", np.mean(rows, axis=0).round(3))
