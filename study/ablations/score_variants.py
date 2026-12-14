"""Post-hoc anomaly-score variants on trained AE / AAE checkpoints.

No retraining: the final checkpoints are reloaded and the per-element squared
reconstruction error ``e[t, f]`` (time step t, feature f) is turned into a
window score in several ways. The SAME candidate set is applied to AE and AAE,
the variant is SELECTED ON VALIDATION ONLY (mean val PR-AUC over seeds, per
model type) and the test set is touched once, for the selected variant.

Score variants
--------------
normalisation (statistics from the TRAIN partition = normal data only)
  - ``none``  : e[t, f]                         (current score, MSE)
  - ``ratio`` : e[t, f] / mu_f                  (per-feature mean train error)
  - ``z``     : window-level (e_f - mu_f) / sd_f, averaged over features
temporal aggregation of the per-time-step series s_t = mean_f(...)
  - ``mean``, ``top25`` (mean of the worst 25% steps), ``top10``, ``max``
  (``z`` uses the window-level feature mean only)
smoothing
  - causal moving average of the window score over the last k consecutive
    windows of the same chunk, k in {1, 3, 5, 9} (k=1 = no smoothing).
    Causal = uses only past windows, so it is usable online.

Usage (from the project root)::

    uv run python study/ablations/score_variants.py --seed-sets "42 123 7" "42 123 7 5 17"

Ablation kept for study only: it is not part of the submitted pipeline
(originally ``src/evaluation/score_variants.py``, results in commit e883ff9).
"""
from __future__ import annotations

import argparse
import sys
import csv
import itertools
import logging
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import build_dataloaders
from src.evaluation.metrics import calculate_auc, evaluate_threshold, find_optimal_threshold
from src.models.adversarial_ae import AdversarialAutoencoder, resolve_aae_config
from src.models.autoencoder import SequenceAutoencoder
from src.utils.config import load_config

logger = logging.getLogger(__name__)

PARTITIONS = ["train", "val_normal", "val_anomaly", "test_normal", "test_anomaly"]
AGGREGATIONS = ["mean", "top25", "top10", "max"]
SMOOTHING = [1, 3, 5, 9]


# --------------------------------------------------------------------------- model loading
def _load_model(kind: str, seed: int, base_config: dict, ckpt_dir: Path) -> tuple[torch.nn.Module, dict]:
    if kind == "ae":
        ckpt = torch.load(ckpt_dir / f"ae_baseline_seed{seed}.pth", map_location="cpu", weights_only=False)
        config = base_config
        assert int(ckpt["window_size"]) == int(config["data"]["window_size"]), "AE window mismatch"
        model = SequenceAutoencoder.from_config(config)
    else:
        ckpt = torch.load(ckpt_dir / f"aae_final_seed{seed}.pth", map_location="cpu", weights_only=False)
        config = resolve_aae_config(ckpt["config"])
        model = AdversarialAutoencoder.from_config(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, config


# --------------------------------------------------------------------------- raw errors
def _element_errors(model: torch.nn.Module, loader: DataLoader) -> np.ndarray:
    """Squared error per window, time step and feature: (N, W, F)."""
    out = []
    with torch.no_grad():
        for x, _ in loader:
            d = model.compute_reconstruction_error(x, reduction="none", metric="mse")
            if d.shape[1] != x.shape[1]:  # AAE returns (B, F, W)
                d = d.transpose(1, 2)
            out.append(d.numpy().astype(np.float32))
    return np.concatenate(out)


def _segments(starts: np.ndarray) -> np.ndarray:
    """Segment id per window: consecutive windows of the same chunk share an id."""
    diffs = np.diff(starts)
    stride = int(np.bincount(diffs).argmax()) if len(diffs) else 1
    return np.concatenate([[0], np.cumsum(diffs != stride)])


def compute_raw(kind: str, seed: int, base_config: dict, ckpt_dir: Path) -> dict[str, Any]:
    """Per-partition per-time-step series and window-level z-scores for one model."""
    model, config = _load_model(kind, seed, base_config, ckpt_dir)
    loaders = build_dataloaders(config, partitions=PARTITIONS, batch_size=512, num_workers=0)

    raw: dict[str, Any] = {}
    errs = {}
    for name in PARTITIONS:
        ds = loaders[name].dataset
        loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)  # keep time order
        errs[name] = _element_errors(model, loader)
        raw[f"seg_{name}"] = _segments(ds.start_indices.numpy())

    # Feature statistics from TRAIN (normal data only, no labels involved)
    train_ef = errs["train"].mean(axis=1)            # (N, F) window-level per-feature error
    mu = train_ef.mean(axis=0) + 1e-12
    sd = train_ef.std(axis=0) + 1e-12

    for name in PARTITIONS[1:]:
        e = errs[name]
        raw[f"none_{name}"] = e.mean(axis=2)                     # (N, W)
        raw[f"ratio_{name}"] = (e / mu).mean(axis=2)             # (N, W)
        raw[f"z_{name}"] = ((e.mean(axis=1) - mu) / sd).mean(axis=1)  # (N,)
    return raw


# --------------------------------------------------------------------------- scoring
def _aggregate(series: np.ndarray, how: str) -> np.ndarray:
    if series.ndim == 1:
        return series
    if how == "mean":
        return series.mean(axis=1)
    if how == "max":
        return series.max(axis=1)
    frac = {"top25": 0.25, "top10": 0.10}[how]
    k = max(1, int(round(frac * series.shape[1])))
    return np.sort(series, axis=1)[:, -k:].mean(axis=1)


def _smooth(score: np.ndarray, seg: np.ndarray, k: int) -> np.ndarray:
    """Causal moving average over the last k windows of the same segment."""
    if k == 1:
        return score
    out = np.empty_like(score, dtype=np.float64)
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        c = np.cumsum(np.concatenate([[0.0], score[idx]]))
        n = np.arange(1, len(idx) + 1)
        lo = np.maximum(0, n - k)
        out[idx] = (c[n] - c[lo]) / (n - lo)
    return out


def variants() -> list[tuple[str, str, int]]:
    v = [(norm, agg, k) for norm, agg, k in itertools.product(["none", "ratio"], AGGREGATIONS, SMOOTHING)]
    v += [("z", "mean", k) for k in SMOOTHING]
    return v


def window_scores(raw: dict, norm: str, agg: str, k: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Scores and labels for split in {val, test}."""
    scores, labels = [], []
    for name, label in [(f"{split}_normal", 0), (f"{split}_anomaly", 1)]:
        s = _aggregate(raw[f"{norm}_{name}"], agg)
        s = _smooth(s, raw[f"seg_{name}"], k)
        scores.append(s)
        labels.append(np.full(len(s), label, dtype=np.int32))
    return np.concatenate(scores), np.concatenate(labels)


def evaluate_variant(raw: dict, norm: str, agg: str, k: int) -> dict[str, float]:
    val_s, val_y = window_scores(raw, norm, agg, k, "val")
    test_s, test_y = window_scores(raw, norm, agg, k, "test")
    val_auc = calculate_auc(val_y, val_s)
    threshold, _ = find_optimal_threshold(val_y, val_s)       # calibrated on validation
    t = evaluate_threshold(test_y, test_s, threshold)
    return {
        "val_pr_auc": val_auc["pr_auc"], "val_roc_auc": val_auc["roc_auc"],
        "test_pr_auc": t["pr_auc"], "test_roc_auc": t["roc_auc"], "test_f1": t["f1"],
        "test_precision": t["precision"], "test_recall": t["recall"],
        "test_fpr": t["false_positive_rate"], "test_mcc": t["mcc"],
        "test_balanced_accuracy": t["balanced_accuracy"],
    }


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/params_validated.yaml"))
    parser.add_argument("--seed-sets", nargs="+", default=["42 123 7", "42 123 7 5 17"],
                        help='Each item is a quoted list of seeds, e.g. "42 123 7"')
    parser.add_argument("--out-dir", type=Path, default=Path("study/ablations/results/tables/score_variants"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    base_config = load_config(Path("config/config.yaml"), args.config)
    ckpt_dir = Path("reports/checkpoints")
    seed_sets = [[int(s) for s in item.split()] for item in args.seed_sets]
    all_seeds = sorted({s for ss in seed_sets for s in ss})

    # Evaluate every variant for every (model, seed) once
    table: dict[tuple, dict] = {}
    for kind in ["ae", "aae"]:
        for seed in all_seeds:
            print(f"computing errors: {kind} seed {seed}", flush=True)
            raw = compute_raw(kind, seed, base_config, ckpt_dir)
            for v in variants():
                table[(kind, seed) + v] = evaluate_variant(raw, *v)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "all_variants.csv", "w", newline="", encoding="utf-8") as f:
        w = None
        for (kind, seed, norm, agg, k), m in table.items():
            row = {"model": kind, "seed": seed, "norm": norm, "agg": agg, "smooth_k": k, **m}
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)

    metrics = ["test_roc_auc", "test_pr_auc", "test_f1", "test_precision", "test_recall",
               "test_fpr", "test_mcc", "test_balanced_accuracy"]
    summary_rows = []
    for seeds in seed_sets:
        print(f"\n=== seeds {seeds} ===")
        for kind in ["ae", "aae"]:
            def mean_val(v):
                vals = [table[(kind, s) + v] for s in seeds]
                return (np.mean([m["val_pr_auc"] for m in vals]), np.mean([m["val_roc_auc"] for m in vals]))
            best = max(variants(), key=mean_val)
            for label, v in [("baseline", ("none", "mean", 1)), ("selected", best)]:
                ms = [table[(kind, s) + v] for s in seeds]
                row = {"seeds": " ".join(map(str, seeds)), "model": kind, "which": label,
                       "norm": v[0], "agg": v[1], "smooth_k": v[2],
                       "val_pr_auc": np.mean([m["val_pr_auc"] for m in ms])}
                for mt in metrics:
                    vals = [m[mt] for m in ms]
                    row[mt] = np.mean(vals)
                    row[mt + "_std"] = np.std(vals, ddof=1)
                row["per_seed_test_roc"] = " ".join(f"{m['test_roc_auc']:.3f}" for m in ms)
                summary_rows.append(row)
                print(f"{kind:3s} {label:8s} {v!s:24s} valPR {row['val_pr_auc']:.3f} | "
                      f"test ROC {row['test_roc_auc']:.3f}+/-{row['test_roc_auc_std']:.3f} "
                      f"PR {row['test_pr_auc']:.3f}+/-{row['test_pr_auc_std']:.3f} "
                      f"F1 {row['test_f1']:.3f} MCC {row['test_mcc']:.3f} FPR {row['test_fpr']:.3f} "
                      f"| per seed ROC {row['per_seed_test_roc']}")

    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nWrote {args.out_dir / 'all_variants.csv'} and {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
