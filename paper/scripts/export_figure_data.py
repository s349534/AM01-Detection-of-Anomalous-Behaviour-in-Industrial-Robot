"""Export the data behind the paper's pgfplots figures.

Loads the final AE and AAE checkpoints (``reports/checkpoints``), recomputes
the per-window MSE anomaly score on the test partitions exactly as the final
training scripts do, and writes plain-text tables to ``paper/data/``:

- ``scores_hist_seed<S>.dat``: histogram of log10(score) on the test set for
  AE and AAE, normal vs anomalous windows (density, shared bins);
- ``val_ae.dat`` / ``val_aae.dat``: mean (and std) validation PR-AUC per
  configuration of the AE ``capacity`` grid and of the AAE ``tuned`` grid,
  averaged over the validation seeds;
- ``history_seed<S>.dat``: per-epoch training/validation losses of both models;
- ``segments.dat``: per-seed test ROC-AUC and median scores on the early and
  late part of the slow recording.

It also prints the test ROC/PR AUC, which must match
``reports/tables/{ae,aae}_final_metrics.csv`` for the same seed.

Run from the project root:  python paper/scripts/export_figure_data.py --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloaders  # noqa: E402
from src.evaluation.metrics import calculate_auc  # noqa: E402
from src.models.adversarial_ae import AdversarialAutoencoder, resolve_aae_config  # noqa: E402
from src.models.autoencoder import SequenceAutoencoder  # noqa: E402
from src.models.inference import compute_errors_on_loader  # noqa: E402
from src.utils.config import get_param, load_config  # noqa: E402


def load_models(config: dict, seed: int, dev: torch.device):
    ae = SequenceAutoencoder.from_config(config)
    ae_ckpt = torch.load(ROOT / f"reports/checkpoints/ae_baseline_seed{seed}.pth",
                         map_location=dev, weights_only=False)
    ae.load_state_dict(ae_ckpt["model_state_dict"])
    aae = AdversarialAutoencoder.from_config(resolve_aae_config(config))
    aae_ckpt = torch.load(ROOT / f"reports/checkpoints/aae_final_seed{seed}.pth",
                          map_location=dev, weights_only=False)
    aae.load_state_dict(aae_ckpt["model_state_dict"])
    return ae.to(dev).eval(), aae.to(dev).eval()


def export_validation_means(out_dir: Path) -> None:
    """Mean validation PR-AUC per configuration (over the 3 validation seeds)."""
    import pandas as pd

    ae = pd.read_csv(ROOT / "reports/tables/validation_results_ae.csv")
    ae = (ae.groupby(["W", "encoder_channels", "latent_dim"])["val_pr_auc"]
            .agg(["mean", "std"]).reset_index())
    # One row per latent_dim, one column pair per (W, channels) preset.
    wide = ae.pivot_table(index="latent_dim", columns=["W", "encoder_channels"],
                          values=["mean", "std"])
    cols = {}
    for (stat, w, ch) in wide.columns:
        cols[f"{stat}_W{w}_{ch.replace('-', '_')}"] = wide[(stat, w, ch)].to_numpy()
    out = pd.DataFrame({"latent": wide.index.to_numpy(), **cols})
    out.to_csv(out_dir / "val_ae.dat", sep=" ", index=False, float_format="%.4f")

    aae = pd.read_csv(ROOT / "reports/tables/validation_results_aae.csv")
    aae = (aae.groupby(["adversarial_weight", "discriminator_lr_factor", "warmup_epochs"])
              ["best_val_pr_auc"].agg(["mean", "std"]).reset_index())
    wide = aae.pivot_table(index="adversarial_weight",
                           columns=["discriminator_lr_factor", "warmup_epochs"],
                           values=["mean", "std"])
    cols = {}
    for (stat, lr, wu) in wide.columns:
        cols[f"{stat}_lr{str(lr).replace('.', '')}_wu{wu}"] = wide[(stat, lr, wu)].to_numpy()
    out = pd.DataFrame({"advw": wide.index.to_numpy(), **cols})
    out.to_csv(out_dir / "val_aae.dat", sep=" ", index=False, float_format="%.4f")


def export_histories(seed: int, dev: torch.device, out_dir: Path) -> None:
    """Per-epoch losses stored in the final checkpoints of one seed."""
    ae_h = torch.load(ROOT / f"reports/checkpoints/ae_baseline_seed{seed}.pth",
                      map_location=dev, weights_only=False)["history"]
    aae_h = torch.load(ROOT / f"reports/checkpoints/aae_final_seed{seed}.pth",
                       map_location=dev, weights_only=False)["history"]
    n = max(len(ae_h["val_loss"]), len(aae_h["val_loss"]))

    def pad(v):
        v = np.asarray(v, dtype=float)
        return np.r_[v, np.full(n - len(v), np.nan)]

    np.savetxt(out_dir / f"history_seed{seed}.dat",
               np.column_stack([np.arange(1, n + 1), pad(ae_h["train_loss"]),
                                pad(ae_h["val_loss"]), pad(aae_h["recon_loss"]),
                                pad(aae_h["val_loss"]), pad(aae_h["adv_loss"])]),
               header="epoch ae_train ae_val aae_recon aae_val aae_adv",
               comments="", fmt="%.6g")
    print(f"Best epochs seed {seed}: AE {ae_h['best_epoch']}, AAE {aae_h['best_epoch']}")


def export_segments(config: dict, metric: str, dev: torch.device, out_dir: Path,
                    split_sample: int) -> None:
    """Test AUCs per seed on the early and late part of the slow recording.

    The slow test windows are in recording order; ``split_sample`` is the
    first sample of the late part (a chunk boundary).
    """
    from sklearn.metrics import roc_auc_score

    loaders = build_dataloaders(config, partitions=["test_normal", "test_anomaly"],
                                batch_size=256, num_workers=0)
    starts = np.asarray(loaders["test_anomaly"].dataset.start_indices)
    late = starts >= split_sample
    rows = []
    for seed in (42, 123, 7, 5, 17):
        ae, aae = load_models(config, seed, dev)
        row = [seed]
        for model in (ae, aae):
            s_n = compute_errors_on_loader(model, loaders["test_normal"], dev, metric=metric)
            s_a = compute_errors_on_loader(model, loaders["test_anomaly"], dev, metric=metric)
            for part in (~late, late):
                y = np.r_[np.zeros(len(s_n)), np.ones(part.sum())]
                row.append(roc_auc_score(y, np.r_[s_n, s_a[part]]))
            row += [np.median(s_n), np.median(s_a[~late]), np.median(s_a[late])]
        rows.append(row)
    rows = np.asarray(rows)
    header = ("seed ae_auc_early ae_auc_late ae_med_normal ae_med_early ae_med_late "
              "aae_auc_early aae_auc_late aae_med_normal aae_med_early aae_med_late")
    np.savetxt(out_dir / "segments.dat", rows, header=header, comments="", fmt="%.6g")
    print(f"Late part: {late.sum()} of {len(late)} slow test windows "
          f"(start >= {split_sample} of {loaders['test_anomaly'].dataset.data.shape[0]})")
    print(header)
    for r in rows:
        print(" ".join(f"{v:.4f}" for v in r))
    print("mean", " ".join(f"{v:.4f}" for v in rows[:, 1:].mean(0)))
    print("std ", " ".join(f"{v:.4f}" for v in rows[:, 1:].std(0, ddof=1)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--split-sample", type=int, default=22528,
                        help="first sample of the late part of the slow recording")
    args = parser.parse_args()

    config = load_config(params_path=ROOT / "config/params_validated.yaml")
    metric = str(get_param(config, "training.reconstruction_metric", "mse"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "paper/data"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_validation_means(out_dir)
    export_histories(args.seed, dev, out_dir)
    export_segments(config, metric, dev, out_dir, args.split_sample)

    loaders = build_dataloaders(config, partitions=["test_normal", "test_anomaly"],
                                batch_size=256, num_workers=0)
    ae, aae = load_models(config, args.seed, dev)

    scores = {}
    for name, model in (("ae", ae), ("aae", aae)):
        s_n = compute_errors_on_loader(model, loaders["test_normal"], dev, metric=metric)
        s_a = compute_errors_on_loader(model, loaders["test_anomaly"], dev, metric=metric)
        y = np.r_[np.zeros(len(s_n)), np.ones(len(s_a))]
        auc = calculate_auc(y, np.r_[s_n, s_a])
        print(f"{name.upper()} seed {args.seed}: test ROC-AUC {auc['roc_auc']:.4f}, "
              f"PR-AUC {auc['pr_auc']:.4f}")
        scores[name] = (s_n, s_a)

    # ROC and precision-recall curves (seed S), and score along the slow recording.
    from sklearn.metrics import precision_recall_curve, roc_curve

    for name in ("ae", "aae"):
        s_n, s_a = scores[name]
        y = np.r_[np.zeros(len(s_n)), np.ones(len(s_a))]
        sc = np.r_[s_n, s_a]
        fpr, tpr, _ = roc_curve(y, sc)
        np.savetxt(out_dir / f"roc_{name}_seed{args.seed}.dat", np.column_stack([fpr, tpr]),
                   header="fpr tpr", comments="", fmt="%.5f")
        prec, rec, _ = precision_recall_curve(y, sc)
        np.savetxt(out_dir / f"pr_{name}_seed{args.seed}.dat", np.column_stack([rec, prec]),
                   header="recall precision", comments="", fmt="%.5f")
    starts = np.asarray(loaders["test_anomaly"].dataset.start_indices)
    np.savetxt(out_dir / f"slow_scores_seed{args.seed}.dat",
               np.column_stack([starts, np.log10(scores["ae"][1]), np.log10(scores["aae"][1])]),
               header="start ae aae", comments="", fmt="%.5f")
    for name in ("ae", "aae"):
        print(f"{name.upper()} max normal log10 score: {np.log10(scores[name][0]).max():.4f}, "
              f"99th pct: {np.log10(np.percentile(scores[name][0], 99)):.4f}")

    # Histogram of log10(score) with bins shared by the two models.
    all_logs = np.log10(np.concatenate([np.r_[n, a] for n, a in scores.values()]))
    edges = np.linspace(all_logs.min(), all_logs.max(), args.bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cols = [centers]
    for name in ("ae", "aae"):
        for part in scores[name]:
            cols.append(np.histogram(np.log10(part), bins=edges, density=True)[0])
    np.savetxt(out_dir / f"scores_hist_seed{args.seed}.dat", np.column_stack(cols),
               header="logscore ae_normal ae_anomaly aae_normal aae_anomaly",
               comments="", fmt="%.6f")


if __name__ == "__main__":
    main()
