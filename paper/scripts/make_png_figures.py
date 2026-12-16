"""Raster figures of the paper (score separation and reconstruction examples).

Uses the final AE and AAE checkpoints of one seed (default: 7, the best seed of
both models) and writes to ``paper/figures/``:

- ``scores_seed<S>.png``: test score distributions (window MSE, log scale) of
  normal and slow windows for AE and AAE, with the threshold calibrated on
  validation;
- ``reconstructions_seed<S>.png``: input, AE and AAE reconstruction of the test
  normal window and the test slow window with median AE score, on the three
  channels whose mean error grows most on slow windows (average of both models).

The windows are chosen by a fixed rule (median score), not by hand.

Run from the project root:  python paper/scripts/make_png_figures.py --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "scripts"))

from export_figure_data import load_models  # noqa: E402
from src.data.dataset import build_dataloaders  # noqa: E402
from src.utils.config import load_config  # noqa: E402

PARTS = ("val_normal", "val_anomaly", "test_normal", "test_anomaly")
COLORS = {"normal": "#1f77b4", "slow": "#d62728", "ae": "#1f77b4", "aae": "#d62728"}


def short_name(col: str) -> str:
    """'sensor_id4_q3' -> 'IMU 4, q3'; electrical channels keep their quantity."""
    col = str(col)
    if col.startswith("sensor_id"):
        sid, qty = col[len("sensor_id"):].split("_", 1)
        return f"IMU {sid}, {qty}"
    return col.replace("machine_nameKuka Robot_", "").replace("_", " ")


@torch.no_grad()
def windows_and_errors(model, loader, dev):
    """Return inputs (N, W, C), reconstructions and per-window MSE."""
    xs, xh = [], []
    for x, _ in loader:
        xs.append(x)
        xh.append(model(x.to(dev)).cpu())
    x = torch.cat(xs).numpy()
    x_hat = torch.cat(xh).numpy()
    return x, x_hat, ((x - x_hat) ** 2).mean(axis=(1, 2))


def f1_threshold(s_n: np.ndarray, s_a: np.ndarray) -> float:
    from src.evaluation.metrics import find_optimal_threshold

    y = np.r_[np.zeros(len(s_n)), np.ones(len(s_a))]
    thr, _ = find_optimal_threshold(y, np.r_[s_n, s_a])
    return float(thr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "savefig.dpi": 300})
    config = load_config(params_path=ROOT / "config/params_validated.yaml")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_dataloaders(config, partitions=list(PARTS), batch_size=256, num_workers=0)
    cols = np.load(ROOT / "data/processed/selected_columns.npy", allow_pickle=True)
    ae, aae = load_models(config, args.seed, dev)

    res = {name: {p: windows_and_errors(m, loaders[p], dev) for p in PARTS}
           for name, m in (("ae", ae), ("aae", aae))}
    out_dir = ROOT / "paper/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Score distributions on the test set (log scale) ----
    all_s = np.concatenate([res[m][p][2] for m in res for p in ("test_normal", "test_anomaly")])
    bins = np.logspace(np.log10(all_s.min()), np.log10(all_s.max()), 45)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, (name, label) in zip(axes, (("ae", "AE"), ("aae", "AAE"))):
        s_n = res[name]["test_normal"][2]
        s_a = res[name]["test_anomaly"][2]
        thr = f1_threshold(res[name]["val_normal"][2], res[name]["val_anomaly"][2])
        ax.hist(s_n, bins=bins, alpha=0.6, color=COLORS["normal"], label=f"normal ({len(s_n)})")
        ax.hist(s_a, bins=bins, alpha=0.6, color=COLORS["slow"], label=f"slow ({len(s_a)})")
        ax.axvline(thr, color="black", ls="--", lw=1.2, label=f"threshold ({thr:.4f})")
        ax.set_xscale("log")
        ax.set_title(label)
        ax.set_xlabel(r"window MSE $s(\mathbf{X})$ (log scale)")
        ax.legend(loc="upper right", frameon=False)
        print(f"{label}: threshold {thr:.6f}")
    axes[0].set_ylabel("number of windows")
    fig.tight_layout()
    fig.savefig(out_dir / f"scores_seed{args.seed}.png", bbox_inches="tight")
    plt.close(fig)

    # ---- 2. Reconstruction examples ----
    def per_channel_increase(name):
        e_n = ((res[name]["test_normal"][0] - res[name]["test_normal"][1]) ** 2).mean(axis=(0, 1))
        e_a = ((res[name]["test_anomaly"][0] - res[name]["test_anomaly"][1]) ** 2).mean(axis=(0, 1))
        return e_a - e_n

    increase = 0.5 * (per_channel_increase("ae") + per_channel_increase("aae"))
    channels = np.argsort(-increase)[:3]
    print("channels:", [str(cols[j]) for j in channels])

    # Drawn at the width of one column, so the fonts keep their size in the paper.
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 6})
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.5), sharex=True)
    for row, (part, label) in enumerate((("test_normal", "normal"), ("test_anomaly", "slow"))):
        s_ae = res["ae"][part][2]
        i = int(np.argsort(s_ae)[len(s_ae) // 2])  # median AE score
        x = res["ae"][part][0][i]
        start = int(loaders[part].dataset.start_indices[i])
        print(f"{label}: window {i} (start {start}), AE {s_ae[i]:.4f}, "
              f"AAE {res['aae'][part][2][i]:.4f}")
        for col, j in enumerate(channels):
            ax = axes[row, col]
            ax.plot(x[:, j], color="black", lw=1.1, label="input")
            ax.plot(res["ae"][part][1][i][:, j], "--", color=COLORS["ae"], lw=0.9, label="AE")
            ax.plot(res["aae"][part][1][i][:, j], "-.", color=COLORS["aae"], lw=0.9, label="AAE")
            ax.set_title(short_name(cols[j]) if row == 0 else "")
            ax.tick_params(length=2, pad=1.5)
        axes[row, 0].set_ylabel(f"{label} window\nscaled value")
    axes[1, 1].set_xlabel("time step in the window")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6, rect=(0, 0, 1, 0.93))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, borderaxespad=0.1)
    fig.savefig(out_dir / f"reconstructions_seed{args.seed}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
