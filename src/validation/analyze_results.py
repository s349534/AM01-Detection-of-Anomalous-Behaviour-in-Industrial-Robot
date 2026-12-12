"""Analyze validation search results, select the best hyperparameter config,
generate sensitivity plots, and write params_validated_{ae|aae}.yaml.

Supports both:
- Baseline AE (with multi-seed aggregation over W and latent_dim)
- Adversarial AE (AAE with reconstruction_weight, adversarial_weight, discriminator_hidden_layers)

Usage:
    python -m src.validation.analyze_results [--aae] [--input PATH] [--no-plots]
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass, field
import io
import logging
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.utils.config import load_config
from src.validation.search_space import format_channels, parse_channels

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AE Aggregated Configuration & Helpers
# ---------------------------------------------------------------------------
@dataclass
class AggregatedConfig:
    """Aggregated metrics for one hyperparameter configuration across multiple seeds."""
    config_id: int
    W: int
    latent_dim: int
    mean_val_pr_auc: float
    std_val_pr_auc: float
    mean_val_roc_auc: float
    std_val_roc_auc: float
    mean_best_epoch: float
    std_best_epoch: float
    mean_train_time_sec: float
    n_seeds: int
    seeds: list[int]
    encoder_channels: str = "64-32-16"


@dataclass
class AggregatedConfigAAE:
    """Aggregated metrics for one AAE hyperparameter configuration across multiple seeds."""
    config_id: int
    reconstruction_weight: float
    adversarial_weight: float
    discriminator_hidden_layers: list[int]
    mean_val_pr_auc: float
    std_val_pr_auc: float
    mean_val_roc_auc: float
    std_val_roc_auc: float
    mean_best_epoch: float
    std_best_epoch: float
    mean_train_time_sec: float
    n_seeds: int
    seeds: list[int]
    discriminator_lr_factor: float | None = None
    window_size: int | None = None
    warmup_epochs: int | None = None


def get_default_results_path(config: dict, is_aae: bool = False) -> Path:
    tables_dir = Path(config.get("paths", {}).get("reports_tables", "reports/tables/"))
    fname = "validation_results_aae.csv" if is_aae else "validation_results_ae.csv"
    return tables_dir / fname


def get_default_output_dir(config: dict) -> Path:
    return Path(config.get("paths", {}).get("reports_figures", "reports/figures/"))


def get_default_params_path(is_aae: bool = False) -> Path:
    return Path("config") / "params_validated.yaml"


def load_results_csv(csv_path: Path, is_aae: bool = False) -> list[dict[str, Any]]:
    """Load validation results from CSV with robust error and encoding handling."""
    rows: list[dict[str, Any]] = []
    n_failed = 0
    n_malformed = 0
    n_nan_inf = 0

    encodings = ["utf-8-sig", "utf-8", "latin-1"]
    file_content = None
    used_encoding = None

    for enc in encodings:
        try:
            with open(csv_path, "r", newline="", encoding=enc) as f:
                file_content = f.read()
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if file_content is None:
        logger.error("Failed to read CSV with any encoding: %s", encodings)
        return rows

    reader = csv.DictReader(io.StringIO(file_content))
    for row_idx, row in enumerate(reader, start=1):
        row_data: dict[str, Any] = dict(row)
        try:
            row_data["run_id"] = int(row_data["run_id"])
            if row_data.get("config_id"):
                row_data["config_id"] = int(row_data["config_id"])

            row_data["best_epoch"] = int(float(row_data["best_epoch"]))
            train_time = float(row_data.get("train_time_sec", 0.0))
            if not math.isfinite(train_time):
                n_nan_inf += 1
                continue
            row_data["train_time_sec"] = train_time
            row_data["seed"] = int(row_data.get("seed", 42))

            if is_aae:
                row_data["reconstruction_weight"] = float(row_data["reconstruction_weight"])
                row_data["adversarial_weight"] = float(row_data["adversarial_weight"])
                # discriminator_lr_factor exists only in newer CSVs (extended grid)
                lr_raw = row_data.get("discriminator_lr_factor")
                row_data["discriminator_lr_factor"] = float(lr_raw) if lr_raw not in (None, "") else None
                # W exists only in newer CSVs (AAE window grid)
                w_raw = row_data.get("W")
                row_data["W"] = int(float(w_raw)) if w_raw not in (None, "") else None
                # warmup_epochs exists only in newer CSVs (tuned grid)
                wu_raw = row_data.get("warmup_epochs")
                row_data["warmup_epochs"] = int(float(wu_raw)) if wu_raw not in (None, "") else None
                row_data["discriminator_hidden_layers"] = str(row_data["discriminator_hidden_layers"])
                pr_auc = float(row_data["best_val_pr_auc"])
                if not math.isfinite(pr_auc) or pr_auc < 0:
                    n_failed += 1
                    continue
                row_data["best_val_pr_auc"] = pr_auc
                row_data["best_val_f1"] = float(row_data.get("best_val_f1") or 0.0)
                # val_roc_auc is present in newer CSVs; older ones lack it -> 0.0
                roc_raw = row_data.get("val_roc_auc")
                row_data["val_roc_auc"] = float(roc_raw) if roc_raw not in (None, "") else 0.0
            else:
                row_data["W"] = int(row_data["W"])
                row_data["latent_dim"] = int(row_data["latent_dim"])
                # encoder_channels exists only in newer CSVs (capacity grid)
                ch_raw = row_data.get("encoder_channels")
                row_data["encoder_channels"] = (
                    format_channels(parse_channels(ch_raw)) if ch_raw not in (None, "") else "64-32-16"
                )

                # Handle different column names between AE runs
                pr_key = "val_pr_auc" if "val_pr_auc" in row_data else "best_val_pr_auc"
                roc_key = "val_roc_auc" if "val_roc_auc" in row_data else "best_val_roc_auc"

                val_pr_auc = float(row_data[pr_key])
                val_roc_auc = float(row_data[roc_key]) if roc_key in row_data and row_data[roc_key] != "" else 0.0

                if not (math.isfinite(val_pr_auc) and math.isfinite(val_roc_auc)):
                    n_nan_inf += 1
                    continue
                if val_pr_auc < 0 or val_roc_auc < 0:
                    n_failed += 1
                    continue

                row_data["best_val_pr_auc"] = val_pr_auc
                row_data["val_pr_auc"] = val_pr_auc
                row_data["val_roc_auc"] = val_roc_auc

            rows.append(row_data)
        except (ValueError, KeyError) as e:
            n_malformed += 1
            logger.warning("Row %d: malformed - %s (raw: %s)", row_idx, e, dict(row))
            continue

    if n_failed:
        logger.warning("Skipped %d failed run(s)", n_failed)
    if n_nan_inf:
        logger.warning("Skipped %d row(s) with NaN/Inf values", n_nan_inf)
    if n_malformed:
        logger.warning("Skipped %d malformed row(s)", n_malformed)

    if not rows:
        logger.error("No valid rows found in %s", csv_path)
    else:
        logger.info("Loaded %d valid rows from %s (encoding: %s)", len(rows), csv_path, used_encoding)
    return rows


def aggregate_by_config(rows: list[dict[str, Any]]) -> list[AggregatedConfig]:
    """Group rows by (W, latent_dim, encoder_channels) and compute mean +/- std."""
    groups: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["W"], r["latent_dim"], r.get("encoder_channels", "64-32-16"))
        groups.setdefault(key, []).append(r)

    aggregated: list[AggregatedConfig] = []
    for config_id, ((w, latent, channels), group) in enumerate(groups.items(), start=1):
        pr_aucs = [g["best_val_pr_auc"] for g in group]
        roc_aucs = [g.get("val_roc_auc", 0.0) for g in group]
        epochs = [g["best_epoch"] for g in group]
        times = [g["train_time_sec"] for g in group]
        seeds = [g["seed"] for g in group]
        n = len(group)

        ddof = 1 if n > 1 else 0
        aggregated.append(
            AggregatedConfig(
                config_id=config_id,
                W=w,
                latent_dim=latent,
                mean_val_pr_auc=float(np.mean(pr_aucs)),
                std_val_pr_auc=float(np.std(pr_aucs, ddof=ddof)),
                mean_val_roc_auc=float(np.mean(roc_aucs)),
                std_val_roc_auc=float(np.std(roc_aucs, ddof=ddof)),
                mean_best_epoch=float(np.mean(epochs)),
                std_best_epoch=float(np.std(epochs, ddof=ddof)),
                mean_train_time_sec=float(np.mean(times)),
                n_seeds=n,
                seeds=seeds,
                encoder_channels=channels,
            )
        )
    return aggregated


def select_best_config_ae(aggregated: list[AggregatedConfig]) -> AggregatedConfig:
    """Select best AE config: max mean PR-AUC, min std PR-AUC, max mean ROC-AUC, min epoch."""
    return max(
        aggregated,
        key=lambda c: (
            c.mean_val_pr_auc,
            -c.std_val_pr_auc,
            c.mean_val_roc_auc,
            -c.mean_best_epoch,
        ),
    )


def aggregate_by_config_aae(rows: list[dict[str, Any]]) -> list[AggregatedConfigAAE]:
    """Group rows by AAE hyperparameters and compute mean +/- std across seeds."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        if "config_id" in r and r["config_id"] != "":
            key = r["config_id"]
        else:
            key = (
                r["reconstruction_weight"],
                r["adversarial_weight"],
                r.get("discriminator_lr_factor"),
                r.get("W"),
                r.get("warmup_epochs"),
                str(r["discriminator_hidden_layers"]),
            )
        groups.setdefault(key, []).append(r)

    aggregated: list[AggregatedConfigAAE] = []
    for config_id, (key, group) in enumerate(groups.items(), start=1):
        pr_aucs = [g["best_val_pr_auc"] for g in group if g.get("best_val_pr_auc", -1.0) >= 0]
        roc_aucs = [g.get("val_roc_auc", 0.0) for g in group if g.get("val_roc_auc", 0.0) >= 0]
        epochs = [g["best_epoch"] for g in group]
        times = [g["train_time_sec"] for g in group]
        seeds = [g["seed"] for g in group]
        n = len(pr_aucs)
        if n == 0:
            continue

        ddof = 1 if n > 1 else 0
        first = group[0]
        disc_layers = first["discriminator_hidden_layers"]
        if isinstance(disc_layers, str):
            disc_layers = eval(disc_layers)

        aggregated.append(
            AggregatedConfigAAE(
                config_id=int(first.get("config_id", config_id)),
                reconstruction_weight=float(first["reconstruction_weight"]),
                adversarial_weight=float(first["adversarial_weight"]),
                discriminator_hidden_layers=disc_layers,
                mean_val_pr_auc=float(np.mean(pr_aucs)),
                std_val_pr_auc=float(np.std(pr_aucs, ddof=ddof)),
                mean_val_roc_auc=float(np.mean(roc_aucs)) if roc_aucs else 0.0,
                std_val_roc_auc=float(np.std(roc_aucs, ddof=ddof)) if roc_aucs else 0.0,
                mean_best_epoch=float(np.mean(epochs)),
                std_best_epoch=float(np.std(epochs, ddof=ddof)),
                mean_train_time_sec=float(np.mean(times)),
                n_seeds=n,
                seeds=seeds,
                discriminator_lr_factor=first.get("discriminator_lr_factor"),
                window_size=first.get("W"),
                warmup_epochs=first.get("warmup_epochs"),
            )
        )
    return aggregated


def select_best_config_aae(
    aggregated: list[AggregatedConfigAAE] | list[dict[str, Any]],
) -> AggregatedConfigAAE | dict[str, Any]:
    """Select best AAE config: max mean PR-AUC, min std PR-AUC, max mean ROC-AUC, min epoch."""
    if not aggregated:
        raise ValueError("No configurations to select from.")
    if isinstance(aggregated[0], AggregatedConfigAAE):
        return max(
            aggregated,
            key=lambda c: (
                c.mean_val_pr_auc,
                -c.std_val_pr_auc,
                c.mean_val_roc_auc,
                -c.mean_best_epoch,
            ),
        )
    return max(
        aggregated,
        key=lambda r: (
            r["best_val_pr_auc"],
            r.get("best_val_f1", 0.0),
            -r["best_epoch"],
        ),
    )


def generate_sensitivity_plots_ae(
    aggregated: list[AggregatedConfig],
    output_dir: Path,
    best: AggregatedConfig | None = None,
) -> list[Path]:
    """Generate sensitivity plots for AE."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    specs = [
        ("W", "ae_W", "Sensitivity to Window Size (W)", "Window Size W (timesteps)"),
        ("latent_dim", "ae_latent_dim", "Sensitivity to Latent Dimension", "Latent Dimension"),
    ]
    if len({a.encoder_channels for a in aggregated}) > 1:
        specs.append(("encoder_channels", "ae_encoder_channels",
                      "Sensitivity to Encoder Channels", "Encoder channels"))

    for hparam_col, suffix, title, xlabel in specs:
        groups: dict[Any, list[float]] = {}
        for agg in aggregated:
            val = getattr(agg, hparam_col)
            groups.setdefault(val, []).append(agg.mean_val_pr_auc)

        if hparam_col == "encoder_channels":
            sorted_keys = sorted(groups.keys(), key=lambda k: parse_channels(k))
        else:
            sorted_keys = sorted(groups.keys())
        means = np.array([float(np.mean(groups[k])) for k in sorted_keys], dtype=float)
        stds = np.array(
            [float(np.std(groups[k], ddof=1)) if len(groups[k]) > 1 else 0.0
             for k in sorted_keys],
            dtype=float,
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        x_positions = list(range(len(sorted_keys)))
        ax.errorbar(
            x_positions, means, yerr=stds,
            fmt="o-", color="#2563eb", markersize=8, linewidth=2,
            capsize=5, capthick=1.5,
            ecolor="#ef4444",
        )

        ax.set_xticks(x_positions)
        ax.set_xticklabels([str(k) for k in sorted_keys], fontsize=11)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Mean PR-AUC (validation)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)

        if best is not None:
            best_key = getattr(best, hparam_col)
            if best_key in sorted_keys:
                best_idx = sorted_keys.index(best_key)
                ax.scatter([best_idx], [means[best_idx]], color="#f59e0b", s=150,
                           zorder=5, label="Best config", edgecolors="black", linewidths=1.5)
                ax.legend(fontsize=11)

        fig.tight_layout()
        save_path = output_dir / f"sensitivity_{suffix}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Generated %s", save_path)
        generated.append(save_path)

    return generated


def generate_sensitivity_plots_aae(
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """Generate sensitivity plots for AAE."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    specs = [
        ("reconstruction_weight", "aae_reconstruction_weight",
         "Sensitivity to Reconstruction Weight", "Reconstruction Weight"),
        ("adversarial_weight", "aae_adversarial_weight",
         "Sensitivity to Adversarial Weight", "Adversarial Weight"),
        ("discriminator_hidden_layers", "aae_discriminator_hidden_layers",
         "Sensitivity to Discriminator Hidden Layers", "Hidden Layers"),
    ]
    if any(r.get("discriminator_lr_factor") is not None for r in rows):
        specs.append(("discriminator_lr_factor", "aae_discriminator_lr_factor",
                      "Sensitivity to Discriminator LR Factor", "lr_D / lr_G"))
    if len({r.get("W") for r in rows if r.get("W") is not None}) > 1:
        specs.append(("W", "aae_W", "AAE Sensitivity to Window Size", "Window Size (W)"))
    if len({r.get("warmup_epochs") for r in rows if r.get("warmup_epochs") is not None}) > 1:
        specs.append(("warmup_epochs", "aae_warmup_epochs",
                      "Sensitivity to Reconstruction-only Warm-up", "Warm-up epochs"))

    for hparam_col, suffix, title, xlabel in specs:
        groups: dict[Any, list[float]] = {}
        for r in rows:
            val = r[hparam_col]
            groups.setdefault(val, []).append(r["best_val_pr_auc"])

        try:
            sorted_keys = sorted(groups.keys(), key=float)
        except (ValueError, TypeError):
            sorted_keys = sorted(groups.keys(), key=str)

        means = [np.mean(groups[k]) for k in sorted_keys]
        stds = [np.std(groups[k]) for k in sorted_keys]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(
            [str(k) for k in sorted_keys],
            means,
            yerr=stds,
            capsize=5,
            color="#0ea5e9",
            edgecolor="#0284c7",
            alpha=0.85,
        )
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Mean PR-AUC (validation)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        save_path = output_dir / f"sensitivity_{suffix}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Generated %s", save_path)
        generated.append(save_path)

    return generated


def write_validated_params_ae(
    best: AggregatedConfig,
    base_config: dict,
    output_path: Path,
) -> None:
    """Write params_validated.yaml with the best AE hyperparameters (base section only)."""
    validated = copy.deepcopy(base_config)
    validated["data"]["window_size"] = best.W
    validated["model"]["latent_dim"] = best.latent_dim
    # Shared architecture: the AAE inherits the encoder channels chosen here
    validated["model"].setdefault("encoder", {})["conv_channels"] = list(parse_channels(best.encoder_channels))

    # Preserve aae section if it exists in base_config
    if "aae" in base_config:
        validated["aae"] = copy.deepcopy(base_config["aae"])
        # The AAE window override belongs to a previous AAE validation: drop it,
        # the AAE search re-validates it (or inherits the new AE window).
        validated["aae"].pop("data", None)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(validated, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    logger.info("Wrote validated AE params to %s", output_path)


def write_validated_params_aae(
    best: AggregatedConfigAAE | dict[str, Any],
    base_config: dict,
    output_path: Path,
) -> None:
    """Write params_validated.yaml with the best AAE hyperparameters (base + aae sections).
    
    Note: W and latent_dim are inherited from AE (not re-validated in AAE search),
    so we keep the base_config values for those.
    """
    validated = copy.deepcopy(base_config)
    
    # Update aae section
    if "aae" not in validated:
        validated["aae"] = {}
    if "training" not in validated["aae"]:
        validated["aae"]["training"] = {}
    if "discriminator" not in validated["aae"]:
        validated["aae"]["discriminator"] = {}
    
    if isinstance(best, AggregatedConfigAAE):
        validated["aae"]["training"]["reconstruction_weight"] = float(best.reconstruction_weight)
        validated["aae"]["training"]["adversarial_weight"] = float(best.adversarial_weight)
        validated["aae"]["discriminator"]["hidden_layers"] = list(best.discriminator_hidden_layers)
        if best.discriminator_lr_factor is not None:
            validated["aae"]["training"]["discriminator_lr_factor"] = float(best.discriminator_lr_factor)
        if best.warmup_epochs is not None:
            validated["aae"]["training"]["warmup_epochs"] = int(best.warmup_epochs)
        # AAE-specific window (AE keeps data.window_size)
        if best.window_size is not None and int(best.window_size) != int(validated["data"]["window_size"]):
            validated["aae"]["data"] = {"window_size": int(best.window_size)}
        else:
            validated["aae"].pop("data", None)
    else:
        validated["aae"]["training"]["reconstruction_weight"] = float(best["reconstruction_weight"])
        validated["aae"]["training"]["adversarial_weight"] = float(best["adversarial_weight"])
        disc_layers = best["discriminator_hidden_layers"]
        if isinstance(disc_layers, str):
            disc_layers = eval(disc_layers)
        validated["aae"]["discriminator"]["hidden_layers"] = list(disc_layers)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(validated, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    logger.info("Wrote validated AAE params to %s", output_path)


def run_analysis(
    csv_path: Path | None = None,
    output_dir: Path | None = None,
    params_path: Path | None = None,
    generate_plots: bool = True,
    is_aae: bool = False,
) -> dict[str, Any]:
    """Run the analysis pipeline."""
    # Load unified validated config (contains both base and aae sections)
    unified_path = Path("config/params_validated.yaml")
    config = load_config(params_path=unified_path if unified_path.exists() else None)

    if csv_path is None:
        csv_path = get_default_results_path(config, is_aae=is_aae)
    if output_dir is None:
        output_dir = get_default_output_dir(config)
    if params_path is None:
        params_path = get_default_params_path(is_aae=is_aae)

    if not csv_path.exists():
        logger.error("Results CSV not found: %s", csv_path)
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    rows = load_results_csv(csv_path, is_aae=is_aae)
    if not rows:
        raise ValueError(f"No valid rows in {csv_path}")

    plot_paths: list[Path] = []

    if is_aae:
        aggregated_aae = aggregate_by_config_aae(rows)
        best_aae = select_best_config_aae(aggregated_aae)

        logger.info("=" * 70)
        logger.info("AAE VALIDATION RESULTS SUMMARY: %d runs, %d configs", len(rows), len(aggregated_aae))
        logger.info("=" * 70)
        for agg in aggregated_aae:
            flag = " <-- BEST" if agg == best_aae else ""
            logger.info(
                "  Config %2d | adv_w=%.4f lr_D_factor=%s warmup=%s W=%s | pr_auc=%.4f +/- %.4f | roc_auc=%.4f +/- %.4f | epoch=%.1f%s",
                agg.config_id, agg.adversarial_weight, agg.discriminator_lr_factor, agg.warmup_epochs, agg.window_size,
                agg.mean_val_pr_auc, agg.std_val_pr_auc,
                agg.mean_val_roc_auc, agg.std_val_roc_auc,
                agg.mean_best_epoch, flag,
            )
        logger.info("=" * 70)
        logger.info(
            "HP_AAE_best: adv_w=%.4f, lr_D_factor=%s, warmup=%s, W=%s | pr_auc=%.4f +/- %.4f",
            best_aae.adversarial_weight, best_aae.discriminator_lr_factor, best_aae.warmup_epochs, best_aae.window_size,
            best_aae.mean_val_pr_auc,
            best_aae.std_val_pr_auc,
        )

        if generate_plots:
            plot_paths = generate_sensitivity_plots_aae(rows, output_dir)
        write_validated_params_aae(best_aae, config, params_path)

        return {
            "best_config": best_aae,
            "aggregated": aggregated_aae,
            "n_runs": len(rows),
            "n_configs": len(aggregated_aae),
            "csv_path": str(csv_path),
            "plot_paths": [str(p) for p in plot_paths],
            "params_path": str(params_path),
        }
    else:
        aggregated = aggregate_by_config(rows)
        best = select_best_config_ae(aggregated)

        logger.info("=" * 70)
        logger.info("AE VALIDATION RESULTS SUMMARY: %d runs, %d configs", len(rows), len(aggregated))
        logger.info("=" * 70)
        for agg in aggregated:
            flag = " <-- BEST" if agg == best else ""
            logger.info(
                "  Config %2d | W=%-3d latent=%-2d channels=%-10s | pr_auc=%.4f +/- %.4f | roc_auc=%.4f | epoch=%.1f%s",
                agg.config_id, agg.W, agg.latent_dim, agg.encoder_channels,
                agg.mean_val_pr_auc, agg.std_val_pr_auc, agg.mean_val_roc_auc, agg.mean_best_epoch, flag,
            )
        logger.info("=" * 70)
        logger.info(
            "HP_AE_best: W=%d, latent_dim=%d, encoder_channels=%s | pr_auc=%.4f +/- %.4f",
            best.W, best.latent_dim, best.encoder_channels, best.mean_val_pr_auc, best.std_val_pr_auc,
        )

        if generate_plots:
            plot_paths = generate_sensitivity_plots_ae(aggregated, output_dir, best=best)
        write_validated_params_ae(best, config, params_path)

        return {
            "best_config": best,
            "aggregated": aggregated,
            "n_runs": len(rows),
            "n_configs": len(aggregated),
            "csv_path": str(csv_path),
            "plot_paths": [str(p) for p in plot_paths],
            "params_path": str(params_path),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze validation results and select best config (AE or AAE)"
    )
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Path to validation results CSV",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Directory for sensitivity plots (default: reports/figures/)",
    )
    parser.add_argument(
        "--params-out", type=Path, default=None,
        help="Output path for params_validated_{ae|aae}.yaml",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip generating sensitivity plots",
    )
    parser.add_argument(
        "--aae", action="store_true",
        help="Analyze AAE results (default: AE)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )

    run_analysis(
        csv_path=args.input,
        output_dir=args.output_dir,
        params_path=args.params_out,
        generate_plots=not args.no_plots,
        is_aae=args.aae,
    )


if __name__ == "__main__":
    main()
