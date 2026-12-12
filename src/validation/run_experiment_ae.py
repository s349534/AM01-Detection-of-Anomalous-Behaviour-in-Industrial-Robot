"""Single-run experiment: train + evaluate a vanilla AE (project_plan.md §3.1).

This module provides :func:`train_and_evaluate_ae`, the atomic unit invoked by
``run_search_ae.py`` for each sampled hyperparameter configuration.

Workflow per run (Stage 1 - Model Selection):
    1. Set seed for reproducibility (one of VALIDATION_SEEDS: 7, 42, 123)
    2. Build DataLoaders from processed artifacts (train, val_normal, val_anomaly)
    3. Instantiate ``SequenceAutoencoder`` from config
    4. Train with early stopping on validation normal reconstruction loss
    5. Compute reconstruction errors on val_normal + val_anomaly (HP selection set)
    6. Compute ROC-AUC and PR-AUC on validation (threshold-free, no binarization)
    7. Return dict with val_roc_auc, val_pr_auc (no test metrics, no threshold)

Robust hyperparameter selection (§4.8.6):
    ``run_search_ae.py`` invokes this function **3 times per configuration**,
    each with a different fixed seed from ``VALIDATION_SEEDS = [7, 42, 123]``.
    Results are aggregated (mean ± std) in ``analyze_results.py`` before
    best-config selection.

Validation set composition (HP selection):
    - val_normal: interleaved chunks from normal recording
    - val_anomaly: interleaved chunks from slow recording

Test set is NOT accessed in this stage.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch

from src.data.dataset import build_dataloaders
from src.models.autoencoder import SequenceAutoencoder
from src.models.training import fit_autoencoder
from src.models.inference import compute_errors_on_loader, compute_val_auc
from src.utils.config import get_param
from src.utils.device import check_cuda_available
from src.evaluation.metrics import calculate_auc
from src.utils.seed import set_seed
from src.validation.search_space import format_channels

logger = logging.getLogger(__name__)


def train_and_evaluate_ae(
    config: dict[str, Any],
    run_id: int = 0,
    seed: int = 42,
    max_val_epochs: int | None = None,
    device: str | torch.device | None = None,
    patience: int | None = None,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Train a single AE configuration and evaluate on validation (Stage 1).

    This is the Model Selection stage: computes ROC-AUC and PR-AUC on
    val_normal + val_anomaly WITHOUT any threshold.

    Parameters
    ----------
    config : dict
        Full config dict.  Must contain ``data.window_size``,
        ``training.batch_size``, ``paths.data_processed``, plus the
        ``model.*`` keys that may have been overwritten by a
        ParameterSampler sample.
    run_id : int
        Identifier for this search run (written to CSV).
    seed : int
        Random seed for reproducibility.
    max_val_epochs : int or None
        Max epochs for this validation run. Overrides config ``training.validation_epochs``
        if provided. If not provided, reads from ``config["training"]["validation_epochs"]``.
    device : str | torch.device | None
        Device to train/evaluate on. ``None`` → auto-detect.
    patience : int or None
        Early Stopping patience for validation runs. If None, reads from
        ``config["training"]["early_stopping"]["patience"]`` (default 10).
    num_workers : int
        Number of DataLoader workers for parallel data loading. Default 0.

    Returns
    -------
    dict
        Result row for CSV (Stage 1 format)::

            {
                "run_id": int,
                "W": int,
                "latent_dim": int,
                "val_roc_auc": float,   # ROC-AUC on validation (threshold-free)
                "val_pr_auc": float,    # PR-AUC on validation (threshold-free)
                "best_epoch": int,
                "train_time_sec": float,
                "seed": int,
            }

        No test metrics, no threshold, no F1.
    """
    set_seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    # --- Early GPU check: fail fast if CUDA not actually usable ---
    if dev.type == "cuda":
        try:
            check_cuda_available(dev)
        except RuntimeError as e:
            logger.error("GPU check failed in run_id=%d: %s", run_id, e)
            raise

    # --- Extract hyperparameters from config ---
    window_size = int(get_param(config, "data.window_size", 256))
    latent_dim = int(get_param(config, "model.latent_dim", 16))
    enc_channels = tuple(get_param(config, "model.encoder.conv_channels", [64, 32, 16]))
    batch_size = int(get_param(config, "training.batch_size", 256))
    # Use validation_epochs from config; CLI max_val_epochs overrides if provided
    val_epochs_cfg = get_param(config, "training.validation_epochs", None)
    if max_val_epochs is not None:
        epochs = int(max_val_epochs)
    elif val_epochs_cfg is not None:
        epochs = int(val_epochs_cfg)
    else:
        raise ValueError("training.validation_epochs not set in config and --max-val-epochs not provided")
    lr = float(get_param(config, "training.learning_rate", 1e-3))
    weight_decay = float(get_param(config, "training.weight_decay", 0.0))
    patience = patience if patience is not None else int(
        get_param(config, "training.early_stopping.patience", 10)
    )
    min_delta = float(get_param(config, "training.early_stopping.min_delta", 1e-4))
    grad_clip = float(get_param(config, "training.grad_clip", 1.0))
    num_workers = int(get_param(config, "training.num_workers", num_workers))
    loss_name = get_param(config, "training.loss", "mae")
    metric = get_param(config, "training.reconstruction_metric", "mae")

    logger.info(
        "Run %d (seed=%d): W=%d, latent_dim=%d, channels=%s, epochs=%d",
        run_id, seed, window_size, latent_dim, list(enc_channels), epochs,
    )

    # --- Build dataloaders (3 loaders only: train, val_normal, val_anomaly) ---
    loaders = build_dataloaders(
        config,
        partitions=["train", "val_normal", "val_anomaly"],
        batch_size=batch_size,
        num_workers=num_workers,
    )

    train_loader = loaders["train"]
    val_normal_loader = loaders["val_normal"]
    val_anomaly_loader = loaders["val_anomaly"]

    # --- Instantiate model ---
    model = SequenceAutoencoder.from_config(config)
    model.to(dev)

    # --- Train + Early Stopping (uses val_normal only) ---
    start_time = time.time()

    # No checkpoint during validation search: early stopping keeps best weights
    # in memory and the checkpoint would only be a temp file /tmp that gets
    # deleted immediately.  The real checkpoint is saved by train_ae.py (Stage 2).
    history = fit_autoencoder(
        model=model,
        train_loader=train_loader,
        val_loader=val_normal_loader,        # early stopping on val_normal
        epochs=epochs,
        learning_rate=lr,
        weight_decay=weight_decay,
        patience=patience,
        min_delta=min_delta,
        grad_clip=grad_clip,
        device=dev,
        loss=loss_name,
    )

    train_time_sec = time.time() - start_time
    best_epoch = history.get("best_epoch", 0) if history else 0

    # --- HP Selection: ROC-AUC + PR-AUC on Validation (val_normal + val_anomaly) ---
    # Using classic MAE scoring (inference only).
    val_auc = compute_val_auc(
        model=model,
        val_normal_loader=val_normal_loader,
        val_anomaly_loader=val_anomaly_loader,
        device=dev,
        metric=metric,
    )

    logger.info(
        "Run %d done: val_roc_auc=%.4f, val_pr_auc=%.4f, best_epoch=%d, time=%.1fs",
        run_id,
        val_auc["roc_auc"], val_auc["pr_auc"], best_epoch, train_time_sec,
    )

    # --- Return result row (Stage 1 CSV format) ---
    result: dict[str, Any] = {
        "run_id": run_id,
        "W": window_size,
        "latent_dim": latent_dim,
        "encoder_channels": format_channels(enc_channels),
        "val_roc_auc": round(val_auc["roc_auc"], 6),
        "val_pr_auc": round(val_auc["pr_auc"], 6),
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time_sec, 2),
        "seed": seed,
    }

    return result