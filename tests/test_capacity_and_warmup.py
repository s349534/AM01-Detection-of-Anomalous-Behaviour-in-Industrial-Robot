"""Tests for the shared-capacity AE grid, the 'tuned' AAE grid and the AAE warm-up."""
from __future__ import annotations

import csv

import pytest
import torch
import yaml
from sklearn.model_selection import ParameterGrid
from torch.utils.data import DataLoader, TensorDataset

import src.models.adversarial_ae as aae_mod
from src.models.adversarial_ae import AdversarialAutoencoder, fit_aae
from src.models.autoencoder import SequenceAutoencoder
from src.validation.analyze_results import (
    aggregate_by_config,
    aggregate_by_config_aae,
    load_results_csv,
    select_best_config_ae,
    select_best_config_aae,
    write_validated_params_ae,
    write_validated_params_aae,
)
from src.validation.run_search_ae import CSV_COLUMNS as AE_COLUMNS
from src.validation.run_search_aae import CSV_COLUMNS as AAE_COLUMNS
from src.validation.search_space import (
    ENCODER_CHANNEL_PRESETS,
    format_channels,
    get_search_space_ae,
    get_search_space_aae,
    merge_search_sample,
    parse_channels,
)


def _write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ── search spaces ────────────────────────────────────────────────────────────
def test_channels_roundtrip():
    assert format_channels([64, 32, 16]) == "64-32-16"
    assert parse_channels("64-32-16") == (64, 32, 16)
    assert parse_channels("[128, 64, 32]") == (128, 64, 32)
    assert parse_channels((32, 16, 8)) == (32, 16, 8)


def test_ae_capacity_grid_has_18_configs_with_channels():
    samples = list(ParameterGrid(get_search_space_ae("capacity")))
    assert len(samples) == 18
    channels = {tuple(s["model.encoder.conv_channels"]) for s in samples}
    assert channels == {tuple(c) for c in ENCODER_CHANNEL_PRESETS.values()}
    assert {s["data.window_size"] for s in samples} == {32, 64}


def test_ae_base_grid_unchanged():
    assert len(list(ParameterGrid(get_search_space_ae()))) == 9


def test_aae_tuned_grid_budget_and_inheritance():
    space = get_search_space_aae("tuned")
    samples = list(ParameterGrid(space))
    assert len(samples) == 12
    # fewer configs than the AE capacity grid -> the AAE is not tuned more
    assert len(samples) < len(list(ParameterGrid(get_search_space_ae("capacity"))))
    # architecture is inherited from the AE, never searched by the AAE
    assert not any(
        "window_size" in k or "latent_dim" in k or "conv_channels" in k for k in space
    )
    assert {s["aae.training.warmup_epochs"] for s in samples} == {0, 20}


@pytest.mark.parametrize("channels", list(ENCODER_CHANNEL_PRESETS.values()))
@pytest.mark.parametrize("latent", [8, 16, 32])
def test_models_build_with_every_capacity(channels, latent):
    cfg = {
        "data": {"window_size": 32},
        "model": {"input_dim": 5, "latent_dim": latent, "encoder": {"conv_channels": channels}},
        "aae": {"discriminator": {"mode": "output"}},
        "paths": {"data_processed": "does/not/exist/"},
    }
    x = torch.randn(4, 32, 5)
    ae = SequenceAutoencoder.from_config(cfg)
    aae = AdversarialAutoencoder.from_config(cfg)
    assert ae.encoder_channels == tuple(channels)
    assert aae.encoder_channels == tuple(channels)
    assert ae(x).shape[-2:] in {(32, 5), (5, 32)}
    assert aae(x).shape[-2:] in {(32, 5), (5, 32)}


# ── analysis: AE writes channels, AAE inherits them and writes warm-up ───────
def test_ae_analysis_selects_and_writes_channels(tmp_path):
    rows, run_id = [], 0
    for cid, (w, lat, ch, pr) in enumerate(
        [(32, 8, "64-32-16", 0.80), (64, 16, "128-64-32", 0.90), (64, 16, "32-16-8", 0.70)],
        start=1,
    ):
        for seed in (7, 42, 123):
            run_id += 1
            rows.append({"run_id": run_id, "config_id": cid, "W": w, "latent_dim": lat,
                         "encoder_channels": ch, "val_roc_auc": pr, "val_pr_auc": pr,
                         "best_epoch": 100, "train_time_sec": 1.0, "seed": seed})
    path = tmp_path / "ae.csv"
    _write_csv(path, AE_COLUMNS, rows)

    agg = aggregate_by_config(load_results_csv(path))
    assert len(agg) == 3  # same (W, latent) with different channels stay separate
    best = select_best_config_ae(agg)
    assert best.encoder_channels == "128-64-32"

    base = {"data": {"window_size": 32},
            "model": {"latent_dim": 8, "encoder": {"conv_channels": [64, 32, 16]}},
            "aae": {"training": {"adversarial_weight": 0.001}}}
    out = tmp_path / "params.yaml"
    write_validated_params_ae(best, base, out)
    written = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert written["model"]["encoder"]["conv_channels"] == [128, 64, 32]
    assert written["data"]["window_size"] == 64 and written["model"]["latent_dim"] == 16

    # the AAE search merges its samples into this config: channels are inherited
    run_cfg = merge_search_sample(written, {"training.adversarial_weight": 0.003})
    assert run_cfg["model"]["encoder"]["conv_channels"] == [128, 64, 32]


def test_old_ae_csv_without_channels_still_loads(tmp_path):
    path = tmp_path / "old.csv"
    old_cols = [c for c in AE_COLUMNS if c != "encoder_channels"]
    _write_csv(path, old_cols, [{"run_id": 1, "config_id": 1, "W": 32, "latent_dim": 8,
                                 "val_roc_auc": 0.8, "val_pr_auc": 0.8, "best_epoch": 10,
                                 "train_time_sec": 1.0, "seed": 7}])
    agg = aggregate_by_config(load_results_csv(path))
    assert agg[0].encoder_channels == "64-32-16"


def test_aae_analysis_writes_warmup(tmp_path):
    rows, run_id = [], 0
    for cid, (wu, pr) in enumerate([(0, 0.80), (20, 0.90)], start=1):
        for seed in (7, 42, 123):
            run_id += 1
            rows.append({"run_id": run_id, "config_id": cid, "adversarial_mode": "output",
                         "reconstruction_weight": 1.0, "adversarial_weight": 0.001,
                         "discriminator_lr_factor": 0.5, "warmup_epochs": wu, "W": 64,
                         "encoder_channels": "64-32-16",
                         "discriminator_hidden_layers": "[16, 8]", "val_roc_auc": pr,
                         "best_val_pr_auc": pr, "best_val_f1": 0.0, "best_epoch": 100,
                         "train_time_sec": 1.0, "seed": seed})
    path = tmp_path / "aae.csv"
    _write_csv(path, AAE_COLUMNS, rows)
    best = select_best_config_aae(aggregate_by_config_aae(load_results_csv(path, is_aae=True)))
    assert best.warmup_epochs == 20

    base = {"data": {"window_size": 64}, "aae": {"training": {}, "discriminator": {}}}
    out = tmp_path / "params.yaml"
    write_validated_params_aae(best, base, out)
    written = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert written["aae"]["training"]["warmup_epochs"] == 20
    assert written["aae"]["training"]["discriminator_lr_factor"] == 0.5
    assert "data" not in written["aae"]  # shared window: no AAE override


# ── warm-up in the training loop ─────────────────────────────────────────────
def test_warmup_disables_adversarial_term_and_delays_early_stopping(monkeypatch):
    used_weights: list[float] = []

    def fake_epoch(**kwargs):
        used_weights.append(kwargs["adversarial_weight"])
        return 0.0, 0.0, 0.0

    # val loss improves during warm-up, then gets worse: if early stopping saw the
    # warm-up epochs it would restore plain-AE weights from epoch 3
    val_losses = iter([0.5, 0.4, 0.3, 0.9, 0.8, 0.85, 0.86, 0.87, 0.88, 0.89])
    monkeypatch.setattr(aae_mod, "train_epoch_aae", fake_epoch)
    monkeypatch.setattr(aae_mod, "validate_aae", lambda *a, **k: next(val_losses))

    model = AdversarialAutoencoder(input_dim=5, window_size=32, latent_dim=8,
                                   adversarial_mode="output")
    loader = DataLoader(TensorDataset(torch.randn(8, 32, 5)), batch_size=4)
    history = fit_aae(model, loader, loader, epochs=10, adversarial_weight=0.003,
                      patience=3, min_delta=0.0, device="cpu", warmup_epochs=3)

    assert used_weights[:3] == [0.0, 0.0, 0.0]
    assert all(w == 0.003 for w in used_weights[3:])
    assert history["best_epoch"] >= 4  # never a warm-up (plain AE) epoch
