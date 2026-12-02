"""Tests for the AAE window grid (AAE-specific window size override)."""
from __future__ import annotations

import csv

import yaml

from src.models.adversarial_ae import resolve_aae_config
from src.validation.analyze_results import (
    aggregate_by_config_aae,
    load_results_csv,
    select_best_config_aae,
    write_validated_params_aae,
)
from src.validation.run_search_aae import CSV_COLUMNS
from src.validation.search_space import get_search_space_aae


def test_window_grid_has_8_configs():
    space = get_search_space_aae("window")
    assert space["aae.data.window_size"] == [32, 64]
    n = 1
    for values in space.values():
        n *= len(values)
    assert n == 8


def test_resolve_aae_config_overrides_only_copy():
    cfg = {"data": {"window_size": 32}, "aae": {"data": {"window_size": 64}}}
    resolved = resolve_aae_config(cfg)
    assert resolved["data"]["window_size"] == 64
    assert cfg["data"]["window_size"] == 32  # AE window untouched


def test_resolve_aae_config_without_override():
    cfg = {"data": {"window_size": 32}, "aae": {}}
    assert resolve_aae_config(cfg)["data"]["window_size"] == 32


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def test_analysis_writes_aae_window(tmp_path):
    rows = []
    run_id = 0
    for config_id, (adv, w, pr) in enumerate([(0.001, 32, 0.80), (0.001, 64, 0.90)], start=1):
        for seed in (7, 42, 123):
            run_id += 1
            rows.append({
                "run_id": run_id, "config_id": config_id, "adversarial_mode": "output",
                "reconstruction_weight": 1.0, "adversarial_weight": adv,
                "discriminator_lr_factor": 0.1, "W": w,
                "discriminator_hidden_layers": "[16, 8]", "val_roc_auc": pr,
                "best_val_pr_auc": pr, "best_val_f1": 0.0, "best_epoch": 100,
                "train_time_sec": 1.0, "seed": seed,
            })
    csv_path = tmp_path / "val.csv"
    _write_csv(csv_path, rows)

    agg = aggregate_by_config_aae(load_results_csv(csv_path, is_aae=True))
    best = select_best_config_aae(agg)
    assert best.window_size == 64

    base = {"data": {"window_size": 32}, "aae": {"training": {}, "discriminator": {}}}
    out = tmp_path / "params.yaml"
    write_validated_params_aae(best, base, out)
    written = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert written["data"]["window_size"] == 32
    assert written["aae"]["data"]["window_size"] == 64
