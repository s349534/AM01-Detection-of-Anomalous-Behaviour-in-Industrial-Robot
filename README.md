# AM01 - Detection of Anomalous Behaviour in Industrial Robot

Machine Learning in Applications, Politecnico di Torino (project 2026/AM01).

Francesco D'Angelo (s349534), Adamo Nardelli (s346463), Miriana Sette (s349110),
Michelangelo Ungolo (s349109).

## Goal

Detect when a Kuka industrial robot moves more slowly than normal, and evaluate
whether an **adversarial autoencoder (AAE)** improves on a plain convolutional
**autoencoder (AE)** for this task. Both models are trained on normal data only;
the labelled slow recording is used for validation (model selection and threshold)
and for the final test (semi-supervised setting). The anomaly score is the mean
squared reconstruction error of a window.

## Results

Test set, mean ± std over 5 seeds (42, 123, 7, 5, 17), same architecture, window
size (W = 64) and latent size (32) for both models:

| Model | ROC-AUC | PR-AUC | F1 |
| --- | --- | --- | --- |
| AE  | 0.813 ± 0.047 | 0.809 ± 0.037 | 0.693 ± 0.051 |
| AAE | 0.876 ± 0.029 | 0.852 ± 0.028 | 0.739 ± 0.035 |

Per-seed numbers and all other metrics are in `reports/tables/`; the full analysis
is in the paper (`paper/`).

## Repository structure

```
├── src/                  # code
│   ├── data/             #   preprocessing, interleaved partitioning, windowed datasets
│   ├── models/           #   AE, AAE, training loops, final training (train_ae, train_aae)
│   ├── validation/       #   hyper-parameter search on validation, sensitivity plots
│   ├── evaluation/       #   metrics, threshold calibration, evaluation CLI
│   ├── utils/            #   config loader, seeding, device, plotting helpers
│   └── main.py           #   simple local entry point
├── config/
│   ├── config.yaml       # paths and project metadata
│   ├── params.yaml       # search space and default hyper-parameters
│   └── params_validated.yaml  # final configuration selected on validation
├── tests/                # pytest unit tests
├── notebooks/            # data exploration and model diagnosis (seed 42)
├── hpc/                  # SLURM scripts for the PoliTO Legion cluster (see hpc/README.md)
├── data/processed/       # scaler, statistics and manifest of the partitioning
├── reports/              # results
│   ├── tables/           #   validation grids and final test metrics per seed
│   ├── figures/          #   sensitivity plots and test confusion matrices
│   │   └── diagnosis/    #   score distributions, reconstructions, discriminator (from notebooks/04_*)
│   └── checkpoints/      #   final AE / AAE weights, one per seed
└── paper/                # LaTeX source and PDF of the report
    ├── data/             #   data of the pgfplots figures
    └── scripts/          #   export_figure_data.py, regenerates paper/data/
```

## Setup

Dependencies are managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml`,
`uv.lock`; `requirements.txt` is exported from the lock file).

```bash
uv sync
```

The raw dataset is not included. Put `KukaNormal.npy`, `KukaSlow.npy` and
`KukaColumnNames.npy` in `data/raw/`.

## Reproducing the results

The full pipeline is `hpc/slurm_full_pipeline.sh` (run on the cluster). The same
steps can be run locally from the project root:

```bash
# 1. Preprocessing and partitioning
uv run python -m src.data.preprocessing --config config/params_validated.yaml

# 2. AE: search on validation, then final training on 5 seeds
uv run python -m src.validation.run_search_ae --no-resume --max-val-epochs 300 --seed 42 --grid capacity
uv run python -m src.validation.analyze_results
uv run python -m src.models.train_ae --config config/params_validated.yaml --seeds 42 123 7 5 17

# 3. AAE: search on validation (W and latent size shared with the AE), then final training
uv run python -m src.validation.run_search_aae --no-resume --max-val-epochs 300 --seed 42 --grid tuned
uv run python -m src.validation.analyze_results --aae
uv run python -m src.models.train_aae --config config/params_validated.yaml --seeds 42 123 7 5 17
```

To evaluate the provided AE checkpoints without retraining:

```bash
uv run python -m src.evaluation --checkpoint reports/checkpoints/ae_baseline_seed42.pth
```

The paper figures are regenerated from the checkpoints with
`uv run python paper/scripts/export_figure_data.py`, then the paper is compiled
with `latexmk -pdf` inside `paper/`.

## Tests

```bash
uv run pytest
```
