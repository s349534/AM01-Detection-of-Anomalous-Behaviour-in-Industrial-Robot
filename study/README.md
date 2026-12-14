# study/ — materiale nostro, NON consegnato

Tutto quello che sta in questa cartella resta nel repository per studiare, ma è
escluso dallo zip di consegna. La consegna (codice, risultati, paper) è il resto
del repository.

## Creare lo zip di consegna

```bash
python study/make_submission.py      # crea AM01_submission.zip nella root
```

Lo script impacchetta l'ultimo **commit** (`git archive HEAD`) senza `study/`:
prima di lanciarlo committate tutto. I file non tracciati o ignorati (dati grezzi,
`logs/`, `.venv/`, file di build di LaTeX) non entrano mai nello zip.

## Contenuto

| Cartella | Cosa c'è |
| --- | --- |
| `docs/` | Materiale del corso (paper di Kim et al., slide dei progetti, template della proposta) e `documentation.md`, il diario del lavoro fatto. Attenzione: `documentation.md` è in parte superato; la fonte di verità è il codice con `config/params_validated.yaml`. |
| `ablations/` | Le ablation che il paper esclude, con codice e risultati. |
| `figures_exploration/` | Figure delle prime fasi (EDA, PCA, correlazione di Spearman, ricostruzioni con la vecchia pipeline MAE) e la sensitività dell'AAE su W della run con finestre separate. Non vengono rigenerate dal codice attuale. |
| `early_experiments/` | `analyze_split.py` (statistiche delle due metà delle registrazioni, con un percorso locale da adattare), `model_comparison_summary.json` (primo confronto, finestra 128, ottobre) e `fig_check_run_aae.py` (il notebook AAE convertito in script per controllare le figure, con percorsi locali; le figure ora le salvano direttamente i notebook in `reports/figures/diagnosis/`). |

## Ablation (`ablations/`)

I risultati stanno in `ablations/results/{tables,figures}/<nome>/`. Gli script
SLURM in `ablations/hpc/` sono quelli lanciati all'epoca dalla cartella `hpc/`:
leggono file di config (`config/params_<nome>.yaml`) che non sono più nel
repository; una copia è salvata accanto ai risultati.

| Ablation | Commit | Esito |
| --- | --- | --- |
| `chronological` — split cronologico invece che interleaved | `f588541` | AUC un po' più alte ma soglia inutilizzabile (FPR = 1): giustifica lo split interleaved. |
| `control_w64` — AE con W = 64 (run a finestre separate) | `a6d89db` | ROC 0.744: a parità di finestra l'AAE batteva l'AE. |
| `aae_latent` — discriminatore sul latente invece che sull'output | `124e174` | ROC 0.810 / PR 0.796, non meglio dell'AAE sull'output. |
| `score_variants` — varianti dello score calcolate a posteriori | `e883ff9` | Aiuta solo lo smoothing, e più all'AE. Scartate (lo score deve restare l'MSE). Rilancio: `uv run python study/ablations/score_variants.py`. |

I log SLURM delle run stanno in `logs/` (ignorata da git, solo in locale).
