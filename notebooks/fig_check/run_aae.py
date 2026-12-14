import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(r"C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot").resolve()
os.chdir(str(ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

fig_counter = [0]

import logging
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Il notebook gira sia da notebooks/ sia dalla root del progetto
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.utils.config import get_param, load_config
from src.utils.seed import set_seed

# Configurazione finale (selezionata in validazione), la stessa degli script di training
config = load_config(params_path=ROOT / "config" / "params_validated.yaml")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METRIC = str(get_param(config, "training.reconstruction_metric"))   # "mse"
W = int(get_param(config, "data.window_size"))                       # 64
SEEDS = [42, 123, 7, 5, 17]                                          # seed del training finale
set_seed(42)
print(f"ROOT={ROOT}\ndevice={DEVICE}  W={W}  score={METRIC}")

MODEL_KIND = "AAE"
SEED = 42

from src.models.adversarial_ae import AdversarialAutoencoder, resolve_aae_config
from src.models.autoencoder import SequenceAutoencoder

CKPT_DIR = ROOT / "reports" / "checkpoints"


def load_model(kind: str, seed: int):
    """Carica il checkpoint finale di AE ("AE") o AAE ("AAE") per un seed."""
    if kind == "AE":
        model = SequenceAutoencoder.from_config(config)
        path = CKPT_DIR / f"ae_baseline_seed{seed}.pth"
    else:
        model = AdversarialAutoencoder.from_config(resolve_aae_config(config))
        path = CKPT_DIR / f"aae_final_seed{seed}.pth"
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(DEVICE).eval(), ckpt

from src.data.dataset import build_dataloaders
from src.evaluation.metrics import calculate_auc, evaluate_threshold, find_optimal_threshold
from src.models.inference import compute_errors_on_loader

model, ckpt = load_model(MODEL_KIND, SEED)
loaders = build_dataloaders(config, batch_size=256, num_workers=0)
cols = np.load(ROOT / "data" / "processed" / "selected_columns.npy", allow_pickle=True).astype(str)
cols = np.array([c.replace("machine_nameKuka Robot_", "") for c in cols])   # nomi brevi per i grafici
print(f"{MODEL_KIND} seed {SEED}: best epoch {ckpt['history']['best_epoch']}, {len(cols)} canali")
print({k: len(v.dataset) for k, v in loaders.items()})

@torch.no_grad()
def element_errors(loader):
    out = []
    for x, _ in loader:
        x = x.to(DEVICE)
        out.append(((model(x) - x) ** 2).cpu().numpy())
    return np.concatenate(out)


SPLITS = ["val_normal", "val_anomaly", "test_normal", "test_anomaly"]
E = {s: element_errors(loaders[s]) for s in SPLITS}
S = {s: E[s].mean(axis=(1, 2)) for s in SPLITS}
S["train"] = compute_errors_on_loader(model, loaders["train"], DEVICE, metric=METRIC)

check = compute_errors_on_loader(model, loaders["test_anomaly"], DEVICE, metric=METRIC)
print(f"Differenza massima con compute_errors_on_loader: {np.abs(check - S['test_anomaly']).max():.1e}")


def auc_of(s_normal, s_anomaly):
    y = np.r_[np.zeros(len(s_normal)), np.ones(len(s_anomaly))]
    return calculate_auc(y, np.r_[s_normal, s_anomaly])

mu = np.zeros(len(cols)); n = 0
for x, _ in loaders["train"]:
    mu += x.sum(dim=(0, 1)).numpy(); n += x.shape[0] * x.shape[1]
mu /= n


def mse_mean_predictor(loader):
    return np.concatenate([((x.numpy() - mu) ** 2).mean(axis=(1, 2)) for x, _ in loader])


Z = {s: mse_mean_predictor(loaders[s]) for s in SPLITS}
tab = pd.DataFrame({
    "MSE modello (media)": {s: S[s].mean() for s in SPLITS},
    "MSE banale (media)": {s: Z[s].mean() for s in SPLITS},
})
tab["rapporto"] = tab.iloc[:, 0] / tab.iloc[:, 1]
print(tab.to_string())
for part in ("val", "test"):
    a_m = auc_of(S[f"{part}_normal"], S[f"{part}_anomaly"])
    a_z = auc_of(Z[f"{part}_normal"], Z[f"{part}_anomaly"])
    print(f"{part:4s}: ROC-AUC modello {a_m['roc_auc']:.3f} (PR {a_m['pr_auc']:.3f})   "
          f"predittore banale {a_z['roc_auc']:.3f} (PR {a_z['pr_auc']:.3f})")

from scipy.stats import ks_2samp

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, part in zip(axes, ("val", "test")):
    sn, sa = S[f"{part}_normal"], S[f"{part}_anomaly"]
    bins = np.linspace(min(sn.min(), sa.min()), max(sn.max(), sa.max()), 50)
    ax.hist(sn, bins=bins, density=True, alpha=0.65, label=f"normal ({len(sn)})", color="#1f77b4")
    ax.hist(sa, bins=bins, density=True, alpha=0.65, label=f"slow ({len(sa)})", color="#ff7f0e")
    y_val = np.r_[np.zeros(len(S["val_normal"])), np.ones(len(S["val_anomaly"]))]
    thr, _ = find_optimal_threshold(y_val, np.r_[S["val_normal"], S["val_anomaly"]])
    ax.axvline(thr, color="red", ls="--", lw=2, label=f"soglia = {thr:.4f}")
    ks = ks_2samp(sn, sa)
    ax.set_title(f"{part.upper()}: KS = {ks.statistic:.3f}")
    ax.set_xlabel("MSE per finestra")
    ax.set_ylabel("Densità")
    ax.legend(loc="upper left", fontsize=8)
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')


per_ch = pd.DataFrame({
    "normal": E["test_normal"].mean(axis=(0, 1)),
    "slow": E["test_anomaly"].mean(axis=(0, 1)),
}, index=cols)
per_ch["differenza"] = per_ch["slow"] - per_ch["normal"]
per_ch["grandezza"] = [c.split("_")[2].rstrip("XYZ1234") if c.startswith("sensor") else "elettrici" for c in cols]

top = per_ch.sort_values("differenza", ascending=False).head(15)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
top[["normal", "slow"]].plot.barh(ax=axes[0]); axes[0].invert_yaxis()
axes[0].set_title("15 canali con il maggiore aumento di errore sulle finestre slow"); axes[0].set_xlabel("MSE medio")
share = per_ch.groupby("grandezza")["differenza"].sum().clip(lower=0)
(share / share.sum()).sort_values().plot.barh(ax=axes[1])
axes[1].set_title("Quota dell'aumento di errore per tipo di grandezza")
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')
print(f"Canali con errore minore sulle slow che sulle normali: {int((per_ch['differenza'] < 0).sum())} su {len(cols)}")

fig, ax = plt.subplots(figsize=(8, 3.4))
for s, lab in (("test_normal", "normal"), ("test_anomaly", "slow")):
    ax.plot(E[s].mean(axis=(0, 2)), label=lab)
ax.set_xlabel("istante nella finestra"); ax.set_ylabel("MSE medio"); ax.legend()
ax.set_title("Errore medio per istante della finestra (test)")
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')

SPLIT_SAMPLE = 22528   # inizio della parte finale della registrazione slow

y_val = np.r_[np.zeros(len(S["val_normal"])), np.ones(len(S["val_anomaly"]))]
thr, _ = find_optimal_threshold(y_val, np.r_[S["val_normal"], S["val_anomaly"]])
starts = np.asarray(loaders["test_anomaly"].dataset.start_indices)
late = starts >= SPLIT_SAMPLE

fig, ax = plt.subplots(figsize=(12, 3.8))
# Score normali del test (tutti a bassi valori)
starts_norm = np.asarray(loaders["test_normal"].dataset.start_indices)
ax.scatter(starts_norm, S["test_normal"], s=8, color="#1f77b4", alpha=0.5, label="normal (test)")
# Score slow del test: blu = parte iniziale (sovrapposta a normal), arancione = parte finale (alta)
ax.scatter(starts, S["test_anomaly"], s=8, c=np.where(late, "#ff7f0e", "#1f77b4"), label="slow (test)")
ax.axvline(thr, color="red", ls="--", lw=1, label=f"soglia ({thr:.4f})")
ax.axhline(S["test_normal"].max(), color="#1f77b4", ls=":", lw=1.2, label="max score normale (test)")
ax.axvline(SPLIT_SAMPLE, color="gray", lw=1)
ax.set_xlabel("primo campione della finestra nella registrazione")
ax.set_ylabel("MSE per finestra"); ax.legend(loc="upper left", fontsize=8)
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')

for lab, mask in (("parte iniziale", ~late), ("parte finale", late)):
    a = auc_of(S["test_normal"], S["test_anomaly"][mask])
    print(f"{lab:15s}: {mask.sum():3d} finestre, ROC-AUC {a['roc_auc']:.3f}, "
          f"mediana score {np.median(S['test_anomaly'][mask]):.4f} (normali {np.median(S['test_normal']):.4f})")


gen = pd.DataFrame({s: {"media": S[s].mean(), "mediana": np.median(S[s]), "p95": np.percentile(S[s], 95)}
                    for s in ("train", "val_normal", "test_normal")}).T
gen["rapporto mediana / train"] = gen["mediana"] / gen.loc["train", "mediana"]
gen

from sklearn.metrics import precision_recall_curve

s_val = np.r_[S["val_normal"], S["val_anomaly"]]
p, r, t = precision_recall_curve(y_val, s_val)
f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)

y_test = np.r_[np.zeros(len(S["test_normal"])), np.ones(len(S["test_anomaly"]))]
s_test = np.r_[S["test_normal"], S["test_anomaly"]]
m = evaluate_threshold(y_test, s_test, thr)
pt, rt, _ = precision_recall_curve(y_test, s_test)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(t, f1); axes[0].axvline(thr, color="k", ls="--")
axes[0].set_xscale("log"); axes[0].set_xlabel("soglia"); axes[0].set_ylabel("F1 (validation)")
axes[1].plot(rt, pt); axes[1].plot(m["recall"], m["precision"], "o", color="crimson", label="soglia di validation")
axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Test"); axes[1].legend()
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')
print(f"Test alla soglia {thr:.4f}: precision {m['precision']:.3f}, recall {m['recall']:.3f}, F1 {m['f1']:.3f}, "
      f"ROC-AUC {m['roc_auc']:.3f}, PR-AUC {m['pr_auc']:.3f}")

def median_window(split):
    i = int(np.argsort(S[split])[len(S[split]) // 2])
    x, _ = loaders[split].dataset[i]
    with torch.no_grad():
        x_hat = model(x.unsqueeze(0).to(DEVICE))[0].cpu().numpy()
    return x.numpy(), x_hat, S[split][i]


channels = list(top.index[:3])
fig, axes = plt.subplots(2, 3, figsize=(14, 5.2), sharex=True)
for row, split in enumerate(("test_normal", "test_anomaly")):
    x, x_hat, sc = median_window(split)
    for col, ch in enumerate(channels):
        j = int(np.where(cols == ch)[0][0])
        axes[row, col].plot(x[:, j], label="input")
        axes[row, col].plot(x_hat[:, j], "--", label="ricostruzione")
        axes[row, col].set_title(f"{'normale' if row == 0 else 'slow'} (score {sc:.4f}) - {ch}", fontsize=9)
axes[0, 0].legend(fontsize=8)
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


@torch.no_grad()
def latent(loader):
    return np.concatenate([model.encode(x.to(DEVICE)).flatten(1).cpu().numpy() for x, _ in loader])


Zl = np.vstack([latent(loaders["test_normal"]), latent(loaders["test_anomaly"])])
emb = TSNE(n_components=2, init="pca", random_state=42, perplexity=30).fit_transform(
    PCA(n_components=50, random_state=42).fit_transform(Zl))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].scatter(*emb[y_test == 0].T, s=5, alpha=0.6, label="normal")
axes[0].scatter(*emb[y_test == 1].T, s=5, alpha=0.6, label="slow"); axes[0].legend()
axes[0].set_title("t-SNE del latente (test): classe")
sc = axes[1].scatter(*emb.T, s=5, c=np.log10(s_test), cmap="viridis")
plt.colorbar(sc, ax=axes[1], label="log10(score)"); axes[1].set_title("t-SNE del latente (test): score")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')

@torch.no_grad()
def d_scores(loader, reconstructed=False):
    out = []
    for x, _ in loader:
        x = x.to(DEVICE)
        if reconstructed:
            x = model(x)
        out.append(model.discriminate(x.transpose(1, 2)).squeeze(1).cpu().numpy())
    return np.concatenate(out)


D = {(s, rec): d_scores(loaders[s], rec) for s in ("test_normal", "test_anomaly") for rec in (False, True)}
fig, ax = plt.subplots(figsize=(9, 3.6))
for (s, rec), v in D.items():
    ax.hist(v, bins=50, density=True, alpha=0.5,
            label=f"{'normal' if s == 'test_normal' else 'slow'} - {'ricostruita' if rec else 'vera'}")
ax.set_xlabel("punteggio del discriminatore D(x)"); ax.legend(); ax.set_title("Discriminatore sul test")
plt.tight_layout(); fig_counter[0] += 1; plt.savefig(r'C:\Users\ungol\OneDrive\Desktop\Ing-Inf-PoliTo\secondo anno\secondo semestre\Machine Learning in Application\project\AM01\AM01-Detection-of-Anomalous-Behaviour-in-Industrial-Robot\notebooks\fig_check\fig_00.png', dpi=100, bbox_inches='tight'); print(f'salvato fig_00.png')

a = auc_of(-D[("test_normal", False)], -D[("test_anomaly", False)])
print(f"-D(x) come score di anomalia sulle finestre vere: ROC-AUC {a['roc_auc']:.3f}")
a = auc_of(D[("test_normal", True)], D[("test_normal", False)])
print(f"D distingue finestre normali vere da ricostruite: ROC-AUC {a['roc_auc']:.3f} (0.5 = non le distingue)")

a_val = auc_of(S["val_normal"], S["val_anomaly"]); a_test = auc_of(S["test_normal"], S["test_anomaly"])
print(f"{MODEL_KIND} seed {SEED}")
print(f"  rapporto MSE modello / predittore banale (test normal): {tab.loc['test_normal', 'rapporto']:.3f}")
print(f"  ROC-AUC validation {a_val['roc_auc']:.3f}, test {a_test['roc_auc']:.3f}; "
      f"PR-AUC validation {a_val['pr_auc']:.3f}, test {a_test['pr_auc']:.3f}")
print(f"  KS test normal vs slow: {ks_2samp(S['test_normal'], S['test_anomaly']).statistic:.3f}")
print(f"  ROC-AUC parte iniziale / finale della registrazione slow: "
      f"{auc_of(S['test_normal'], S['test_anomaly'][~late])['roc_auc']:.3f} / "
      f"{auc_of(S['test_normal'], S['test_anomaly'][late])['roc_auc']:.3f}")
print(f"  canali con il maggiore aumento di errore: {', '.join(top.index[:5])}")
print(f"  mediana score test normal / train: {gen.loc['test_normal', 'rapporto mediana / train']:.2f}")
print(f"  test alla soglia di validation: precision {m['precision']:.3f}, recall {m['recall']:.3f}, F1 {m['f1']:.3f}")
