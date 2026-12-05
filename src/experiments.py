"""Expériences d'évaluation du poste A : tableau des résultats, courbe d'apprentissage, transfert entre
corpus, fréquence des check-ups, et passage par les scripts officiels.

Chaque fonction prend un modèle par son nom (fichier src/models/<nom>.py avec fit et predict) : quand B,
C ou D fusionnent un nouveau modèle, il suffit d'ajouter son nom à la liste du notebook A_evaluation.
"""
import importlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics
from src.data import (COL_CELL, COL_DOMAIN, COL_EFC_LAST_CU, COL_HAS_CU, COL_INDEX, COL_SOH_LAST_CU,
                      cell_folds, domain_folds, export_validation_set, subsample_cells)
from src.evaluate import evaluate_cells

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures" / "evaluation"
TABLE = RESULTS / "tableau_resultats.csv"


# --------------------------------------------------------------------------- modèles
def list_models():
    """Noms des modèles disponibles dans src/models/ (ceux qui exposent fit et predict)."""
    names = []
    for p in sorted((ROOT / "src" / "models").glob("*.py")):
        if p.stem.startswith("_"):
            continue
        mod = importlib.import_module(f"src.models.{p.stem}")
        if hasattr(mod, "fit") and hasattr(mod, "predict"):
            names.append(p.stem)
    return names


def load_model(name):
    """Renvoie (fit, predict, predict_interval ou None) du module src/models/<name>.py."""
    mod = importlib.import_module(f"src.models.{name}")
    return mod.fit, mod.predict, getattr(mod, "predict_interval", None)


# --------------------------------------------------------------------------- cœur
def evaluate_pairs(name, df, protocol="cellules", n_splits=5, train_fraction=1.0, seed=0, train_df=None):
    """Évalue un modèle et renvoie le tableau des paires (une ligne par couple origine-cible).

    protocol = "cellules" (GroupKFold par cellule) ou "corpus" (leave-one-domain-out).
    train_df permet d'entraîner sur des données modifiées (ex. check-ups raréfiés) en testant sur df.
    """
    fit, predict, interval = load_model(name)
    train_df = df if train_df is None else train_df
    folds = cell_folds(df, n_splits) if protocol == "cellules" else domain_folds(df)
    out = []
    for k, (tr, te) in enumerate(folds):
        if train_fraction < 1.0:
            tr = subsample_cells(tr, train_fraction, seed + k)
        model = fit(train_df[train_df[COL_CELL].isin(tr)])
        _, pairs = evaluate_cells(model, predict, df, te, return_pairs=True, interval_fn=interval)
        out.append(pairs.assign(fold=k, n_train_cells=len(tr)))
    return pd.concat(out, ignore_index=True).assign(modele=name, protocole=protocol,
                                                   train_fraction=train_fraction, seed=seed)


def record(name, protocol, pairs, note=""):
    """Ajoute (ou remplace) la ligne du modèle dans results/tableau_resultats.csv."""
    RESULTS.mkdir(exist_ok=True)
    row = {"modele": name, "protocole": protocol, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
           **metrics.resume(pairs), "note": note}
    tab = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame()
    if len(tab):
        tab = tab[~((tab["modele"] == name) & (tab["protocole"] == protocol))]
    tab = pd.concat([tab, pd.DataFrame([row])], ignore_index=True).sort_values(["protocole", "mae_macro"])
    tab.to_csv(TABLE, index=False)
    return tab


def run_model(name, df, note=""):
    """Validation par cellule + transfert par corpus, enregistrés dans le tableau. Renvoie les paires."""
    p_cell = evaluate_pairs(name, df, "cellules")
    record(name, "cv_cellules", p_cell, note)
    p_dom = evaluate_pairs(name, df, "corpus")
    record(name, "transfert_corpus", p_dom, note)
    print(f"{name} | validation par cellule : {metrics.mae_macro(p_cell):.3f} | transfert par corpus : {metrics.mae_macro(p_dom):.3f}")
    return p_cell, p_dom


# --------------------------------------------------------------------------- analyses demandées par Daher
def learning_curve(name, df, fractions=(0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2)):
    """MAE_macro selon la part des cellules d'entraînement (test toujours sur des cellules entières)."""
    rows = []
    for f in fractions:
        for s in (seeds if f < 1.0 else (0,)):
            p = evaluate_pairs(name, df, "cellules", train_fraction=f, seed=s)
            rows.append({"modele": name, "fraction": f, "seed": s, "n_train_cells": int(p["n_train_cells"].median()),
                         "mae_macro": metrics.mae_macro(p)})
    res = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / f"courbe_apprentissage_{name}.csv", index=False)
    return res


def thin_checkups(df, keep_every=2):
    """Simule des check-ups moins fréquents : ne garde qu'un CU sur `keep_every` dans chaque cellule.

    soh_last_cu et EFC_last_cu sont remplacés par ceux du dernier CU conservé (le 1er CU est toujours
    gardé). La cible soh_pct ne change pas : on mesure l'effet sur la prévision d'avoir moins de mesures.
    """
    if keep_every <= 1:
        return df.copy()
    out = df.sort_values([COL_CELL, COL_INDEX]).copy()
    key = out[COL_EFC_LAST_CU].fillna(-1.0)
    new_event = key.ne(key.groupby(out[COL_CELL]).shift()).astype(int)
    event_id = new_event.groupby(out[COL_CELL]).cumsum() - 1          # 0 = premier état observé
    kept_id = (event_id // keep_every) * keep_every
    first = out.assign(_eid=event_id).groupby([COL_CELL, "_eid"])[[COL_SOH_LAST_CU, COL_EFC_LAST_CU]].first()
    idx = pd.MultiIndex.from_arrays([out[COL_CELL], kept_id])
    out[COL_SOH_LAST_CU] = first[COL_SOH_LAST_CU].reindex(idx).to_numpy()
    out[COL_EFC_LAST_CU] = first[COL_EFC_LAST_CU].reindex(idx).to_numpy()
    out[COL_HAS_CU] = out[COL_EFC_LAST_CU].notna()
    return out


def cu_frequency(name, df, keep_every=(1, 2, 3, 4)):
    """MAE_macro quand on ne dispose que d'un check-up sur k (entraînement et test raréfiés)."""
    rows = []
    for k in keep_every:
        d = thin_checkups(df, k)
        p = evaluate_pairs(name, d, "cellules")
        rows.append({"modele": name, "un_cu_sur": k, "mae_macro": metrics.mae_macro(p),
                     "efc_depuis_cu_median": float(p["efc_depuis_cu"].median())})
    res = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / f"frequence_cu_{name}.csv", index=False)
    return res


# --------------------------------------------------------------------------- scripts officiels
def run_official(submission_dirs, df, test_cells, workdir=None):
    """Évalue des dossiers de soumission avec officiel/evaluate_submissions.py sur nos cellules de test.

    submission_dirs : liste de dossiers (ex. ma_soumission/, data/submissions/gru_simple/).
    Le modèle doit déjà être entraîné (poids dans son dossier). Renvoie le classement officiel.
    """
    work = Path(workdir or ROOT / "data" / "_validation_officielle")
    if work.exists():
        shutil.rmtree(work)
    val = export_validation_set(df, test_cells, work / "val")
    subs = work / "submissions"; subs.mkdir(parents=True)
    for d in submission_dirs:
        d = Path(d)
        shutil.copytree(d, subs / d.name, ignore=shutil.ignore_patterns("__pycache__"))
    cmd = [sys.executable, str(ROOT / "officiel" / "evaluate_submissions.py"), "--data-dir", str(val),
           "--submissions", str(subs), "--output", str(work / "runs")]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout[-1500:], proc.stderr[-1500:])
    runs = sorted((work / "runs").glob("run_*"))
    return pd.read_csv(runs[-1] / "classement.csv") if runs else None


# --------------------------------------------------------------------------- figures
def plot_learning_curves(curves: pd.DataFrame, fname="courbe_apprentissage.png"):
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, g in curves.groupby("modele"):
        s = g.groupby("fraction")["mae_macro"].agg(["mean", "min", "max"])
        ax.plot(100 * s.index, s["mean"], marker="o", label=name)
        ax.fill_between(100 * s.index, s["min"], s["max"], alpha=0.15)
    ax.set(xlabel="Part des cellules d'entraînement (%)", ylabel="MAE_macro (points de SoH)",
           title="Effet de la quantité de données d'entraînement")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / fname, dpi=200)
    return fig


def plot_by_horizon(pairs_by_model: dict, fname="mae_par_horizon.png"):
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, p in pairs_by_model.items():
        t = metrics.mae_par_horizon(p)
        ax.plot(t.index.astype(str), t["mae_macro"], marker="o", label=name)
    ax.set(xlabel="Horizon de prévision (EFC)", ylabel="MAE_macro (points de SoH)",
           title="Erreur selon l'horizon de prévision")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / fname, dpi=200)
    return fig
