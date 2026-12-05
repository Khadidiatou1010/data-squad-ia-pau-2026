"""Évaluation commune de l'équipe — reproduit officiel/evaluate_future_soh.py.

Protocole officiel (DOCUMENTATION_ETUDIANTS_v2.md, section Score) :
- pour chaque cellule de test, triée par point_index, une origine toutes les 8 lignes (0, 8, 16...) ;
- à chaque origine, cibles à origine+8, +16, ... jusqu'à la fin, en gardant celles dont l'EFC dépasse
  celui de l'origine ;
- le modèle est copié (deepcopy) au début de chaque cellule ; l'historique est donné jusqu'à l'origine
  incluse, avec les 27 colonnes de FEATURES seulement ;
- score : MAE par cellule, puis moyenne sur les cellules (MAE_macro, en points de SoH).

Tout score annoncé à l'équipe sort de ce fichier (ou des scripts officiels sur un export de validation).
Interface d'un modèle : fit(train_df) -> modele ; predict(modele, history_df, target_efc) -> np.ndarray.
Facultatif : predict_interval(modele, history_df, target_efc) -> (borne_basse, borne_haute), à 90 %.
"""
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (COL_CELL, COL_DOMAIN, COL_EFC, COL_EFC_LAST_CU, COL_INDEX, COL_TARGET, FEATURES,
                      cell_folds, domain_folds, subsample_cells)

ORIGIN_STRIDE = 8
TARGET_STRIDE = 8
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def evaluate_cells(model, predict_fn, df, test_cells, return_pairs=False, interval_fn=None):
    """Boucle officielle sur les cellules de test.

    Renvoie {cell_id: (domain_id, mae, n_paires)} ; avec return_pairs=True, renvoie aussi un DataFrame
    d'une ligne par paire (origine, cible) : horizon, EFC depuis le dernier CU, vrai SoH, SoH prédit,
    et bornes de l'intervalle si interval_fn est fourni. C'est la matière première de src/metrics.py.
    """
    out, pairs = {}, []
    for cell in test_cells:
        g = df[df[COL_CELL] == cell].sort_values(COL_INDEX)
        efc = g[COL_EFC].to_numpy(float)
        truth = g[COL_TARGET].to_numpy(float)
        efc_cu = g[COL_EFC_LAST_CU].to_numpy(float)
        dom = g[COL_DOMAIN].iloc[0]
        X = g[FEATURES].reset_index(drop=True)
        m = deepcopy(model)
        err, n = 0.0, 0
        for o in range(0, len(g), ORIGIN_STRIDE):
            tgt = np.arange(o + TARGET_STRIDE, len(g), TARGET_STRIDE)
            tgt = tgt[efc[tgt] > efc[o]]
            if not tgt.size:
                continue
            hist = X.iloc[: o + 1].copy()
            pred = np.asarray(predict_fn(m, hist, efc[tgt]), dtype=float)
            if pred.shape != tgt.shape or not np.isfinite(pred).all():
                raise ValueError(f"Prédiction invalide pour la cellule {cell} à l'origine {o}.")
            err += np.abs(pred - truth[tgt]).sum()
            n += len(tgt)
            if return_pairs:
                rec = {"cell_id": cell, "domain_id": dom, "origin": o, "efc_origin": efc[o],
                       "efc_depuis_cu": efc[o] - efc_cu[o], "horizon": efc[tgt] - efc[o],
                       "y_true": truth[tgt], "y_pred": pred}
                if interval_fn is not None:
                    lo, hi = interval_fn(m, hist, efc[tgt])
                    rec["y_low"], rec["y_high"] = np.asarray(lo, float), np.asarray(hi, float)
                pairs.append(pd.DataFrame(rec))
        if n:
            out[cell] = (dom, err / n, n)
    if return_pairs:
        return out, (pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame())
    return out


def _run(name, author, fit_fn, predict_fn, df, folds, label, train_fraction=1.0, seed=0, save=True):
    rows = []
    for k, (tr, te) in enumerate(folds):
        if train_fraction < 1.0:
            tr = subsample_cells(tr, train_fraction, seed + k)
        model = fit_fn(df[df[COL_CELL].isin(tr)])
        for c, (dom, mae, n) in evaluate_cells(model, predict_fn, df, te).items():
            rows.append(dict(modele=name, auteur=author, protocole=label, fold=k, cell_id=c,
                             domain_id=dom, mae=mae, n_paires=n, train_fraction=train_fraction,
                             n_train_cells=len(tr), seed=seed))
    res = pd.DataFrame(rows)
    score = res["mae"].mean()
    by_dom = res.groupby("domain_id")["mae"].mean().round(3).to_dict()
    print(f"{name} | {label} | fraction={train_fraction:.0%} | MAE_macro={score:.3f} | par corpus={by_dom}")
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        res.to_csv(RESULTS_DIR / f"{name}_{label}_{int(train_fraction*100)}pct_{stamp}.csv", index=False)
    return score, res


def cross_validate(name, author, fit_fn, predict_fn, df, n_splits=5, train_fraction=1.0, seed=0, save=True):
    """Validation croisée par cellule (GroupKFold)."""
    return _run(name, author, fit_fn, predict_fn, df, cell_folds(df, n_splits), "cv_cellules",
                train_fraction, seed, save)


def transfer_validate(name, author, fit_fn, predict_fn, df, save=True):
    """Leave-one-domain-out : entraîne sur les autres corpus, teste sur le corpus retiré."""
    return _run(name, author, fit_fn, predict_fn, df, domain_folds(df), "transfert_corpus", save=save)


def learning_curve(name, author, fit_fn, predict_fn, df,
                   fractions=(0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2)):
    """MAE_macro en fonction de la part de cellules d'entraînement (question centrale de Daher)."""
    out = []
    for f in fractions:
        for s in (seeds if f < 1.0 else (0,)):
            score, _ = cross_validate(name, author, fit_fn, predict_fn, df, train_fraction=f, seed=s)
            out.append(dict(modele=name, fraction=f, seed=s, mae_macro=score))
    return pd.DataFrame(out)
