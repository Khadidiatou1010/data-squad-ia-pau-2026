"""Évaluation commune de l'équipe.

Reproduit le protocole annoncé par Daher : depuis plusieurs origines par cellule
(toutes les ORIGIN_STRIDE lignes), on donne l'historique jusqu'à l'origine et on
demande le SoH aux EFC suivants. Métrique : MAE par cellule, puis moyenne (MAE_macro).

À FAIRE dès réception : remplacer `mae_macro` et `iter_origins` par le script
officiel s'il diffère (horizon, première origine, pondération).
Tout score annoncé à l'équipe doit sortir de ce fichier.
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import COL_CELL, COL_EFC, COL_TARGET, cell_folds, subsample_cells

ORIGIN_STRIDE = 8        # annoncé dans la vidéo Daher
FIRST_ORIGIN = 8         # à vérifier
HORIZON = None           # None = jusqu'à la fin de la cellule ; à vérifier
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def iter_origins(cell_df: pd.DataFrame):
    """Pour une cellule : (history_df, target_efc, y_true) pour chaque origine."""
    n = len(cell_df)
    for o in range(FIRST_ORIGIN, n - 1, ORIGIN_STRIDE):
        hist = cell_df.iloc[: o + 1]
        fut = cell_df.iloc[o + 1 :] if HORIZON is None else cell_df.iloc[o + 1 : o + 1 + HORIZON]
        yield hist, fut[COL_EFC].to_numpy(), fut[COL_TARGET].to_numpy()


def mae_macro(per_cell_mae: dict) -> float:
    return float(np.mean(list(per_cell_mae.values())))


def evaluate_model(fit_fn, predict_fn, df, train_cells, test_cells):
    """fit_fn(train_df) -> modèle ; predict_fn(modele, history_df, target_efc) -> SoH (%)."""
    model = fit_fn(df[df[COL_CELL].isin(train_cells)])
    per_cell = {}
    for cell in test_cells:
        cdf = df[df[COL_CELL] == cell]
        errs = []
        for hist, target_efc, y in iter_origins(cdf):
            pred = np.asarray(predict_fn(model, hist, target_efc), dtype=float)
            errs.append(np.abs(pred - y))
        if errs:
            per_cell[cell] = float(np.mean(np.concatenate(errs)))
    return per_cell


def cross_validate(name, author, fit_fn, predict_fn, df, n_splits=5,
                   train_fraction=1.0, seed=0, save=True):
    """Validation croisée par cellule ; écrit un CSV dans results/."""
    rows = []
    for k, (tr, te) in enumerate(cell_folds(df, n_splits)):
        if train_fraction < 1.0:
            tr = subsample_cells(tr, train_fraction, seed + k)
        per_cell = evaluate_model(fit_fn, predict_fn, df, tr, te)
        rows += [dict(modele=name, auteur=author, fold=k, cell_id=c, mae=m,
                      train_fraction=train_fraction, n_train_cells=len(tr), seed=seed)
                 for c, m in per_cell.items()]
    res = pd.DataFrame(rows)
    score = res["mae"].mean()
    print(f"{name} | fraction={train_fraction:.0%} | MAE_macro={score:.3f}")
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        res.to_csv(RESULTS_DIR / f"{name}_{int(train_fraction*100)}pct_{stamp}.csv", index=False)
    return score, res


def learning_curve(name, author, fit_fn, predict_fn, df,
                   fractions=(0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2)):
    """Courbe d'apprentissage : MAE_macro en fonction de la part de cellules d'entraînement."""
    out = []
    for f in fractions:
        for s in seeds if f < 1.0 else (0,):
            score, _ = cross_validate(name, author, fit_fn, predict_fn, df,
                                      train_fraction=f, seed=s)
            out.append(dict(modele=name, fraction=f, seed=s, mae_macro=score))
    return pd.DataFrame(out)
