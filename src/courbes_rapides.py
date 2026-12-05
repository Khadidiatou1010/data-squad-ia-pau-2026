"""Courbe d'apprentissage RAPIDE (pour explorer ; les chiffres finaux restent ceux à 5 groupes).

Pourquoi l'ancienne version est si lente : pour chaque modèle, elle refait la validation complète
à 5 groupes pour chaque fraction (et chaque tirage). Avec seeds=(0,), cela fait 4 × 5 = 20
entraînements et 20 évaluations sur ~2 millions de paires, soit des heures pour hybride ou gbm_delta.

Ce qui change ici (même logique, beaucoup moins de calcul) :
1. UN seul découpage : 25 % des cellules en test (toujours les mêmes), 75 % disponibles.
2. Fractions EMBOÎTÉES de ces 75 % : les 10 % sont inclus dans les 25 %, eux-mêmes dans les 50 %...
   Les écarts entre points viennent donc vraiment de la quantité de données, pas du hasard du tirage.
3. Une origine toutes les 32 lignes au lieu de 8 sur les cellules de test (4 fois moins de paires).
   Les cibles restent toutes les 8 lignes et la métrique reste la MAE_macro.
Au total : 4 entraînements (dont 3 petits) et 4 évaluations légères par modèle, soit environ
20 à 40 fois plus vite.

Utilisation dans A_evaluation :
    from src.courbes_rapides import courbe_rapide, tracer
    COURBES = pd.concat([courbe_rapide(nom, df) for nom in ["mean_rate", "gbm_delta", "hybride"]])
    display(COURBES.pivot(index="fraction", columns="modele", values="mae_macro"))
    tracer(COURBES);
"""
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src import experiments as xp
from src.data import (COL_CELL, COL_EFC, COL_INDEX, COL_TARGET, FEATURES, cell_folds)

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGS = Path(__file__).resolve().parents[1] / "figures" / "evaluation"


def mae_macro_rapide(model, predict_fn, df, test_cells, origin_stride=32, target_stride=8):
    """Comme evaluate_cells (protocole officiel), mais une origine toutes les origin_stride lignes."""
    maes = []
    for cell in test_cells:
        g = df[df[COL_CELL] == cell].sort_values(COL_INDEX)
        efc, truth = g[COL_EFC].to_numpy(float), g[COL_TARGET].to_numpy(float)
        X = g[FEATURES].reset_index(drop=True)
        m = deepcopy(model)
        err, n = 0.0, 0
        for o in range(0, len(g), origin_stride):
            tgt = np.arange(o + target_stride, len(g), target_stride)
            tgt = tgt[efc[tgt] > efc[o]]
            if not tgt.size:
                continue
            pred = np.asarray(predict_fn(m, X.iloc[: o + 1].copy(), efc[tgt]), dtype=float)
            err += np.abs(pred - truth[tgt]).sum()
            n += len(tgt)
        if n:
            maes.append(err / n)
    return float(np.mean(maes))


def courbe_rapide(nom, df, fractions=(0.1, 0.25, 0.5, 1.0), origin_stride=32, seed=0):
    fit, predict, _ = xp.load_model(nom)
    train_cells, test_cells = next(cell_folds(df, n_splits=4))          # 75 % / 25 %
    ordre = np.random.default_rng(seed).permutation(np.asarray(train_cells))
    lignes = []
    for f in fractions:
        cells = ordre[: max(3, int(round(f * len(ordre))))]             # fractions emboîtées
        t0 = time.time()
        model = fit(df[df[COL_CELL].isin(cells)])
        mae = mae_macro_rapide(model, predict, df, test_cells, origin_stride)
        lignes.append({"modele": nom, "fraction": f, "n_train_cells": len(cells), "mae_macro": mae,
                       "secondes": round(time.time() - t0)})
        print(f"{nom:16s} {int(100 * f):3d} % ({len(cells):3d} cellules)  MAE_macro = {mae:.3f}"
              f"  ({lignes[-1]['secondes']} s)")
    res = pd.DataFrame(lignes)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / f"courbe_rapide_{nom}.csv", index=False)
    return res


def tracer(courbes, fname="courbe_apprentissage_rapide.png"):
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nom, g in courbes.groupby("modele"):
        g = g.sort_values("fraction")
        ax.plot(100 * g["fraction"], g["mae_macro"], marker="o", label=nom,
                color="#9e9e9e" if nom == "mean_rate" else None)
    ax.set(xlabel="Part des cellules d'entraînement (%)", ylabel="MAE_macro (points de SoH)",
           title="Moins de cellules d'essai, quelle précision ?")
    ax.set_xticks([10, 25, 50, 100])
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / fname, dpi=200)
    return fig
