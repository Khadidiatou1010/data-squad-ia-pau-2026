"""Ensemble pondéré de deux modèles (par défaut ARX + hybride), comme celui essayé par votre ami.

Prévision = w × modèle_1 + (1 − w) × modèle_2.
Le poids w est choisi SANS toucher aux cellules de test : on met de côté 20 % des cellules
d'entraînement, on y évalue les deux modèles entraînés sur les 80 % restants avec le protocole
officiel, et on garde le w (de 0 à 1 par pas de 0,05) qui minimise la MAE_macro. Puis on
ré-entraîne les deux modèles sur toutes les cellules d'entraînement.
Deux modèles qui se trompent différemment (ici : une série temporelle et un modèle physique corrigé)
donnent souvent un mélange meilleur que chacun.
"""
import importlib

import numpy as np

from src.data import COL_CELL
from src.evaluate import evaluate_cells
from src.models._commun import monotone, table_prediction

COMPOSANTS = ("arx", "hybride")
POIDS = np.round(np.arange(0, 1.0001, 0.05), 2)


def _mod(nom):
    return importlib.import_module(f"src.models.{nom}")


def fit(train_df):
    m1, m2 = (_mod(n) for n in COMPOSANTS)
    cells = np.array(sorted(train_df[COL_CELL].unique()))
    rng = np.random.default_rng(11)
    val = rng.choice(cells, size=max(2, len(cells) // 5), replace=False)
    sous = train_df[~train_df[COL_CELL].isin(val)]
    _, p1 = evaluate_cells(m1.fit(sous), m1.predict, train_df, val, return_pairs=True)
    _, p2 = evaluate_cells(m2.fit(sous), m2.predict, train_df, val, return_pairs=True)
    y, c = p1["y_true"].to_numpy(), p1["cell_id"].to_numpy()
    scores = {}
    for w in POIDS:
        err = np.abs(w * p1["y_pred"].to_numpy() + (1 - w) * p2["y_pred"].to_numpy() - y)
        scores[w] = float(np.mean([err[c == k].mean() for k in np.unique(c)]))
    w = min(scores, key=scores.get)
    print(f"ensemble : poids {COMPOSANTS[0]} = {w:.2f}, {COMPOSANTS[1]} = {1 - w:.2f}")
    return {"w": float(w), "m1": m1.fit(train_df), "m2": m2.fit(train_df)}


def predict(model, history_df, target_efc):
    m1, m2 = (_mod(n) for n in COMPOSANTS)
    p = (model["w"] * m1.predict(model["m1"], history_df, target_efc)
         + (1 - model["w"]) * m2.predict(model["m2"], history_df, target_efc))
    return monotone(p, table_prediction(history_df, target_efc))
