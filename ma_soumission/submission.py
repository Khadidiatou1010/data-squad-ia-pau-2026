"""Soumission Data Squad — forêt V4 (hybride physique + ML), interface officielle.

V4 = forêt aléatoire qui prédit la BAISSE de SoH depuis le dernier check-up, avec :
  - les variables de la forêt soumise samedi (C),
  - les 16 variables physiques de B (physics_features.py),
  - la prévision du modèle M3 de B (filtre de Kalman, model_kalman_lograte.py) comme variable.
Validation par cellule (5 groupes) : MAE_macro 3,01 contre 3,27 pour la forêt de samedi.

load_model() : charge model.joblib (forêt + paramètres de M3), entraîné sur les 131 cellules par
entrainer.py. predict() : une ligne de variables par EFC cible, puis SoH = dernier SoH mesuré +
baisse prévue (≤ 0), non croissant avec l'horizon. Fichier autonome : n'importe pas src/.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import foret_v4 as ft                     # noqa: E402
import model_kalman_lograte as m3         # noqa: E402


def load_model():
    return joblib.load(HERE / "model.joblib")


def predict(model, history_df, target_efc):
    h = history_df.reset_index(drop=True)
    cibles = np.asarray(target_efc, dtype=float)
    a = h[ft.COLS].to_numpy(dtype=float)
    arr = ft.extract_cell_arrays(h)
    bloc, soh_cu = ft.lignes_origine(a, arr, len(h) - 1, cibles, model["prior"])
    X = pd.DataFrame(bloc, columns=ft.NOMS_TOUS)
    try:
        pred_m3, _, _ = m3.predict_from_arrays(model["m3"], arr, len(h), cibles)
        X[ft.NOM_M3] = np.nan_to_num(np.asarray(pred_m3, float) - soh_cu, nan=0.0)
    except Exception:                      # sécurité : si M3 échoue, la forêt prédit quand même
        X[ft.NOM_M3] = np.nan
    pred = soh_cu + np.minimum(model["foret"].predict(X[model["colonnes"]].to_numpy(dtype=float)), 0.0)
    ordre = np.argsort(cibles, kind="stable")
    pred[ordre] = np.minimum.accumulate(pred[ordre])
    return np.clip(np.nan_to_num(pred, nan=soh_cu), 0.0, 110.0)
