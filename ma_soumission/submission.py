"""Soumission Data Squad — interface officielle (DOCUMENTATION_ETUDIANTS_v2.md).

- load_model() est appelé une fois ; l'objet renvoyé doit accepter copy.deepcopy.
- predict(model, history_df, target_efc) : history_df contient les 27 caractéristiques, triées
  chronologiquement ; la dernière ligne est l'origine ; target_efc = EFC cibles absolus.
  Renvoie un tableau 1D de SoH en % (90 % -> 90.0), une valeur finie par cible.
- Fichier autonome : ne pas importer src/. Charger les poids depuis HERE.

Version actuelle : taux moyen (comme l'exemple officiel mean_rate), en attendant notre meilleur modèle.
Générer weights.json avec : python officiel/train_mean_rate.py (adapter le chemin de sortie).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_model():
    w = HERE / "weights.json"
    rate = json.loads(w.read_text(encoding="utf-8"))["rate_points_per_efc"] if w.exists() else 0.02
    return {"rate": float(rate)}


def predict(model, history_df, target_efc):
    target_efc = np.asarray(target_efc, dtype=float)
    last = history_df.iloc[-1]
    soh0, efc0 = last.get("soh_last_cu"), last.get("EFC_last_cu")
    if soh0 is None or efc0 is None or not (np.isfinite(soh0) and np.isfinite(efc0)):
        soh0, efc0 = 100.0, 0.0           # avant le premier check-up
    pred = soh0 - model["rate"] * (target_efc - efc0)
    return np.nan_to_num(np.clip(pred, 0.0, 110.0), nan=float(soh0))
