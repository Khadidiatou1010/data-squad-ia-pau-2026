"""Interface de soumission (format annoncé par Daher).

Vérifier la signature exacte dans DOCUMENTATION_ETUDIANTS.md et dans
data/submissions/mean_rate/ avant la première soumission.
Ce fichier doit être autonome : ne pas importer src/ (copier le code utile ici).
"""
from pathlib import Path
import pickle

import numpy as np

HERE = Path(__file__).resolve().parent


def load_model():
    """Charge le modèle entraîné (weights.pkl facultatif)."""
    w = HERE / "weights.pkl"
    if w.exists():
        with open(w, "rb") as f:
            return pickle.load(f)
    return {"rate": -0.02}  # valeur de secours, à remplacer


def predict(model, history_df, target_efc):
    """Renvoie un SoH en % pour chaque EFC demandé."""
    last = history_df.iloc[-1]
    soh0 = last["soh_last_cu"]      # À VÉRIFIER : nom de colonne
    efc0 = last["efc_last_cu"]      # À VÉRIFIER : nom de colonne
    target_efc = np.asarray(target_efc, dtype=float)
    return soh0 + model["rate"] * (target_efc - efc0)
