"""Brique commune à foret_aleatoire et extra_trees (le « _ » : ce n'est pas un modèle à lui seul).

Comme gbm_delta, on prédit la BAISSE de SoH à venir, ΔSoH = SoH_cible − SoH_dernier_CU, puis
SoH prévu = SoH_dernier_CU + ΔSoH. Avantage : le modèle n'a pas à réapprendre le niveau de la
cellule (déjà donné par le dernier check-up), seulement ce qu'elle va encore perdre.
Variables : les mêmes que gbm_delta (état à l'origine, pentes, conditions d'usage, âge, horizons)
et la prévision de pente_retrecie comme point de départ (« base »).
"""
import numpy as np

from src.models import pente_retrecie
from src.models._commun import monotone, paires, table_prediction
from src.models._gbm import VARIABLES

PARAMS = dict(n_estimators=300, min_samples_leaf=30, max_features=0.5, random_state=0)


def _matrice(P):
    X = P[VARIABLES].to_numpy(float)
    return X


def fit_foret(classe, train_df, P=None, **params):
    P = paires(train_df) if P is None else P.copy()
    base_params = pente_retrecie.fit(train_df, P)
    P["base"] = pente_retrecie.prevoir(P, base_params) - P["soh0"]
    X = _matrice(P)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)            # les forêts de scikit-learn veulent zéro NaN
    poids = 1.0 / P.groupby("cell_id")["cell_id"].transform("size").to_numpy(float)   # comme la MAE_macro
    foret = classe(n_jobs=-1, **{**PARAMS, **params})
    foret.fit(X, (P["y"] - P["soh0"]).to_numpy(float), sample_weight=poids)
    foret.n_jobs = 1          # en prédiction : une origine à la fois, le parallélisme coûterait plus cher
    return {"base": base_params, "foret": foret, "med": med}


def predict_foret(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    P["base"] = pente_retrecie.prevoir(P, model["base"]) - P["soh0"]
    X = _matrice(P)
    X = np.where(np.isfinite(X), X, model["med"])
    delta = np.minimum(model["foret"].predict(X), 0.0)           # une batterie ne rajeunit pas
    return monotone(P["soh0"].to_numpy(float) + delta, P)
