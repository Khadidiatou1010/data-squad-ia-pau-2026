"""Gradient boosting (LightGBM) sur la PERTE de SoH à venir, guidé par la pente rétrécie.

On prédit ΔSoH = SoH_cible − SoH_dernier_CU (et non le SoH lui-même) à partir de l'état de la
cellule à l'origine (dernier SoH mesuré, pentes récentes, nombre de CU, conditions d'usage récentes
et moyennes, heures de stress par EFC) et des horizons (EFC depuis le dernier CU, depuis l'origine).
La prévision de pente_retrecie est donnée comme variable « base » : les arbres corrigent un bon point
de départ au lieu de tout réapprendre.
Côté « physics-informed » : perte L1 (= la métrique), contrainte de monotonie (plus l'horizon est
long, plus la perte est grande) et prévision finale qui ne remonte jamais.
"""
from src.models import pente_retrecie
from src.models._commun import monotone, paires, table_prediction
from src.models._gbm import appliquer, entrainer


def fit(train_df, P=None):
    P = paires(train_df) if P is None else P.copy()
    base_params = pente_retrecie.fit(train_df, P)
    P["base"] = pente_retrecie.prevoir(P, base_params) - P["soh0"]
    booster = entrainer(P, P["y"] - P["soh0"], monotone_horizon=True)
    return {"base": base_params, "gbm": booster}


def prevoir(model, P):
    P = P.copy()
    P["base"] = pente_retrecie.prevoir(P, model["base"]) - P["soh0"]
    return P["soh0"].to_numpy(float) + appliquer(model["gbm"], P)


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(prevoir(model, P), P)
