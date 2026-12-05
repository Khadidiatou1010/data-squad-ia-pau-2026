"""Hybride physique + machine learning (« physics-informed ML » par correction de résidus).

1. Le modèle physique semi_empirique donne une trajectoire plausible (loi de puissance en EFC,
   vitesse dépendant de la température, du SoC, du courant).
2. Un gradient boosting apprend ce que la physique rate : le RÉSIDU (vrai SoH − prévision physique),
   à partir des mêmes variables d'état et d'horizon, plus la prévision physique elle-même.
3. Prévision = physique + correction, puis contrainte : la courbe ne remonte jamais.
Intérêt : loin dans le futur ou sur un corpus peu représenté, la correction apprise reste petite et
la physique garde la trajectoire raisonnable ; là où il y a des données, le ML affine.
"""
from src.models import semi_empirique
from src.models._commun import monotone, paires, table_prediction
from src.models._gbm import appliquer, entrainer


def fit(train_df, P=None):
    P = paires(train_df) if P is None else P.copy()
    phys = semi_empirique.fit(train_df, P)
    base = semi_empirique.prevoir(phys, P)
    P["base"] = base - P["soh0"]
    booster = entrainer(P, P["y"] - base, monotone_horizon=False)
    return {"phys": phys, "gbm": booster}


def prevoir(model, P):
    P = P.copy()
    base = semi_empirique.prevoir(model["phys"], P)
    P["base"] = base - P["soh0"]
    return base + appliquer(model["gbm"], P)


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(prevoir(model, P), P)
