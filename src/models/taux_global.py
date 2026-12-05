"""Référence robuste : une seule pente pour toutes les cellules.

Comme mean_rate, on prolonge le dernier SoH mesuré en ligne droite :
    SoH(EFC) = SoH_dernier_CU − r × (EFC − EFC_dernier_CU)
mais r est la MÉDIANE des pentes des cellules, chacune calculée par moindres carrés sur ses check-ups.
mean_rate fait la moyenne des rapports ΔSoH/ΔEFC ligne à ligne : quand ΔEFC est minuscule (repos,
lignes très rapprochées), le rapport explose et tire la pente vers le haut. D'où sa MAE anormale.
"""
import numpy as np

from src.models._commun import monotone, pente_population, table_prediction


def fit(train_df):
    return {"r": pente_population(train_df)}


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(P["soh0"] - model["r"] * P["h_cu"].clip(lower=0), P)
