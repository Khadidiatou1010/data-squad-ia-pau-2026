"""Pente propre à la cellule, « rétrécie » vers la pente de la population (Bayes empirique).

Chaque cellule a sa propre vitesse de dégradation r_cellule, estimée sur ses derniers check-ups.
Avec peu de recul, cette estimation est bruitée : on la mélange avec la pente de la population r_pop.
    r = w × r_cellule + (1 − w) × r_pop,    w = recul / (recul + κ)
où recul = écart d'EFC couvert par les check-ups connus. Peu de recul → w proche de 0 (on fait
confiance à la population) ; beaucoup de recul → w proche de 1 (on fait confiance à la cellule).
C'est l'estimateur de James-Stein / crédibilité de Bühlmann des actuaires.
κ et le nombre de check-ups utilisés (3, 5 ou tous) sont choisis en minimisant la MAE_macro sur des
paires (origine, cible) rejouées sur les cellules d'entraînement.
"""
import numpy as np

from src.models._commun import mae_macro, monotone, paires, pente_population, table_prediction

KAPPAS = [10, 25, 50, 100, 200, 400, 800, 1600]
FENETRES = {"pente_3": 3, "pente_5": 5, "pente_tout": None}


def pente_shrink(P, r_pop, kappa, col):
    r_cell = P[col].to_numpy(float).clip(min=0)
    recul = P["span_cu"].to_numpy(float)
    w = np.where(np.isfinite(r_cell), recul / (recul + kappa), 0.0)
    return w * np.nan_to_num(r_cell) + (1 - w) * r_pop


def prevoir(P, params):
    r = pente_shrink(P, params["r_pop"], params["kappa"], params["col"])
    return P["soh0"].to_numpy(float) - r * P["h_cu"].to_numpy(float).clip(min=0)


def fit(train_df, P=None):
    P = paires(train_df) if P is None else P
    r_pop = pente_population(train_df)
    best = None
    for col in FENETRES:
        for k in KAPPAS:
            params = {"r_pop": r_pop, "kappa": k, "col": col}
            m = mae_macro(P, prevoir(P, params))
            if best is None or m < best[0]:
                best = (m, params)
    return best[1]


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(prevoir(P, model), P)
