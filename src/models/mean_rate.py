"""Référence : reproduit officiel/train_mean_rate.py (taux moyen de perte de SoH par EFC).

Prévision : dernier SoH de CU connu, prolongé au taux moyen depuis l'EFC de ce CU.
Avant le premier CU (soh_last_cu manquant), on part de 100 % à EFC = 0.
"""
import numpy as np

from src.data import COL_CELL, COL_EFC, COL_INDEX, COL_TARGET, COL_SOH_LAST_CU, COL_EFC_LAST_CU


def fit(train_df):
    rates = []
    for _, c in train_df.sort_values([COL_CELL, COL_INDEX]).groupby(COL_CELL, sort=False):
        dx = np.diff(c[COL_EFC].to_numpy(float))
        dy = np.diff(c[COL_TARGET].to_numpy(float))
        ok = (dx > 0) & np.isfinite(dx) & np.isfinite(dy)
        if ok.any():
            rates.append(float(np.mean(-dy[ok] / dx[ok])))
    return {"rate": float(np.mean(rates))}   # points de SoH perdus par EFC (positif)


def predict(model, history_df, target_efc):
    last = history_df.iloc[-1]
    soh0, efc0 = last[COL_SOH_LAST_CU], last[COL_EFC_LAST_CU]
    if not (np.isfinite(soh0) and np.isfinite(efc0)):
        soh0, efc0 = 100.0, 0.0
    return soh0 - model["rate"] * (np.asarray(target_efc, dtype=float) - efc0)
