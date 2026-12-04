"""Référence : SoH au dernier check-up, puis pente moyenne apprise sur l'entraînement.

Version maison pour tester src/evaluate.py ; comparer avec l'exemple officiel
data/submissions/mean_rate/.
"""
import numpy as np

from src.data import COL_CELL, COL_EFC, COL_TARGET, COL_SOH_LAST_CU, COL_EFC_LAST_CU


def fit(train_df):
    rates = []
    for _, c in train_df.groupby(COL_CELL):
        if len(c) > 1:
            slope = np.polyfit(c[COL_EFC], c[COL_TARGET], 1)[0]
            rates.append(slope)
    return {"rate": float(np.median(rates))}   # % de SoH par EFC (négatif)


def predict(model, history_df, target_efc):
    last = history_df.iloc[-1]
    soh0, efc0 = last[COL_SOH_LAST_CU], last[COL_EFC_LAST_CU]
    return soh0 + model["rate"] * (np.asarray(target_efc) - efc0)
