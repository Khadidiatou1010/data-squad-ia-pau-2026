"""Chargement des données et découpage par cellule.

ATTENTION : les noms de colonnes ci-dessous sont des hypothèses.
Les corriger d'après DOCUMENTATION_ETUDIANTS.md dès réception des données.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# --- Noms de colonnes (À VÉRIFIER) -------------------------------------------
COL_CELL = "cell_id"          # identifiant de cellule
COL_CORPUS = "corpus"         # corpus d'essais (1, 2, 3)
COL_EFC = "efc"               # cycles complets équivalents cumulés
COL_AGE = "age_days"          # âge en jours (vieillissement calendaire)
COL_TARGET = "soh"            # SoH de référence interpolé (cible, en %)
COL_SOH_LAST_CU = "soh_last_cu"
COL_EFC_LAST_CU = "efc_last_cu"
# ------------------------------------------------------------------------------


def load_train(path: Path | str | None = None) -> pd.DataFrame:
    """Charge train.parquet, trié par cellule puis par EFC."""
    path = Path(path) if path else DATA_DIR / "train.parquet"
    df = pd.read_parquet(path)
    return df.sort_values([COL_CELL, COL_EFC]).reset_index(drop=True)


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables dérivées sans information future (calculées ligne à ligne)."""
    out = df.copy()
    out["efc_since_cu"] = out[COL_EFC] - out[COL_EFC_LAST_CU]
    out["sqrt_age"] = np.sqrt(out[COL_AGE].clip(lower=0))
    return out


def cell_folds(df: pd.DataFrame, n_splits: int = 5):
    """Génère (train_cells, test_cells) : découpage par cellule, jamais par ligne."""
    cells = df[COL_CELL].unique()
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(cells, groups=cells):
        yield cells[tr], cells[te]


def subsample_cells(cells, fraction: float, seed: int = 0):
    """Sous-échantillon de cellules d'entraînement (courbes d'apprentissage)."""
    rng = np.random.default_rng(seed)
    k = max(1, int(round(fraction * len(cells))))
    return rng.choice(cells, size=k, replace=False)
