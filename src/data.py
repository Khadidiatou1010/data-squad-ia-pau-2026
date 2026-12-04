"""Chargement des données et découpage par cellule.

Noms de colonnes conformes à officiel/schema.json et DOCUMENTATION_ETUDIANTS_v2.md.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SCHEMA = json.loads((ROOT / "officiel" / "schema.json").read_text(encoding="utf-8-sig"))

# --- Colonnes officielles -----------------------------------------------------
COL_CELL = "cell_id"            # métadonnée (absente à l'inférence)
COL_DOMAIN = "domain_id"        # corpus d'origine (absent à l'inférence)
COL_INDEX = "point_index"       # ordre chronologique (absent à l'inférence)
COL_TARGET = "soh_pct"          # cible PCHIP, en % (absente à l'inférence)
COL_EFC = "EFC"
COL_AGE = "age_days"
COL_HAS_CU = "has_cu"
COL_SOH_LAST_CU = "soh_last_cu"  # NaN avant le premier check-up
COL_EFC_LAST_CU = "EFC_last_cu"  # NaN avant le premier check-up
FEATURES = SCHEMA["features"]    # les 27 colonnes reçues par predict()
PRIVATE = [COL_CELL, COL_DOMAIN, COL_INDEX, COL_TARGET]
# ------------------------------------------------------------------------------


def load_train(path: Path | str | None = None) -> pd.DataFrame:
    """Charge train.parquet, trié par cellule puis par point_index (ordre officiel)."""
    path = Path(path) if path else DATA_DIR / "train.parquet"
    df = pd.read_parquet(path)
    return df.sort_values([COL_CELL, COL_INDEX]).reset_index(drop=True)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Résumé par cellule : corpus, nombre de lignes, EFC max, SoH min, nombre de CU."""
    g = df.groupby(COL_CELL)
    return pd.DataFrame({
        "domain_id": g[COL_DOMAIN].first(),
        "n_lignes": g.size(),
        "efc_max": g[COL_EFC].max(),
        "age_max_jours": g[COL_AGE].max(),
        "soh_min": g[COL_TARGET].min(),
        "n_cu": g[COL_EFC_LAST_CU].nunique(),
        "t_moy": g["t_mean"].mean(),
        "soc_moy": g["soc_mean"].mean(),
    })


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables dérivées causales (n'utilisent que le passé de la ligne)."""
    out = df.copy()
    out["efc_since_cu"] = out[COL_EFC] - out[COL_EFC_LAST_CU]
    out["sqrt_age"] = np.sqrt(out[COL_AGE].clip(lower=0))
    return out


def cell_folds(df: pd.DataFrame, n_splits: int = 5):
    """(train_cells, test_cells) : découpage par cellule entière, jamais par ligne."""
    cells = df[COL_CELL].unique()
    for tr, te in GroupKFold(n_splits=n_splits).split(cells, groups=cells):
        yield cells[tr], cells[te]


def domain_folds(df: pd.DataFrame):
    """Leave-one-domain-out : simule un transfert vers un corpus inédit (axe 3)."""
    for d in sorted(df[COL_DOMAIN].unique()):
        yield (df.loc[df[COL_DOMAIN] != d, COL_CELL].unique(),
               df.loc[df[COL_DOMAIN] == d, COL_CELL].unique())


def subsample_cells(cells, fraction: float, seed: int = 0):
    """Sous-échantillon de cellules d'entraînement (courbes d'apprentissage)."""
    rng = np.random.default_rng(seed)
    k = max(1, int(round(fraction * len(cells))))
    return rng.choice(cells, size=k, replace=False)


def export_validation_set(df: pd.DataFrame, test_cells, out_dir: Path | str):
    """Écrit test.parquet + schema.json pour lancer les scripts officiels en local.

    Exemple :
        python officiel/evaluate_submissions.py --data-dir data/val --submissions soumissions_a_tester
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df[df[COL_CELL].isin(test_cells)].to_parquet(out / "test.parquet", index=False)
    (out / "schema.json").write_text(json.dumps(SCHEMA, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
