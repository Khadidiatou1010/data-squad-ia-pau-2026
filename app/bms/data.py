"""Données du parc de cellules et registre du BMS.

- Les historiques viennent de data/train.parquet (via src.data.load_train, contrat d'équipe).
  Sans ce fichier, l'interface bascule sur des données synthétiques (bandeau visible).
- L'unité suivie est la CELLULE (une batterie est un assemblage de cellules ; la plus faible limite la
  batterie). Le « registre » simule l'exploitation : pour chaque cellule du train, seule une partie de
  sa vie est « déjà connue » (curseur). Chaque retour de vol ajoute les résumés suivants ; la suite de
  la série reste cachée et sert de vérité terrain.
- Les cellules importées par fichier (hors train) sont stockées dans data/bms_registry/external/.
Tout reste sous data/ : jamais versionné, jamais envoyé ailleurs.
"""
import json
import os
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from . import config as C
from .demo_data import FEATURES, make_demo_train

META = ["cell_id", "domain_id", "point_index"]
TARGET = "soh_pct"


# ----------------------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner="Chargement des historiques des cellules…")
def load_fleet_data(mtime: float | None = None) -> tuple[pd.DataFrame, bool]:
    """Renvoie (df trié par cellule puis point_index, est_synthétique)."""
    if C.TRAIN_PATH.exists():
        try:
            from src.data import load_train            # contrat de l'équipe (fiche A)
            df = load_train(C.TRAIN_PATH)
        except Exception:                               # repli si src/ change de signature
            df = pd.read_parquet(C.TRAIN_PATH).sort_values(["cell_id", "point_index"])
        demo = False
    else:
        df = make_demo_train()
        demo = True
    df = df.reset_index(drop=True)
    doms = sorted(df["domain_id"].unique())
    df["corpus"] = df["domain_id"].map({d: f"Corpus {chr(65 + k)}" for k, d in enumerate(doms)})
    return df, demo


def fleet() -> tuple[pd.DataFrame, bool]:
    mtime = C.TRAIN_PATH.stat().st_mtime if C.TRAIN_PATH.exists() else None
    return load_fleet_data(mtime)


@st.cache_data
def cell_slices(_df: pd.DataFrame, key: int) -> dict:
    """cell_id -> tableau d'indices de lignes (df déjà trié)."""
    return {c: idx for c, idx in _df.groupby("cell_id", sort=False).indices.items()}


def cell_frame(df: pd.DataFrame, cell_id: str) -> pd.DataFrame:
    idx = cell_slices(df, len(df))[cell_id]
    return df.iloc[idx]


def cell_label(cell_id: str) -> str:
    return "CEL-" + cell_id.replace("cell_", "")[:6].upper() if cell_id.startswith("cell_") else cell_id


# ----------------------------------------------------------------------------------
# Registre (état du BMS), persistant dans data/bms_registry/
# ----------------------------------------------------------------------------------
def _atomic_write(path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def init_state(df: pd.DataFrame, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    cursor, group = {}, {}
    cells = sorted(df["cell_id"].unique())
    sizes = df.groupby("cell_id").size()
    for k, c in enumerate(cells):
        n = int(sizes[c])
        cursor[c] = int(np.clip(round(rng.uniform(0.3, 0.8) * n), min(9, n), n))
        group[c] = ""                                 # cellule de banc d'essai : pas de batterie d'appartenance
    return {"version": 1, "created": now_iso(), "seed": seed, "cursor": cursor,
            "group": group, "external": {}, "data_signature": signature(df)}


def signature(df: pd.DataFrame) -> str:
    return f"{df['cell_id'].nunique()}-{len(df)}"


def load_state(df: pd.DataFrame) -> dict:
    if C.STATE_FILE.exists():
        try:
            state = json.loads(C.STATE_FILE.read_text(encoding="utf-8"))
            if state.get("data_signature") == signature(df) and "group" in state:
                return state
        except Exception:
            pass
    state = init_state(df)
    save_state(state)
    return state


def save_state(state: dict):
    state["revision"] = int(state.get("revision", 0)) + 1
    _atomic_write(C.STATE_FILE, json.dumps(state, ensure_ascii=False, indent=1))


def load_settings() -> dict:
    s = dict(C.DEFAULT_SETTINGS)
    if C.SETTINGS_FILE.exists():
        try:
            s.update(json.loads(C.SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    return s


def save_settings(s: dict):
    _atomic_write(C.SETTINGS_FILE, json.dumps(s, ensure_ascii=False, indent=1))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------------
# Accès aux historiques
# ----------------------------------------------------------------------------------
def cell_ids(state: dict) -> list[str]:
    return list(state["cursor"].keys()) + list(state["external"].keys())


def is_external(state: dict, cid: str) -> bool:
    return cid in state["external"]


def history(df: pd.DataFrame, state: dict, cid: str, n_rows: int | None = None) -> pd.DataFrame:
    """Lignes déjà connues du BMS pour une cellule (ordre chronologique)."""
    if is_external(state, cid):
        h = pd.read_parquet(C.EXTERNAL_DIR / f"{cid}.parquet")
    else:
        full = cell_frame(df, cid)
        h = full.iloc[: state["cursor"][cid] if n_rows is None else n_rows]
    return h.reset_index(drop=True)


def full_series(df: pd.DataFrame, state: dict, cid: str) -> pd.DataFrame:
    """Série complète (vérité terrain incluse) ; pour une cellule importée = son historique."""
    if is_external(state, cid):
        return history(df, state, cid)
    return cell_frame(df, cid).reset_index(drop=True)


def advance(state: dict, df: pd.DataFrame, cid: str, k: int) -> int:
    """Simule un atterrissage : k résumés de plus deviennent connus. Renvoie le nb ajouté."""
    if is_external(state, cid):
        return 0
    n = len(cell_frame(df, cid))
    old = state["cursor"][cid]
    state["cursor"][cid] = int(min(n, old + k))
    return state["cursor"][cid] - old


def append_external(state: dict, cid: str, rows: pd.DataFrame, group: str = ""):
    C.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    path = C.EXTERNAL_DIR / f"{cid}.parquet"
    rows = rows[FEATURES].copy()
    if path.exists():
        rows = pd.concat([pd.read_parquet(path), rows], ignore_index=True)
    rows.to_parquet(path, index=False)
    state["external"].setdefault(cid, {"created": now_iso()})
    state["group"].setdefault(cid, group or "")


def cu_points(h: pd.DataFrame) -> pd.DataFrame:
    """Check-ups réellement mesurés dans un historique (EFC, SoH)."""
    cu = h.dropna(subset=["EFC_last_cu", "soh_last_cu"]).drop_duplicates("EFC_last_cu")
    return cu[["EFC_last_cu", "soh_last_cu"]].rename(columns={"EFC_last_cu": "EFC", "soh_last_cu": "SoH"})


def efc_per_day(h: pd.DataFrame, last: int = 60) -> float:
    t = h.tail(last)
    da = float(t["age_days"].iloc[-1] - t["age_days"].iloc[0]) if len(t) > 1 else 0.0
    de = float(t["EFC"].iloc[-1] - t["EFC"].iloc[0]) if len(t) > 1 else 0.0
    return de / da if da > 0 else np.nan
