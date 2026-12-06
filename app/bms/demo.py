"""Préparation automatique de la démonstration (calculée sur les données présentes, sans les afficher).

- Cellule de démonstration : une cellule « sous surveillance » (sinon « maintenance », sinon « apte »)
  dont le diagnostic désigne une cause nette (score d'exposition le plus élevé du parc).
- Batterie de démonstration BAT-DEMO : 8 cellules du même corpus, dont celle-ci, choisies pour couvrir
  l'éventail des SoH (la plus faible fixe la batterie).
"""
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import diagnostics as G

DEMO_BATTERY = "BAT-DEMO"
DEMO_SIZE = 8


def pick_demo_cell(df: pd.DataFrame, state: dict, fleet: pd.DataFrame, max_candidates: int = 40) -> tuple[str, str]:
    """(cell_id, raison) ; ne regarde que les cellules du jeu de référence."""
    key = f"{df['cell_id'].nunique()}-{len(df)}"
    ref = G.fleet_reference(df, key)
    train = fleet[fleet["cell"].isin(state["cursor"].keys())]
    for status in ("watch", "maint", "ok", "eol"):
        cand = train[train["status"] == status].head(max_candidates)
        if cand.empty:
            continue
        best, best_score, best_cause = None, -1.0, ""
        for cid in cand["cell"]:
            sc = G.scores(G.indicators(D.history(df, state, cid)), ref)
            k = max(sc, key=sc.get)
            if sc[k] > best_score:
                best, best_score, best_cause = cid, sc[k], G.CAUSES[k]
        return best, f"{C.STATUS[status]['label'].lower()}, cause la plus nette : {best_cause} ({best_score:.0f}/100)"
    cid = train["cell"].iloc[0]
    return cid, "première cellule du parc"


def build_demo_battery(df: pd.DataFrame, state: dict, fleet: pd.DataFrame, demo_cell: str) -> list[str]:
    """Affecte BAT-DEMO à 8 cellules du corpus de la cellule de démo (éventail de SoH). Renvoie les cellules."""
    for c, g in list(state["group"].items()):
        if g == DEMO_BATTERY:
            state["group"][c] = ""
    corpus = fleet.loc[fleet["cell"] == demo_cell, "Corpus"].iloc[0]
    pool = fleet[(fleet["Corpus"] == corpus) & (fleet["cell"] != demo_cell)
                 & fleet["cell"].isin(state["cursor"].keys())].sort_values("SoH estimé (%)")
    n = min(DEMO_SIZE - 1, len(pool))
    idx = np.unique(np.linspace(0, len(pool) - 1, n).round().astype(int)) if n else []
    members = [demo_cell] + pool["cell"].iloc[list(idx)].tolist()
    for c in members:
        state["group"][c] = DEMO_BATTERY
    return members
