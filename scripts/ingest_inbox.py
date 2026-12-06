"""Traitement automatique de la boîte de dépôt du BMS (à planifier : cron, Planificateur de tâches).

Usage (depuis la racine du dépôt) : python scripts/ingest_inbox.py
Fichiers attendus : data/bms_registry/inbox/<BATTERIE>__<nom>.csv|parquet
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from bms import data as D  # noqa: E402
from bms import ingest as I  # noqa: E402
from bms import security as S  # noqa: E402
import streamlit as st  # noqa: E402

st.session_state["user"] = {"login": "tache_planifiee", "role": "technicien", "name": "Tâche planifiée"}
df, _ = D.load_fleet_data(None)
state = D.load_state(df)
out = I.process_inbox(state, D.load_settings())
for r in out:
    print(f"{'OK ' if r['accepté'] else 'KO '} {r['fichier']:40s} {r['batterie']:16s} {r['message']}")
print(f"{len(out)} fichier(s) traité(s). Journal intègre : {S.verify_audit()[0]}")
