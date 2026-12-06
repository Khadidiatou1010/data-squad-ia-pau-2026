"""BMS Cellules — suivi de l'état de santé des cellules de batterie (Data Squad, défi Daher, axe 5).

Lancer depuis la racine du dépôt :   streamlit run app/app.py
Données : data/train.parquet (jamais versionné). Sans ce fichier : données synthétiques.
Modèles : le modèle final figé de l'équipe (ma_soumission/ : submission.py + model.joblib, jamais
réentraîné) et tout fichier src/models/<nom>.py qui expose fit/predict (réentraîné par pli, ex. mean_rate).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="BMS Cellules · Data Squad × Daher", page_icon="🔋", layout="wide",
                   initial_sidebar_state="expanded")

from bms import config as C  # noqa: E402
from bms import models as M  # noqa: E402
from bms import security as S  # noqa: E402
from bms import ui  # noqa: E402

ui.setup_page()
ctx = ui.context()
user = S.require_login(ctx["settings"])

pages = {
    "Exploitation": [
        st.Page("views/flotte.py", title="Parc de cellules", icon="🛩️", default=True),
        st.Page("views/saisie.py", title="Retour de vol : import", icon="🛬"),
        st.Page("views/prevision.py", title="Fiche cellule & prévision", icon="📈"),
    ],
    "Analyse": [
        st.Page("views/diagnostic.py", title="Diagnostic de dégradation", icon="🔬"),
        st.Page("views/climat.py", title="Impact climatique", icon="🌍"),
    ],
    "Système": [
        st.Page("views/admin.py", title="Modèles, audit & sécurité", icon="🛡️"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### 🔋 BMS Cellules")
    st.caption("Data Squad · Data Challenge IA Pau 2026 · défi Daher")
    if ctx["models"]:
        names = list(ctx["models"])
        st.session_state["model"] = st.selectbox(
            "Modèle de prévision", names, index=names.index(ctx["model"]), format_func=M.label,
            help="Modèle figé : le modèle final de l'équipe (ma_soumission/), chargé tel quel. "
                 "Réentraîné par pli : modèle de src/models/ réentraîné sans la cellule affichée.")
        ctx["model"] = st.session_state["model"]
        info = ctx["models"][ctx["model"]]
        approved = ctx["settings"].get("approved_models", {}).get(ctx["model"]) == info["version"]
        if info["kind"] == "fige":
            st.caption(("✅ version approuvée" if approved else "⚠️ version non approuvée")
                       + ("" if st.session_state.get("presentation") else f" · empreinte {info['version']}"))
    else:
        st.error("Aucun modèle valide dans src/models/.")
    st.divider()
    if user.get("demo"):
        roles = list(C.ROLES)
        st.session_state["demo_role"] = st.selectbox(
            "Rôle (mode démo)", roles, index=roles.index(user["role"]), format_func=lambda r: C.ROLES[r]["label"],
            help="Sans .streamlit/secrets.toml, l'authentification est désactivée : choisissez un rôle pour la démo.")
        user["role"] = st.session_state["demo_role"]
        st.caption("🔓 Authentification désactivée (démo). Voir app/README_interface.md.")
    else:
        st.markdown(f"**{user['name']}** · {C.ROLES[user['role']]['label']}")
        if st.button("Se déconnecter", width="stretch"):
            S.logout()
            st.rerun()
    st.divider()
    st.toggle("🎤 Mode présentation", key="presentation",
              help="Polices plus grandes et détails techniques masqués, pour l'oral.")
    if st.button("🎬 Préparer la démo", width="stretch", disabled=not S.can("ingest"),
                 help="Choisit une cellule de démonstration et compose la batterie BAT-DEMO (8 cellules du même corpus)."):
        from bms import data as D
        from bms import demo as DM
        fleet_tab = ui.fleet_status(ctx)
        cell, why = DM.pick_demo_cell(ctx["df"], ctx["state"], fleet_tab)
        members = DM.build_demo_battery(ctx["df"], ctx["state"], fleet_tab, cell)
        D.save_state(ctx["state"])
        st.session_state["cell"] = cell
        S.audit("preparation_demo", cell=cell, details=f"{why} ; {DM.DEMO_BATTERY} = {len(members)} cellules")
        st.toast(f"Cellule de démo : {D.cell_label(cell)} ({why}) · batterie {DM.DEMO_BATTERY} prête", icon="🎬")
    st.caption("🔒 Données locales uniquement · aucune connexion sortante")

if st.session_state.get("presentation"):
    st.markdown(ui.PRESENTATION_CSS, unsafe_allow_html=True)
st.session_state["ctx"] = ctx
nav.run()
