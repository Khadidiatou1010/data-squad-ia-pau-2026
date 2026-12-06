"""Système : registre des modèles, règles de décision, journal d'audit, sécurité."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from bms import config as C
from bms import data as D
from bms import models as M
from bms import security as S
from bms import ui

ctx = st.session_state["ctx"]
df, state, settings = ctx["df"], ctx["state"], ctx["settings"]
ui.hero("Modèles, audit & sécurité", "Traçabilité des modèles et des décisions, règles de statut, contrôle d'accès")
ui.demo_banner(ctx)
admin = S.can("admin")

t1, t2, t3, t4 = st.tabs(["🧠 Modèles", "⚖️ Règles de décision", "🧾 Journal d'audit", "🛡️ Sécurité"])

with t1:
    st.markdown("**Modèle figé** : dossier de soumission (`ma_soumission/` : `submission.py`, `features.py`, `model.joblib`), "
                "chargé tel quel, jamais réentraîné. Le `.joblib` est ouvert par un désérialiseur restreint : seules les "
                "classes scikit-learn, numpy, scipy… sont acceptées. **Modèle réentraîné par pli** : `src/models/<nom>.py` "
                "avec `fit`/`predict`. La **version** est l'empreinte SHA-256 des fichiers ; elle est écrite au journal à chaque décision.")
    approved = settings.get("approved_models", {})
    rows = []
    for n_, i in M.all_models().items():
        rows.append({"modèle": n_, "famille": "figé (joblib)" if i["kind"] == "fige" else "réentraîné par pli",
                     "dossier / fichier": i["path"], "version": i["version"],
                     "approuvé": "✅" if approved.get(n_) == i["version"] else ("⚠️ autre version" if n_ in approved else "—"),
                     "incertitude": "predict_interval" if i["interval"] else (
                         "calibration.csv" if i.get("calibration_file") else "bande empirique"),
                     "état": "✅ chargé" if i["module"] else f"⛔ {i['error']}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for n_, i in M.all_models().items():
        if i["kind"] != "fige":
            continue
        with st.expander(f"Détail du modèle figé {n_}"):
            st.markdown("**Fichiers et empreintes SHA-256**")
            st.dataframe(pd.DataFrame([{"fichier": f, "sha256": h} for f, h in i["files"].items()]),
                         hide_index=True, width="stretch")
            if i["classes"]:
                st.markdown("**Classes chargées depuis le .joblib** (toutes dans la liste autorisée) : "
                            + ", ".join(f"`{c}`" for c in i["classes"]))
            for w in i["warnings"]:
                st.warning(f"Avertissement au chargement : {w}")
            if any("version" in w.lower() for w in i["warnings"]):
                st.info("Installez la même version de scikit-learn que celle qui a sauvegardé le modèle (voir requirements.txt).")
            if not i["calibration_file"]:
                st.caption("Pas de calibration.csv : la bande à 90 % est estimée sur des cellules vues à l'entraînement "
                           "(trop étroite). La produire avec scripts/calibration_oof.py.")
            if admin and i["module"] is not None:
                if st.button(f"Approuver la version {i['version']} de {n_}", key=f"approve_{n_}"):
                    new = dict(settings)
                    new["approved_models"] = {**approved, n_: i["version"]}
                    D.save_settings(new)
                    S.audit("approbation_modele", details=f"{n_} version {i['version']}")
                    st.rerun()
    res = M.results_table()
    st.markdown("**Scores de l'équipe** (fichiers `results/*.csv` écrits par `src/evaluate.py`, seule source des chiffres des slides)")
    if res.empty:
        st.caption("Aucun fichier de résultats pour l'instant : ils apparaîtront ici après les runs de cross_validate.")
    else:
        st.dataframe(res.sort_values("MAE_macro"), hide_index=True, width="stretch",
                     column_config={"MAE_macro": st.column_config.NumberColumn(format="%.3f")})
    st.markdown(f"**Erreur par horizon** · {M.label(ctx['model'])}")
    if st.button("Calculer (≈ 40 cellules, quelques secondes à quelques minutes)"):
        cal, src, honest = M.calibration_for(ctx["model"], df)
        cal = cal.assign(horizon=cal["bin"].astype(str)).drop(columns="bin")
        st.dataframe(cal, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["q05", "q95", "mae"] if c in cal})
        (st.caption if honest else st.warning)(f"Source : {src}. q05 / q95 : quantiles des erreurs (vrai − prévu) qui forment "
                                               "la bande à 90 % quand le modèle n'a pas de predict_interval.")

with t2:
    if not admin:
        st.info("Lecture seule : seuls les administrateurs modifient les règles.")
    with st.form("rules"):
        c = st.columns(3)
        new = dict(settings)
        names = list(ctx["models"])
        new["default_model"] = c[0].selectbox("Modèle par défaut", names,
                                              index=names.index(settings["default_model"]) if settings["default_model"] in names else 0)
        new["soh_watch"] = c[0].number_input("SoH de mise en surveillance (%)", 70.0, 100.0, float(settings["soh_watch"]), 0.5)
        new["soh_eol"] = c[0].number_input("SoH de fin de vie (%)", 50.0, 95.0, float(settings["soh_eol"]), 0.5)
        new["rul_watch_efc"] = c[1].number_input("RUL prudente : surveillance sous (EFC)", 0.0, 3000.0, float(settings["rul_watch_efc"]), 10.0)
        new["rul_maint_efc"] = c[1].number_input("RUL prudente : maintenance sous (EFC)", 0.0, 3000.0, float(settings["rul_maint_efc"]), 10.0)
        new["rows_per_landing"] = c[1].number_input("Résumés par atterrissage simulé", 1, 64, int(settings["rows_per_landing"]))
        new["t_max_alert"] = c[2].number_input("Alerte surchauffe : t_max > (°C)", 30.0, 80.0, float(settings["t_max_alert"]))
        new["t_min_charge_alert"] = c[2].number_input("Alerte charge à froid : t_min < (°C)", -20.0, 20.0, float(settings["t_min_charge_alert"]))
        new["session_timeout_min"] = c[2].number_input("Expiration de session (min)", 5, 240, int(settings["session_timeout_min"]))
        if st.form_submit_button("Enregistrer les règles", disabled=not admin, type="primary"):
            changed = {k: (settings[k], new[k]) for k in new if new[k] != settings.get(k)}
            D.save_settings(new)
            S.audit("modification_regles", details=json.dumps(changed, ensure_ascii=False))
            st.success("Règles enregistrées et tracées dans le journal.")
            st.rerun()
    st.markdown(
        f"""**Règles appliquées** (conservatrices : la borne basse de l'intervalle décide)
- {ui.status_text('eol')} : SoH estimé < {settings['soh_eol']:.0f} %
- {ui.status_text('maint')} : RUL prudente ≤ {settings['rul_maint_efc']:.0f} EFC
- {ui.status_text('watch')} : SoH < {settings['soh_watch']:.0f} % ou RUL prudente ≤ {settings['rul_watch_efc']:.0f} EFC
- {ui.status_text('ok')} : sinon · {ui.status_text('nodata')} : aucun check-up de capacité encore disponible

L'outil **aide** la décision ; la remise en service reste signée par une personne habilitée.""")

with t3:
    ok, n, msg = S.verify_audit()
    (st.success if ok else st.error)(f"{'🔗' if ok else '⛓️‍💥'} {msg} ({n} entrées)")
    log = pd.DataFrame(S.read_audit())
    if not log.empty:
        f = st.multiselect("Filtrer par action", sorted(log["action"].unique()))
        view = log[log["action"].isin(f)] if f else log
        st.dataframe(view.iloc[::-1].drop(columns=["prev"], errors="ignore").head(500), hide_index=True,
                     width="stretch", height=380)
        st.download_button("⬇️ Exporter le journal (JSONL)", C.AUDIT_FILE.read_bytes(), "audit_log.jsonl",
                           disabled=not (admin or S.can("ingest")))

with t4:
    mode = "activée (comptes dans .streamlit/secrets.toml)" if S.auth_enabled() else "désactivée : mode démonstration"
    st.markdown(f"""
| Mesure | Mise en œuvre |
|---|---|
| Authentification | {mode} ; mots de passe hachés PBKDF2-HMAC-SHA256 (200 000 itérations), blocage après 5 échecs |
| Contrôle d'accès par rôle | lecteur (consultation) · technicien (import) · ingénieur (import, export) · administrateur (règles, audit) |
| Expiration de session | {settings['session_timeout_min']} min d'inactivité |
| Traçabilité | journal d'audit chaîné SHA-256 : connexion, import, refus, atterrissage, consultation, changement de règle, version du modèle |
| Intégrité des imports | empreinte SHA-256 de chaque fichier, refus des doublons, quarantaine des fichiers non conformes |
| Qualité des données | schéma des 27 colonnes, plages physiques, chronologie, continuité avec le vol précédent |
| Confidentialité | tout reste sous `data/` (ignoré par git) ; aucune connexion sortante ; données synthétiques si le fichier est absent |
| Honnêteté des prévisions | modèles réentraînables : une cellule n'est jamais prédite par un modèle entraîné sur elle (5 plis) ; modèle figé : avertissement « vue à l'entraînement » |\n| Chargement des modèles | désérialiseur restreint pour les .joblib (classes scikit-learn, numpy… uniquement), empreinte SHA-256 de chaque fichier, approbation de version par un administrateur |
""")
    roles = pd.DataFrame([{"rôle": v["label"], "consulter": "✅", "importer": "✅" if v["ingest"] else "—",
                           "administrer": "✅" if v["admin"] else "—"} for v in C.ROLES.values()])
    st.dataframe(roles, hide_index=True, width="content")
    st.markdown("Créer un compte : `python scripts/create_user.py jdupont technicien` puis coller le bloc affiché "
                "dans `.streamlit/secrets.toml`.")
    if admin:
        with st.expander("Maintenance de la démonstration"):
            st.caption("Réinitialise le registre (curseurs tirés au hasard). Le journal d'audit est conservé.")
            seed = st.number_input("Graine", 0, 10_000, 7)
            if st.button("Réinitialiser le registre", type="secondary"):
                new_state = D.init_state(df, seed=int(seed))
                new_state["external"], new_state["group"] = state["external"], {**new_state["group"], **state["group"]}
                D.save_state(new_state)
                S.audit("reinitialisation_registre", details=f"graine={seed}")
                st.rerun()
