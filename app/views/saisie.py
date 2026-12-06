"""Retour de vol : intégration des nouvelles mesures des cellules, contrôle qualité, mise à jour du statut."""
import numpy as np
import pandas as pd
import streamlit as st

from bms import config as C
from bms import data as D
from bms import ingest as I
from bms import models as M
from bms import security as S
from bms import ui
from bms import validation as V
from bms.data import FEATURES

ctx = st.session_state["ctx"]
df, state, settings = ctx["df"], ctx["state"], ctx["settings"]
ui.hero("Retour de vol : intégration des données des cellules",
        "À l'atterrissage, les résumés du BMS embarqué sont contrôlés, enregistrés et la prévision est mise à jour")
ui.demo_banner(ctx)
if not S.can("ingest"):
    st.warning("Votre rôle (lecteur) permet de consulter mais pas d'importer des données.")

LEVEL_ICON = {"erreur": "⛔", "avertissement": "⚠️", "alerte": "🚨", "ok": "✅"}


def show_report(report: pd.DataFrame):
    r = report.copy()
    r.insert(0, "", r["niveau"].map(LEVEL_ICON))
    st.dataframe(r, hide_index=True, width="stretch")


def summary(cid, n_rows=None):
    h = D.history(df, state, cid, n_rows)
    fc = M.forecast(ctx["model"], df, state, cid, len(h) - 1, h, settings)
    return fc, M.status(fc, settings)


t1, t2, t3, t4 = st.tabs(["🛬 Atterrissage (démonstration)", "📤 Importer un fichier", "📥 Boîte de dépôt automatique",
                          "📄 Gabarit d'import"])

def land_one(cid: str, k: int) -> dict:
    """Intègre les k résumés suivants d'une cellule ; renvoie avant/après et le rapport de contrôle."""
    before, s_before = summary(cid)
    cur = state["cursor"][cid]
    new = D.cell_frame(df, cid).iloc[cur: cur + k][FEATURES]          # ce que le BMS embarqué transmet
    report, clean = V.validate(new, D.history(df, state, cid), settings)
    if clean is None or len(new) == 0:
        S.audit("atterrissage_refuse", cell=cid, details="contrôle qualité en échec" if clean is None else "plus de données")
        return {"cid": cid, "report": report, "before": before, "after": None, "s_before": s_before, "s_after": None}
    D.advance(state, df, cid, k)
    after, s_after = summary(cid)
    alerts = report.loc[report["niveau"] == "alerte", "contrôle"].tolist()
    S.audit("atterrissage", cell=cid,
            details=f"{len(clean)} résumés ; SoH {before['soh_now']:.2f}→{after['soh_now']:.2f} ; statut {s_before}→{s_after}"
            + (f" ; alertes : {', '.join(alerts)}" if alerts else ""))
    return {"cid": cid, "report": report, "before": before, "after": after, "s_before": s_before, "s_after": s_after}


with t1:
    st.markdown("Chaque cellule du jeu de référence n'est connue que jusqu'à son **curseur** ; un retour de vol "
                "intègre les résumés suivants de sa série réelle, exactement comme le ferait la collecte au sol.")
    cells = list(state["cursor"])
    corpus = df.groupby("cell_id")["corpus"].first().to_dict()
    groups = sorted({g for c_, g in state["group"].items() if g and c_ in state["cursor"]})
    unit = st.radio("Retour de vol pour", ["une cellule", "une batterie (toutes ses cellules)"], horizontal=True,
                    index=0, key="land_unit")
    k = st.slider("Résumés reçus pendant ce vol (≈ EFC)", 1, 64, int(settings["rows_per_landing"]))
    if unit == "une cellule":
        default = st.session_state.get("cell") if st.session_state.get("cell") in cells else cells[0]
        cid = st.selectbox("Cellule", cells, index=cells.index(default), key="land_bid",
                           format_func=lambda b: " · ".join(x for x in (D.cell_label(b), corpus[b],
                                                                         state["group"].get(b) and f"batterie {state['group'][b]}") if x))
        st.session_state["cell"] = cid
        total = len(D.cell_frame(df, cid))
        st.caption(f"Connu par le BMS : {state['cursor'][cid]} / {total} résumés.")
        targets = [cid] if state["cursor"][cid] < total else []
        label, sel_key = "🛬 Intégrer les données du vol", cid
    else:
        if not groups:
            st.info("Aucune batterie définie : regroupez des cellules dans « Parc de cellules » → « Affecter des cellules "
                    "à une batterie », ou utilisez « Préparer la démo » dans la barre latérale.")
            targets, label, sel_key = [], "🛬 Intégrer les données du vol de la batterie", None
        else:
            gsel = st.selectbox("Batterie", groups, key="land_group")
            members = [c_ for c_ in cells if state["group"].get(c_) == gsel]
            st.caption(f"{len(members)} cellules : " + ", ".join(D.cell_label(c_) for c_ in members))
            targets = [c_ for c_ in members if state["cursor"][c_] < len(D.cell_frame(df, c_))]
            label, sel_key = f"🛬 Intégrer les données du vol de {gsel}", f"batterie:{gsel}"
    if st.button(label, type="primary", disabled=not S.can("ingest") or not targets):
        results = [land_one(c_, k) for c_ in targets]
        D.save_state(state)
        st.session_state["land_result"] = (sel_key, results)
        st.rerun()
    res = st.session_state.get("land_result")
    if res and sel_key is not None and res[0] == sel_key:
        results = res[1]
        ok = [r for r in results if r["after"] is not None]
        if len(results) == 1 and ok:
            r = ok[0]
            c = st.columns(3)
            ui.kpi(c[0], "SoH estimé", f"{r['after']['soh_now']:.1f} %", f"avant : {r['before']['soh_now']:.1f} %")
            ui.kpi(c[1], "RUL prudente", ui.fmt_rul(r["after"]["rul_prudent"]), f"avant : {ui.fmt_rul(r['before']['rul_prudent'])}")
            c[2].markdown(f"<div class='kpi'><div class='lab'>Statut</div><div style='margin-top:8px'>{ui.badge(r['s_after'])}</div>"
                          f"<div class='sub'>avant : {ui.status_text(r['s_before'])}</div></div>", unsafe_allow_html=True)
        elif ok:
            weak_b = min(ok, key=lambda r: r["before"]["soh_now"])
            weak_a = min(ok, key=lambda r: r["after"]["soh_now"])
            c = st.columns(3)
            ui.kpi(c[0], "SoH de la batterie (cellule la plus faible)", f"{weak_a['after']['soh_now']:.1f} %",
                   f"avant : {weak_b['before']['soh_now']:.1f} % · {D.cell_label(weak_a['cid'])}")
            ui.kpi(c[1], "RUL prudente de la batterie", ui.fmt_rul(min(r["after"]["rul_prudent"] for r in ok)),
                   f"avant : {ui.fmt_rul(min(r['before']['rul_prudent'] for r in ok))}")
            worst = max(ok, key=lambda r: C.STATUS[r["s_after"]]["rank"])
            c[2].markdown(f"<div class='kpi'><div class='lab'>Statut de la batterie</div><div style='margin-top:8px'>"
                          f"{ui.badge(worst['s_after'])}</div><div class='sub'>{len(ok)} cellules mises à jour</div></div>",
                          unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"cellule": D.cell_label(r["cid"]), "SoH avant (%)": r["before"]["soh_now"],
                                        "SoH après (%)": r["after"]["soh_now"], "statut avant": ui.status_text(r["s_before"]),
                                        "statut après": ui.status_text(r["s_after"])} for r in ok]),
                         hide_index=True, width="stretch",
                         column_config={c_: st.column_config.NumberColumn(format="%.2f") for c_ in ["SoH avant (%)", "SoH après (%)"]})
        for r in ok:
            if C.STATUS[r["s_after"]]["rank"] > C.STATUS[r["s_before"]]["rank"]:
                st.warning(f"{D.cell_label(r['cid'])} : {ui.status_text(r['s_before'])} → {ui.status_text(r['s_after'])}. "
                           "Notification à l'ingénieur fiabilité recommandée.")
        for r in results:
            if r["after"] is None:
                st.error(f"{D.cell_label(r['cid'])} : données refusées par le contrôle qualité.")
        st.markdown("**Contrôle qualité des données reçues**")
        reps = []
        for r in results:
            rep = r["report"].copy()
            rep.insert(0, "cellule", D.cell_label(r["cid"]))
            reps.append(rep)
        show_report(pd.concat(reps, ignore_index=True))


with t2:
    st.markdown("Import d'un export BMS (CSV ou Parquet, **27 colonnes officielles**) pour une cellule **hors jeu de référence**. "
                "Le fichier est contrôlé avant tout enregistrement ; un fichier refusé part en quarantaine.")
    ext = list(state["external"])
    mode = st.radio("Cellule", ["Nouvelle cellule", "Cellule déjà importée"], horizontal=True,
                    disabled=False, index=0 if not ext else 1)
    if mode == "Nouvelle cellule" or not ext:
        cid2 = st.text_input("Identifiant de la nouvelle cellule", "CEL-NEW-001").strip().upper()
        group = st.text_input("Batterie d'appartenance (facultatif)", "").strip().upper()
    else:
        cid2 = st.selectbox("Cellule importée", ext)
        group = state["group"].get(cid2, "")
    up = st.file_uploader("Fichier du vol", type=["csv", "parquet"], accept_multiple_files=False)
    if up is not None:
        data = up.getvalue()
        if len(data) > 25 * 1024 * 1024:
            st.error("Fichier trop volumineux (25 Mo maximum).")
        else:
            st.caption(f"Empreinte SHA-256 : `{S.file_sha256(data)[:16]}…` (conservée dans le journal d'audit)")
            report, ok, msg = I.ingest_bytes(state, cid2, up.name, data, settings, group, commit=False)
            if report is None:
                st.error(msg)
            else:
                show_report(report)
                label = "✅ Enregistrer dans le BMS" if ok else "⛔ Mettre en quarantaine"
                if st.button(label, type="primary", disabled=not S.can("ingest")):
                    report, ok, msg = I.ingest_bytes(state, cid2, up.name, data, settings, group, commit=True)
                    (st.success if ok else st.error)(msg)
                    if ok:
                        st.session_state["cell"] = cid2
                        fc, stt = summary(cid2)
                        st.markdown(f"Statut : {ui.badge(stt)} · SoH estimé {fc['soh_now']:.1f} % · RUL prudente "
                                    f"{ui.fmt_rul(fc['rul_prudent'])} (modèle entraîné sur tout le jeu de référence)",
                                    unsafe_allow_html=True)

with t3:
    st.markdown(f"""Pour un fonctionnement **autonome**, l'outil de collecte au sol dépose les fichiers dans
`data/bms_registry/inbox/` sous la forme `<CELLULE>__<nom>.csv`. Ils sont traités par le bouton ci-dessous ou,
sans interface, par une tâche planifiée :

```bash
python scripts/ingest_inbox.py        # à lancer toutes les 15 min (cron / Planificateur de tâches)
```
Fichiers acceptés → `inbox/traites/` · refusés → `quarantine/` · chaque décision est écrite au journal d'audit.""")
    files = sorted(p.name for p in C.INBOX_DIR.glob("*") if p.is_file()) if C.INBOX_DIR.exists() else []
    st.write(f"Fichiers en attente : **{len(files)}**", files if files else "")
    if st.button("Traiter la boîte de dépôt maintenant", disabled=not S.can("ingest") or not files):
        out = I.process_inbox(state, settings)
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")

with t4:
    tpl = V.template()
    st.download_button("⬇️ Gabarit CSV (27 colonnes + 1 ligne d'exemple)", tpl.to_csv(index=False).encode("utf-8"),
                       "gabarit_import_bms.csv", "text/csv")
    doc = pd.DataFrame({"colonne": FEATURES})
    units = {"EFC": "cycles", "age_days": "jours", "v_mean": "V", "v_std": "V", "i_mean": "A", "i_std": "A", "i_rms": "A",
             "t_mean": "°C", "t_min": "°C", "t_max": "°C", "t_delta": "°C", "soc_mean": "fraction (0,8 = 80 %)",
             "soc_std": "fraction", "soc_delta": "fraction", "rest_fraction": "fraction", "charge_Ah": "Ah",
             "discharge_Ah": "Ah", "max_rest_hours": "h", "duration_hours": "h", "delta_EFC": "cycles",
             "high_soc_hours_cumulative": "h cumulées", "hot_hours_cumulative": "h cumulées",
             "cold_hours_cumulative": "h cumulées", "high_c_rate_hours_cumulative": "h cumulées",
             "has_cu": "booléen", "soh_last_cu": "% (vide avant le 1er CU)", "EFC_last_cu": "cycles (vide avant le 1er CU)"}
    doc["unité"] = doc["colonne"].map(units)
    doc["plage contrôlée"] = doc["colonne"].map(lambda c: f"[{V.RANGES[c][0]}, {V.RANGES[c][1]}]" if c in V.RANGES else
                                                ("croissante" if c in V.MONOTONE else ""))
    st.dataframe(doc, hide_index=True, width="stretch", height=420)
