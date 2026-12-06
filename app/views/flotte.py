"""Parc de cellules : état de chaque cellule, priorités de maintenance, vue par batterie (cellule la plus faible)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bms import config as C
from bms import data as D
from bms import models as M
from bms import security as S
from bms import ui

ctx = st.session_state["ctx"]
ui.hero("Parc de cellules",
        f"État de santé estimé de chaque cellule, durée de vie restante prudente et priorités de maintenance · "
        f"modèle : <b>{M.label(ctx['model'])}</b>")
ui.demo_banner(ctx)
ui.model_notice(ctx)

tab = ui.fleet_status(ctx)
n = len(tab)
counts = tab["status"].value_counts()
c = st.columns(6)
ui.kpi(c[0], "Cellules suivies", f"{n}", f"{tab['Corpus'].nunique()} corpus d'essais")
ui.kpi(c[1], "SoH moyen estimé", f"{tab['SoH estimé (%)'].mean():.1f} %", "toutes cellules")
for col, key in zip(c[2:], ["ok", "watch", "maint", "eol"]):
    s = C.STATUS[key]
    ui.kpi(col, f"{s['icon']} {s['label']}", f"{int(counts.get(key, 0))}",
           f"{100 * counts.get(key, 0) / max(n, 1):.0f} % des cellules")

st.write("")
left, right = st.columns([1.35, 1])
with left:
    st.subheader("Carte des risques")
    fin = tab["RUL prudente (EFC)"].replace(np.inf, C.EXTRAPOLATION_EFC)
    fig = go.Figure()
    for key in ["ok", "watch", "maint", "eol", "nodata"]:
        sub = tab[tab["status"] == key]
        if sub.empty:
            continue
        s = C.STATUS[key]
        fig.add_trace(go.Scatter(
            x=sub["SoH estimé (%)"], y=fin[sub.index], mode="markers", name=f"{s['icon']} {s['label']}",
            marker=dict(size=11, color=s["color"], line=dict(color="#fff", width=2)),
            customdata=np.c_[sub["Cellule"], sub["Corpus"]],
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>SoH %{x:.1f} %<br>RUL prudente %{y:.0f} EFC<extra></extra>"))
    st_ = ctx["settings"]
    fig.add_vline(x=st_["soh_eol"], line=dict(color="#444", dash="dash", width=1))
    fig.add_hline(y=st_["rul_watch_efc"], line=dict(color="#999", dash="dot", width=1),
                  annotation_text="seuil de surveillance (RUL)", annotation_position="top right")
    ui.base_layout(fig, height=380, y_title="RUL prudente (EFC, borne basse 90 %)", x_title="SoH estimé aujourd'hui (%)")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.caption("En bas à gauche : cellules à traiter en priorité. RUL prudente = premier passage sous le seuil de fin de vie "
               "de la borne basse de l'intervalle (en aéronautique, surestimer la durée de vie coûte plus cher que la sous-estimer).")
with right:
    st.subheader("Priorités")
    prio = tab[tab["rank"] >= 1].sort_values(["rank", "RUL prudente (EFC)"], ascending=[False, True]).head(8)
    if prio.empty:
        st.success("Aucune cellule en surveillance, maintenance ou retrait.")
    for _, r in prio.iterrows():
        if r["status"] == "eol":
            detail = f"SoH {r['SoH estimé (%)']:.1f} % : sous le seuil de fin de vie, remplacement à programmer"
        else:
            jours = f" · ≈ {r['RUL prudente (jours)']:.0f} j au rythme actuel" if np.isfinite(r["RUL prudente (jours)"]) else ""
            detail = f"SoH {r['SoH estimé (%)']:.1f} % · RUL prudente {ui.fmt_rul(r['RUL prudente (EFC)'])}{jours}"
        grp = f" · batterie {r['Batterie']}" if r["Batterie"] else ""
        st.markdown(f"{ui.badge(r['status'])} **{r['Cellule']}** · {r['Corpus']}{grp}<br>"
                    f"<span class='small-note'>{detail}</span>", unsafe_allow_html=True)

st.subheader("Registre des cellules")
show = tab.sort_values(["rank", "RUL prudente (EFC)"], ascending=[False, True]).drop(columns=["status", "rank", "cell", "in_sample"])
show = show.replace([np.inf], np.nan)
st.dataframe(
    show, width="stretch", hide_index=True, height=380,
    column_config={
        "SoH estimé (%)": st.column_config.ProgressColumn("SoH estimé", format="%.1f %%", min_value=50, max_value=100),
        "Dernier CU (%)": st.column_config.NumberColumn(format="%.1f"),
        "EFC": st.column_config.NumberColumn(format="%.0f"), "Âge (j)": st.column_config.NumberColumn(format="%.0f"),
        "RUL (EFC)": st.column_config.NumberColumn(format="%.0f", help="Vide = au-delà de l'horizon d'extrapolation"),
        "RUL prudente (EFC)": st.column_config.NumberColumn(format="%.0f"),
        "RUL prudente (jours)": st.column_config.NumberColumn(format="%.0f"),
        "EFC/jour": st.column_config.NumberColumn(format="%.2f"), "T moy (°C)": st.column_config.NumberColumn(format="%.1f"),
        "Batterie": st.column_config.TextColumn(help="Batterie d'appartenance, si la cellule a été affectée à un assemblage"),
    })
st.download_button("⬇️ Exporter le registre (CSV)", show.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   "registre_cellules.csv", "text/csv", disabled=not S.can("ingest"))

# ---------------------------------------------------------------------------------------------
st.subheader("Vue batterie : assemblages de cellules")
st.caption("Une batterie est un assemblage de cellules : sa capacité utile et sa fin de vie sont fixées par sa cellule "
           "la plus faible. Regroupez des cellules pour suivre une batterie.")
groups = tab[tab["Batterie"] != ""]
if not groups.empty:
    agg = []
    for g, sub in groups.groupby("Batterie"):
        weakest = sub.loc[sub["SoH estimé (%)"].idxmin()]
        worst = sub.loc[sub["rank"].idxmax()]
        agg.append({"Batterie": g, "Cellules": len(sub), "SoH batterie (%) = cellule la plus faible": weakest["SoH estimé (%)"],
                    "Cellule la plus faible": weakest["Cellule"], "Écart de SoH entre cellules (pts)":
                    sub["SoH estimé (%)"].max() - sub["SoH estimé (%)"].min(),
                    "RUL prudente batterie (EFC)": sub["RUL prudente (EFC)"].min(), "Statut": worst["Statut"]})
    st.dataframe(pd.DataFrame(agg).replace([np.inf], np.nan), hide_index=True, width="stretch",
                 column_config={"SoH batterie (%) = cellule la plus faible": st.column_config.NumberColumn(format="%.1f"),
                                "Écart de SoH entre cellules (pts)": st.column_config.NumberColumn(format="%.1f"),
                                "RUL prudente batterie (EFC)": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Un écart de SoH important entre cellules d'une même batterie signale un déséquilibre "
               "(refroidissement inégal, cellule défaillante) : à inspecter même si la moyenne est bonne.")
with st.expander("Affecter des cellules à une batterie", expanded=groups.empty):
    labels = dict(zip(tab["cell"], tab["Cellule"]))
    g1, g2 = st.columns([1, 2])
    gname = g1.text_input("Nom de la batterie", "BAT-01").strip().upper()
    chosen = g2.multiselect("Cellules", list(labels), format_func=labels.get, placeholder="Choisir les cellules")
    if st.button("Enregistrer l'assemblage", disabled=not S.can("ingest") or not chosen or not gname):
        for cell in chosen:
            ctx["state"]["group"][cell] = gname
        D.save_state(ctx["state"])
        S.audit("assemblage_batterie", details=f"{gname} : {len(chosen)} cellules")
        st.rerun()

a, b = st.columns(2)
with a:
    cid = ui.cell_picker(ctx, key="flotte", label="Ouvrir la fiche d'une cellule")
    if st.button("📈 Ouvrir la fiche cellule", width="stretch"):
        st.switch_page("views/prevision.py")
with b:
    st.markdown("**Démonstration : retour de vol pour tout le parc**")
    st.caption(f"Chaque cellule reçoit les {ctx['settings']['rows_per_landing']} résumés suivants de sa série réelle "
               "(données jamais vues par le BMS jusque-là).")
    if st.button("🛬 Simuler un retour de vol de tout le parc", width="stretch", disabled=not S.can("ingest")):
        k = ctx["settings"]["rows_per_landing"]
        added = sum(D.advance(ctx["state"], ctx["df"], c_, k) for c_ in list(ctx["state"]["cursor"]))
        D.save_state(ctx["state"])
        S.audit("atterrissage_parc", details=f"{added} résumés ajoutés, modèle {ctx['model']}")
        st.toast(f"{added} nouveaux résumés intégrés", icon="🛬")
        st.rerun()
