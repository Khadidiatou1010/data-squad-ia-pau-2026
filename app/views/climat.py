"""Impact climatique : empreinte par kWh restitué et gain d'une meilleure gestion des cellules."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bms import climate as K
from bms import config as C
from bms import data as D
from bms import diagnostics as G
from bms import ui

ctx = st.session_state["ctx"]
df, state, settings = ctx["df"], ctx["state"], ctx["settings"]
ui.hero("Impact climatique de l'usage des cellules",
        "Plus une cellule s'use vite, plus chaque kWh qu'elle fournit coûte cher en CO₂ : bien la gérer, c'est décarboner")
ui.demo_banner(ctx)

with st.expander("Hypothèses (modifiables) et sources", expanded=False):
    c = st.columns(3)
    p = dict(K.DEFAULTS)
    p["cells_per_battery"] = c[0].number_input("Cellules par batterie", 1, 400, K.DEFAULTS["cells_per_battery"],
                                               help="Hypothèse : batterie 28 V = 8 cellules en série pour le réseau de bord.")
    p["v_nom"] = c[0].number_input("Tension nominale cellule (V)", 3.0, 4.0, K.DEFAULTS["v_nom"], 0.05)
    p["ef_fab"] = c[1].slider("Fabrication (kg CO₂e / kWh)", 40.0, 200.0, K.DEFAULTS["ef_fab"], 5.0,
                              help="41 à 89 kg CO₂e/kWh pour la production de cellules en 2020 selon la région "
                                   "(Xu et al., 2022) ; jusqu'à ~200 pour certaines analyses NMC complètes.")
    grid = c[1].radio("Électricité de recharge", ["France 2025 (19,6 g/kWh)", "Moyenne UE 2025 (178 g/kWh)", "Autre"],
                      help="RTE, Bilan électrique 2025.")
    p["grid_g"] = {"France 2025 (19,6 g/kWh)": 19.6, "Moyenne UE 2025 (178 g/kWh)": 178.0}.get(grid) or \
        c[1].number_input("g CO₂e / kWh", 0.0, 1200.0, 300.0)
    p["eta"] = c[2].slider("Rendement charge/décharge", 0.80, 1.0, K.DEFAULTS["eta"], 0.01)
    st.caption("Ordres de grandeur pour comparer des cellules entre elles, pas un bilan carbone certifié. "
               "Hors périmètre : fin de vie (recyclage, seconde vie), transport, effet sur la consommation de carburant de l'avion.")

tab = ui.fleet_status(ctx)
rows = []
for _, r in tab.iterrows():
    h = D.history(df, state, r["cell"])
    soh0 = float(h["soh_last_cu"].dropna().iloc[0]) if h["soh_last_cu"].notna().any() else 100.0
    lc = K.lifecycle(r["EFC"], r["RUL (EFC)"], soh0, settings["soh_eol"], p)
    rows.append({**r.to_dict(), **lc, "delivered": K.delivered_kwh(h, p),
                 "rate": G.cu_rate(h)})                     # pente des check-ups déjà connus (causal)
cl = pd.DataFrame(rows)

k = st.columns(4)
ui.kpi(k[0], "Énergie nominale d'une cellule", f"{K.cell_kwh(p) * 1000:.0f} Wh",
       f"30 Ah × {p['v_nom']} V · batterie de {p['cells_per_battery']} : {K.cell_kwh(p) * p['cells_per_battery']:.2f} kWh")
ui.kpi(k[1], "Empreinte de fabrication", f"{K.cell_kwh(p) * p['ef_fab']:.1f} kg CO₂e",
       f"par cellule · {K.cell_kwh(p) * p['ef_fab'] * p['cells_per_battery']:.0f} kg par batterie")
ui.kpi(k[2], "Empreinte médiane", f"{cl['g_per_kwh'].median():.0f} g CO₂e/kWh", "par kWh restitué sur la vie")
ui.kpi(k[3], "Énergie déjà restituée", f"{cl['delivered'].sum():,.0f} kWh".replace(",", " "), "toutes cellules, historiques connus")

left, right = st.columns([1.3, 1])
with left:
    st.subheader("Usure rapide = empreinte élevée")
    fig = go.Figure()
    for key_s in ["ok", "watch", "maint", "eol", "nodata"]:
        sub = cl[cl["status"] == key_s]
        if sub.empty:
            continue
        s = C.STATUS[key_s]
        fig.add_trace(go.Scatter(x=sub["rate"], y=sub["g_per_kwh"], mode="markers", name=f"{s['icon']} {s['label']}",
                                 marker=dict(size=10, color=s["color"], line=dict(color="#fff", width=2)),
                                 customdata=np.c_[sub["Cellule"], sub["efc_life"]],
                                 hovertemplate="<b>%{customdata[0]}</b><br>usure %{x:.2f} pts/100 EFC<br>"
                                               "%{y:.0f} g CO₂e/kWh<br>vie ≈ %{customdata[1]:.0f} EFC<extra></extra>"))
    ui.base_layout(fig, height=380, x_title="Vitesse d'usure (points de SoH / 100 EFC)", y_title="g CO₂e par kWh restitué")
    fig.update_xaxes(type="log")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.caption("Chaque point est une cellule. Durée de vie = EFC actuel + RUL prévue par le modèle sélectionné.")
with right:
    st.subheader("Gain d'une meilleure gestion")
    ext = st.slider("Allongement de durée de vie obtenu (recommandations du diagnostic)", 0, 50, 15, 5, format="+%d %%") / 100
    n_ac = st.number_input("Nombre d'avions", 1, 5000, 100)
    packs = st.number_input("Batteries par avion", 1, 10, 1)
    fab = K.cell_kwh(p) * p["ef_fab"]
    av = K.avoided_by_extension(fab, ext)
    st.metric("CO₂e de fabrication évité par batterie remplacée", f"{av * p['cells_per_battery']:.0f} kg",
              help=f"{av:.2f} kg par cellule × {p['cells_per_battery']} cellules")
    st.metric("Sur la flotte, par génération de batteries",
              f"{av * p['cells_per_battery'] * n_ac * packs / 1000:,.1f} t CO₂e".replace(",", " "))
    st.caption("Allonger la vie de x % évite la fabrication de x/(1+x) cellule par cellule remplacée. "
               "En France, l'électricité de recharge pèse peu : l'essentiel de l'empreinte vient de la fabrication.")

st.subheader("Bilan par cellule")
show = cl[["Cellule", "Corpus", "Statut", "EFC", "efc_life", "e_life", "co2_fab", "co2_elec", "g_per_kwh", "capped"]].rename(columns={
    "efc_life": "vie prévue (EFC)", "e_life": "énergie sur la vie (kWh)", "co2_fab": "fabrication (kg)",
    "co2_elec": "recharge (kg)", "g_per_kwh": "g CO₂e/kWh", "capped": "RUL hors horizon"})
st.dataframe(show.sort_values("g CO₂e/kWh", ascending=False), hide_index=True, width="stretch", height=320,
             column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                            ["EFC", "vie prévue (EFC)", "énergie sur la vie (kWh)", "fabrication (kg)", "recharge (kg)", "g CO₂e/kWh"]})
