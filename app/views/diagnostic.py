"""Diagnostic : pourquoi cette cellule se dégrade, et que faire."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bms import config as C
from bms import data as D
from bms import diagnostics as G
from bms import ui

ctx = st.session_state["ctx"]
df, state = ctx["df"], ctx["state"]
ui.hero("Diagnostic de la dégradation",
        "Exposition aux causes racines, mécanismes probables, part calendaire / cyclage et recommandations d'exploitation")
ui.demo_banner(ctx)

cid = ui.cell_picker(ctx, key="diag")
h = D.history(df, state, cid)
key = f"{df['cell_id'].nunique()}-{len(df)}"
ref = G.fleet_reference(df, key)
ind = G.indicators(h)
sc = G.scores(ind, ref)
em = G.explain_model(ref, key)
att = G.attribution(ind, em)
own_rate = G.cu_rate(h)
dec = G.calendar_vs_cycling(h)

k = st.columns(4)
ui.kpi(k[0], "Vitesse d'usure mesurée", f"{own_rate:.2f}" if np.isfinite(own_rate) else "—",
       "points de SoH / 100 EFC (pente des check-ups)")
ui.kpi(k[1], "Médiane du parc", f"{ref['rate'].median():.2f}", "points de SoH / 100 EFC")
if dec:
    ui.kpi(k[2], "Part calendaire de la perte", f"{100 * dec['part_calendaire']:.0f} %",
           f"{dec['calendaire']:.1f} pts (temps) · {dec['cyclage']:.1f} pts (cycles)")
else:
    ui.kpi(k[2], "Part calendaire de la perte", "—", "il faut au moins 3 check-ups")
top = att.iloc[0]
ui.kpi(k[3], "Facteur aggravant principal", top["cause"], f"× {top['facteur']:.2f} sur la vitesse d'usure")

st.write("")
left, right = st.columns([1, 1])
with left:
    st.subheader("Exposition aux causes racines")
    order = list(G.CAUSES)
    vals = [sc[c] for c in order]
    fig = go.Figure(go.Bar(
        y=[G.CAUSES[c] for c in order], x=vals, orientation="h",
        marker=dict(color=[C.SERIES[0] if v < 66 else "#dc3c3d" for v in vals], cornerradius=4),
        text=[f"{v:.0f}" for v in vals], textposition="outside",
        customdata=[f"{ind[c]:.3g} {G.INDICATOR_LABEL[c]}" for c in order],
        hovertemplate="%{y}<br>score %{x:.0f}/100<br>%{customdata}<extra></extra>"))
    ui.base_layout(fig, height=330, x_title="Rang dans le parc (0 à 100)", y_title="")
    fig.update_xaxes(range=[0, 110])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.caption("0 = la moins exposée du parc, 100 = la plus exposée. Indicateurs calculés uniquement sur l'historique déjà reçu. "
               "Rouge : cellule parmi le tiers le plus exposé.")
with right:
    st.subheader("Effet estimé sur la vitesse d'usure")
    a = att.sort_values("log")
    fig = go.Figure(go.Bar(
        y=a["cause"], x=a["facteur"] - 1, base=1, orientation="h",
        marker=dict(color=["#dc3c3d" if f > 1 else C.SERIES[2] for f in a["facteur"]], cornerradius=4),
        hovertemplate="%{y}<br>× %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line=dict(color="#444", width=1))
    ui.base_layout(fig, height=330, x_title="Facteur sur la vitesse d'usure (1 = neutre)", y_title="")
    fig.update_traces(hovertemplate="%{y}<br>× %{customdata:.2f}<extra></extra>", customdata=a["facteur"])
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Facteur multiplicatif par rapport à une cellule moyenne du parc (rouge : aggrave, vert : protège). Régression ridge de log(vitesse d'usure) sur les 7 indicateurs, ajustée sur {em['n']} cellules "
               f"(R² = {em['r2']:.2f}). C'est une association statistique, pas une preuve de causalité.")

st.subheader("Où le parc s'use le plus vite : température × état de charge")
mcol, ncol = st.columns([1, 3])
metric = mcol.radio("Vitesse d'usure", ["par 100 EFC", "par 100 jours"], horizontal=False,
                    help="Par EFC : usure due à l'usage. Par jour : usure due au temps (calendaire) et à l'usage.")
mkey = "rate" if metric == "par 100 EFC" else "rate_days"
med, cnt = G.comfort_map(ref, mkey)
z = med.to_numpy(float)
txt = [[("" if not np.isfinite(z[i, j]) else f"<b>{z[i, j]:.2f}</b><br>n = {int(cnt.iloc[i, j])}")
        for j in range(z.shape[1])] for i in range(z.shape[0])]
fig = go.Figure(go.Heatmap(
    z=z, x=list(med.columns), y=list(med.index), text=txt, texttemplate="%{text}", hoverongaps=False,
    textfont=dict(size=13),
    colorscale=[[0, "#eef4fc"], [0.5, "#5b9be6"], [1, "#0b2545"]], colorbar=dict(title=f"pts de SoH<br>{metric}"),
    hovertemplate="%{y} · %{x}<br>médiane : %{z:.2f} pts " + metric + "<extra></extra>"))
t_here, s_here = G.bin_of(float(np.average(h["t_mean"], weights=h["duration_hours"].clip(lower=1e-9))),
                          float(np.average(h["soc_mean"], weights=h["duration_hours"].clip(lower=1e-9))))
xi, yi = list(med.columns).index(t_here), list(med.index).index(s_here)
fig.add_shape(type="rect", x0=xi - 0.5, x1=xi + 0.5, y0=yi - 0.5, y1=yi + 0.5, line=dict(color="#dc3c3d", width=3))
fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
                  font=dict(color=C.INK, size=13))
ncol.plotly_chart(fig, width="stretch")
ncol.caption(f"Médiane, sur les cellules du parc, de la pente de perte de SoH entre check-ups, selon leurs température et "
             f"SoC moyens (n = nombre de cellules). Cadre rouge : conditions de vie de {D.cell_label(cid)}. "
             "Cases vides : aucune cellule dans ces conditions.")

st.subheader("Des causes aux effets mesurables")
nodes, links = G.sankey_links(sc)
cause_keys = list(G.CAUSES)
node_colors = []
for t, k_, _ in nodes:
    if t == "cause":
        node_colors.append("#dc3c3d" if sc[k_] >= 66 else ("#fbb315" if sc[k_] >= 33 else "#9c9c9c"))
    elif t == "effect":
        node_colors.append("#dc3c3d" if k_ == "cap" else "#b0b7c3")
    else:
        node_colors.append(C.NAVY if t == "mode" else "#1d4e89")
link_colors = []
for s_, t_, v, c in links:
    src_key = c
    if src_key is None:
        link_colors.append("rgba(29,78,137,0.18)")
    else:
        link_colors.append("rgba(220,60,61,0.35)" if sc[src_key] >= 66 else "rgba(120,120,120,0.22)")
fig = go.Figure(go.Sankey(
    arrangement="snap",
    node=dict(label=[n_[2] for n_ in nodes], color=node_colors, pad=12, thickness=14,
              line=dict(color="#fff", width=1)),
    link=dict(source=[l[0] for l in links], target=[l[1] for l in links], value=[l[2] for l in links],
              color=link_colors, hovertemplate="%{source.label} → %{target.label}<extra></extra>")))
fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), font=dict(size=12, color=C.INK))
st.plotly_chart(fig, width="stretch")
st.caption("Largeur des flux proportionnelle à l'exposition de cette cellule. Liens relevés sur la figure de référence de l'équipe, d'après Birkl et al. (2017), "
           "Degradation diagnostics for lithium ion cells, J. Power Sources 341. Nos données mesurent la capacité "
           "(SoH), pas la résistance interne : la branche « hausse de résistance » reste qualitative. "
           "Liens à faire valider par l'experte chimie de l'équipe mentor.")

st.subheader("Recommandations d'exploitation")
for _, r in att.head(3).iterrows():
    if r["facteur"] > 1.02 or sc[r["key"]] >= 66:
        st.markdown(f"- **{r['cause']}** (× {r['facteur']:.2f}, exposition {sc[r['key']]:.0f}/100) : {G.ADVICE[r['key']]}")
if dec:
    if dec["part_calendaire"] > 0.6:
        st.info("La perte est surtout **calendaire** : c'est le temps passé (et l'état de charge / la température au sol) "
                "qui use la cellule, plus que les vols eux-mêmes.")
    elif dec["part_calendaire"] < 0.4:
        st.info("La perte est surtout liée au **cyclage** : intensité d'usage, courant et profondeur de décharge dominent.")

with st.expander("Détail des indicateurs et du parc de référence"):
    tab = pd.DataFrame({"cause": [G.CAUSES[c] for c in cause_keys], "indicateur": [G.INDICATOR_LABEL[c] for c in cause_keys],
                        "valeur cellule": [ind[c] for c in cause_keys],
                        "médiane du parc": [ref[c].median() for c in cause_keys], "score /100": [sc[c] for c in cause_keys]})
    st.dataframe(tab, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3g") for c in ["valeur cellule", "médiane du parc", "score /100"]})
