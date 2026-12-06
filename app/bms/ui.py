"""Briques d'interface partagées : style, contexte, cartes KPI, graphiques Plotly."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import config as C
from . import data as D
from . import models as M

CSS = f"""
<style>
:root {{ --navy: {C.NAVY}; --accent: {C.ACCENT}; --ink: {C.INK}; --ink2: {C.INK_2}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }}
h1, h2, h3 {{ color: var(--navy); letter-spacing: -0.01em; }}
.bms-hero {{ background: linear-gradient(120deg, {C.NAVY} 0%, #13315c 60%, #1d4e89 100%);
  color: #fff; border-radius: 14px; padding: 18px 24px; margin-bottom: 18px; }}
.bms-hero h1 {{ color: #fff; margin: 0; font-size: 1.65rem; }}
.bms-hero p {{ color: #cfe0f5; margin: 4px 0 0 0; font-size: 0.95rem; }}
.kpi {{ background: #fff; border: 1px solid #e3e8ef; border-radius: 12px; padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%; }}
.kpi .lab {{ color: var(--ink2); font-size: .80rem; text-transform: uppercase; letter-spacing: .04em; }}
.kpi .val {{ color: var(--ink); font-size: 1.7rem; font-weight: 650; line-height: 1.2; margin-top: 2px; }}
.kpi .sub {{ color: var(--ink2); font-size: .82rem; margin-top: 2px; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .85rem; font-weight: 600;
  border: 1px solid rgba(0,0,0,.08); color: {C.INK}; }}
.demo-banner {{ background: #fff7e0; border: 1px solid #f2d27a; color: #5c4400; border-radius: 10px;
  padding: 8px 14px; margin-bottom: 12px; font-size: .9rem; }}
.login-card {{ text-align: center; margin: 40px 0 10px 0; }}
.small-note {{ color: var(--ink2); font-size: .82rem; }}
div[data-testid="stSidebarNav"] {{ padding-top: .5rem; }}
</style>
"""


PRESENTATION_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"] { font-size: 18px; }
.bms-hero h1 { font-size: 2.1rem !important; }
.bms-hero p { font-size: 1.1rem !important; }
.kpi .val { font-size: 2.1rem !important; }
.kpi .lab, .kpi .sub { font-size: .95rem !important; }
.tech { display: none !important; }
[data-testid="stCaptionContainer"] { font-size: .95rem; }
</style>
"""


def presentation() -> bool:
    return bool(st.session_state.get("presentation"))


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f"<div class='bms-hero'><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = ""):
    col.markdown(f"<div class='kpi'><div class='lab'>{label}</div><div class='val'>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def badge(status: str) -> str:
    s = C.STATUS[status]
    return (f"<span class='badge' style='background:{s['color']}22;border-color:{s['color']}'>"
            f"{s['icon']} {s['label']}</span>")


def status_text(status: str) -> str:
    s = C.STATUS[status]
    return f"{s['icon']} {s['label']}"


def fmt_rul(x: float) -> str:
    if not np.isfinite(x):
        return f"> {C.EXTRAPOLATION_EFC} EFC"
    if x <= 0:
        return "0 EFC (fin de vie)"
    return f"{x:,.0f} EFC".replace(",", " ")


# ----------------------------------------------------------------------------------
# Contexte partagé par les pages
# ----------------------------------------------------------------------------------
def context() -> dict:
    df, demo = D.fleet()
    state = D.load_state(df)
    settings = D.load_settings()
    models = M.available()
    model = st.session_state.get("model")
    if model not in models:
        model = settings["default_model"] if settings["default_model"] in models else next(iter(models), None)
        st.session_state["model"] = model
    return {"df": df, "demo": demo, "state": state, "settings": settings, "models": models, "model": model}


def demo_banner(ctx):
    if ctx["demo"]:
        st.markdown("<div class='demo-banner'>⚠️ <b>Données synthétiques</b> : data/train.parquet est absent. "
                    "Copiez le fichier de Daher dans data/ pour travailler sur les vraies cellules.</div>",
                    unsafe_allow_html=True)


def model_notice(ctx):
    """Rappel d'honnêteté quand le modèle affiché est le modèle final figé (entraîné sur tout le train)."""
    info = ctx["models"].get(ctx["model"], {})
    if info.get("kind") == "fige" and not ctx["demo"]:
        st.caption(f"ℹ️ **{ctx['model']}** est le modèle final figé (empreinte {info['version']}), entraîné sur toutes "
                   "les cellules du train : sur ces cellules, ses erreurs sont optimistes. Le score honnête est celui de la "
                   "validation croisée (page Système, onglet Modèles).")


def cell_picker(ctx, key="cell", label="Cellule"):
    state, df = ctx["state"], ctx["df"]
    bids = D.cell_ids(state)
    corpus = df.groupby("cell_id")["corpus"].first().to_dict()

    def name(b):
        grp = state["group"].get(b, "")
        return " · ".join(x for x in (D.cell_label(b), corpus.get(b, "importée"), grp and f"batterie {grp}") if x)
    names = {b: name(b) for b in bids}
    default = st.session_state.get("cell", bids[0])
    if default not in bids:
        default = bids[0]
    cid = st.selectbox(label, bids, index=bids.index(default), format_func=names.get, key=f"pick_{key}")
    st.session_state["cell"] = cid
    return cid


def model_color(name: str, all_names: list[str]) -> str:
    if name in C.MODEL_COLORS:
        return C.MODEL_COLORS[name]
    others = [n for n in sorted(all_names) if n not in C.MODEL_COLORS]
    return C.SERIES[others.index(name) % len(C.SERIES)] if name in others else C.SERIES[0]


def base_layout(fig: go.Figure, height=430, y_title="SoH (%)", x_title="EFC (cycles complets équivalents)"):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
        font=dict(family="Inter, Segoe UI, sans-serif", color=C.INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", hoverlabel=dict(bgcolor="#fff"))
    fig.update_xaxes(title=x_title, gridcolor=C.GRID, zeroline=False, linecolor="#bbb")
    fig.update_yaxes(title=y_title, gridcolor=C.GRID, zeroline=False, linecolor="#bbb")
    return fig


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def forecast_figure(full: pd.DataFrame, origin_row: int, fcs: dict, all_models: list[str],
                    eol: float, show_truth: bool = True, horizon_max: float | None = None) -> go.Figure:
    fig = go.Figure()
    hist = full.iloc[: origin_row + 1]
    efc0 = float(hist["EFC"].iloc[-1])
    if show_truth and D.TARGET in full.columns:
        fig.add_trace(go.Scatter(x=full["EFC"], y=full[D.TARGET], name="Vérité terrain (SoH interpolé PCHIP)",
                                 line=dict(color="#b5b5b5", width=1.5, dash="dot"), hoverinfo="skip"))
    cu = D.cu_points(hist)
    if len(cu):
        fig.add_trace(go.Scatter(x=hist["EFC"], y=hist["soh_last_cu"], name="Dernier check-up connu",
                                 line=dict(color=C.NAVY, width=1.5, shape="hv"), opacity=0.55,
                                 hovertemplate="dernier CU : %{y:.2f} %<extra></extra>"))
        fig.add_trace(go.Scatter(x=cu["EFC"], y=cu["SoH"], mode="markers", name="Check-up (mesure réelle)",
                                 marker=dict(color=C.NAVY, size=8, line=dict(color="#fff", width=2)),
                                 hovertemplate="CU à %{x:.0f} EFC : %{y:.2f} %<extra></extra>"))
    for name, fc in fcs.items():
        g = fc["grid"]
        if horizon_max is not None:
            g = g[g["horizon"] <= horizon_max]
        col = model_color(name, all_models)
        x = np.r_[efc0, g["efc"].to_numpy()]
        y = np.r_[fc["soh_now"], g["pred"].to_numpy()]
        lo = np.r_[fc["soh_now"], g["low"].to_numpy()]
        hi = np.r_[fc["soh_now"], g["high"].to_numpy()]
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                 fillcolor=_rgba(col, 0.13), line=dict(width=0), hoverinfo="skip",
                                 name=f"{name} · intervalle 90 %", showlegend=True))
        fig.add_trace(go.Scatter(x=x, y=y, name=f"{name} · prévision", line=dict(color=col, width=2.5),
                                 hovertemplate=f"{name} : %{{y:.2f}} %<extra></extra>"))
        proto = g[g["protocole"]]
        if len(proto):
            fig.add_trace(go.Scatter(x=proto["efc"], y=proto["pred"], mode="markers", showlegend=False,
                                     marker=dict(color=col, size=6, line=dict(color="#fff", width=1.5)),
                                     hoverinfo="skip"))
        if np.isfinite(fc["rul"]) and fc["rul"] > 0:
            fig.add_trace(go.Scatter(x=[efc0 + fc["rul"]], y=[eol], mode="markers", showlegend=False,
                                     marker=dict(symbol="diamond", size=12, color=col, line=dict(color="#fff", width=2)),
                                     hovertemplate=f"{name} : fin de vie prévue à %{{x:.0f}} EFC<extra></extra>"))
    unreliable = [(n_, f["reliable_until"]) for n_, f in fcs.items() if np.isfinite(f.get("reliable_until", np.inf))]
    if unreliable:
        n_, h_ = min(unreliable, key=lambda t: t[1])
        x_end = efc0 + (horizon_max if horizon_max is not None else C.EXTRAPOLATION_EFC)
        if efc0 + h_ < x_end:
            fig.add_vrect(x0=efc0 + h_, x1=x_end, fillcolor="#9c9c9c", opacity=0.10, line_width=0,
                          annotation_text=f"extrapolation peu fiable ({n_})", annotation_position="top right")
    fig.add_hline(y=eol, line=dict(color="#444", dash="dash", width=1),
                  annotation_text=f"Fin de vie ({eol:.0f} %)", annotation_position="bottom right")
    fig.add_vline(x=efc0, line=dict(color=C.ACCENT, width=1.5),
                  annotation_text="origine (aujourd'hui)", annotation_position="top left")
    return base_layout(fig, height=470)


@st.cache_data(show_spinner=False, max_entries=20000)
def _cell_row(model: str, version: str, cid: str, n_known: int, settings_key: str, _df, _state, _settings) -> dict:
    """Ligne du registre pour une cellule ; recalculée seulement quand son historique ou les règles changent."""
    h = D.history(_df, _state, cid)
    try:
        fc = M.forecast(model, _df, _state, cid, len(h) - 1, h, _settings)
        stt = M.status(fc, _settings)
    except Exception:                                           # une cellule en erreur reste visible
        fc, stt = {"soh_now": np.nan, "rul": np.nan, "rul_prudent": np.nan, "in_sample": False}, "nodata"
    epd = D.efc_per_day(h)
    corpus = _df.loc[_df["cell_id"] == cid, "corpus"]
    return {
        "cell": cid, "Cellule": D.cell_label(cid), "Corpus": corpus.iloc[0] if len(corpus) else "importée",
        "Statut": status_text(stt), "status": stt, "rank": C.STATUS[stt]["rank"], "SoH estimé (%)": fc["soh_now"],
        "Dernier CU (%)": float(h["soh_last_cu"].dropna().iloc[-1]) if h["soh_last_cu"].notna().any() else np.nan,
        "EFC": float(h["EFC"].iloc[-1]), "Âge (j)": float(h["age_days"].iloc[-1]),
        "RUL (EFC)": fc["rul"], "RUL prudente (EFC)": fc["rul_prudent"],
        "RUL prudente (jours)": fc["rul_prudent"] / epd if epd and np.isfinite(epd) and epd > 0 else np.nan,
        "EFC/jour": epd, "T moy (°C)": float(h["t_mean"].tail(100).mean()),
        "in_sample": bool(fc.get("in_sample", False)),
    }


def fleet_table(model: str, version: str, settings_key: str, _ctx_df, _state, _settings) -> pd.DataFrame:
    rows = []
    cells = D.cell_ids(_state)
    bar = st.progress(0.0, text="Calcul de l'état du parc de cellules…") if len(cells) > 20 else None
    for k, cid in enumerate(cells):
        n_known = _state["cursor"].get(cid) or len(D.history(_ctx_df, _state, cid))
        row = dict(_cell_row(model, version, cid, int(n_known), settings_key, _ctx_df, _state, _settings))
        row["Batterie"] = _state["group"].get(cid, "")
        rows.append(row)
        if bar is not None and k % 10 == 0:
            bar.progress((k + 1) / len(cells), text="Calcul de l'état du parc de cellules…")
    if bar is not None:
        bar.empty()
    out = pd.DataFrame(rows)
    cols = ["cell", "Cellule", "Batterie"] + [c for c in out.columns if c not in ("cell", "Cellule", "Batterie")]
    return out[cols]


def fleet_status(ctx) -> pd.DataFrame:
    info = ctx["models"][ctx["model"]]
    return fleet_table(ctx["model"], info["version"], json.dumps(ctx["settings"], sort_keys=True),
                       ctx["df"], ctx["state"], ctx["settings"])
