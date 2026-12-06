"""Diagnostic de la dégradation : causes -> modes -> mécanismes -> effets.

1. Indicateurs d'exposition aux causes racines, calculés sur l'historique connu (causal).
2. Score 0-100 = rang de la cellule dans le parc de référence (train), 0 si jamais exposée.
3. Modèle explicatif simple : log(vitesse de perte de SoH) ~ indicateurs standardisés (ridge),
   ajusté sur les cellules du parc. Il donne, pour une cellule, le facteur multiplicatif
   de chaque cause sur sa vitesse d'usure. Corrélation, pas preuve de causalité.
4. Décomposition calendaire / cyclage sur ses propres check-ups : SoH = s0 - a·√âge - b·EFC.
La carte causes -> effets est une version simplifiée de Birkl et al. (2017), J. Power Sources 341.
"""
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import lsq_linear
from sklearn.linear_model import RidgeCV

T_HOT, T_COLD, SOC_LOW = 30.0, 20.0, 0.30     # bornes de la zone de confort observée (exploration D)

CAUSES = {
    "time":   "Temps (vieillissement calendaire)",
    "hot":    "Haute température",
    "high_soc": "SoC élevé",
    "low_soc": "SoC bas",
    "current": "Courant élevé",
    "cold":   "Basse température",
    "cycles": "Cycles (débit d'énergie)",
}
INDICATOR_LABEL = {
    "time": "jours par EFC", "hot": "°C au-dessus de 30 °C (moyenne)",
    "high_soc": "part du temps à SoC élevé", "low_soc": "écart moyen sous 30 % de SoC",
    "current": "courant efficace moyen (A)", "cold": "°C sous 20 °C (moyenne)",
    "cycles": "EFC par jour",
}
MODES = {
    "sei": "Croissance de la SEI", "electrolyte": "Décomposition de l'électrolyte",
    "sei_dec": "Décomposition de la SEI", "binder": "Décomposition du liant",
    "tm": "Dissolution des métaux de transition", "exfol": "Exfoliation du graphite",
    "disorder": "Désordre structurel", "collector": "Dissolution du collecteur",
    "plating": "Dépôt de lithium (Li plating)", "contact": "Perte de contact électrique",
    "cracking": "Fissuration des particules",
}
MECHS = {
    "lli": "Perte de lithium cyclable (LLI)", "lam_a": "Perte de matière active anode",
    "lam_c": "Perte de matière active cathode", "kin": "Cinétique réduite",
    "res": "Résistance électrique accrue",
}
EFFECTS = {"cap": "Perte de capacité (mesurée : SoH)", "rise": "Hausse de résistance (non mesurée ici)"}

# Liens relevés sur la figure de référence fournie par l'équipe (d'après Birkl et al., 2017).
# Certains traits se croisent sur la figure : liens à faire confirmer par l'experte chimie.
CAUSE_MODE = {
    "time": ["sei"],
    "hot": ["sei", "electrolyte", "sei_dec", "binder", "tm"],
    "high_soc": ["electrolyte", "sei_dec", "binder", "tm", "exfol", "plating"],
    "low_soc": ["collector", "contact"],
    "current": ["sei", "sei_dec", "exfol", "disorder", "contact", "cracking"],
    "cold": ["plating"],
    "cycles": ["sei", "disorder"],
}
MODE_MECH = {
    "sei": ["lli", "kin"], "electrolyte": ["lli"], "sei_dec": ["lli"],
    "binder": ["lam_c", "kin", "res"], "tm": ["lam_c", "kin"], "exfol": ["lam_a", "kin"],
    "disorder": ["lam_c", "kin", "res"], "collector": ["lam_c", "kin", "res"], "plating": ["lli", "lam_a", "res"],
    "contact": ["lam_a", "lam_c", "res"], "cracking": ["lam_a", "lam_c", "kin", "res"],
}
MECH_EFFECT = {"lli": ["cap"], "lam_a": ["cap", "rise"], "lam_c": ["cap"], "kin": ["rise"], "res": ["rise"]}

ADVICE = {
    "time": "Vieillissement calendaire dominant : stationner et stocker la batterie à SoC modéré (≈ 50 %) et au frais ; recharger juste avant le vol plutôt qu'à l'arrivée.",
    "hot": "Exposition à la chaleur (croissance de la SEI, loi d'Arrhenius) : stationnement à l'ombre ou hangar, ventilation de la baie batterie, éviter de recharger une batterie chaude.",
    "high_soc": "Temps prolongé à charge élevée : abaisser la consigne de charge au sol (ex. 80-90 %), ne compléter qu'avant le départ.",
    "low_soc": "Décharges profondes : relever le seuil de décharge minimal, recharger plus tôt après atterrissage.",
    "current": "Pointes de courant : lisser les appels de puissance des systèmes de bord, limiter la charge rapide.",
    "cold": "Charge à froid (dépôt de lithium) : préchauffer la batterie avant charge, réduire le courant de charge sous 10 °C.",
    "cycles": "Usage intensif : réduire la profondeur des cycles, répartir la charge entre batteries de la flotte (rotation).",
}


# ----------------------------------------------------------------------------------
def indicators(h: pd.DataFrame) -> dict:
    """Indicateurs d'exposition calculés uniquement sur l'historique fourni (causal)."""
    w = h["duration_hours"].clip(lower=0).to_numpy(float)
    w = w if w.sum() > 0 else np.ones(len(h))
    wm = lambda x: float(np.average(np.asarray(x, float), weights=w))
    age = max(float(h["age_days"].iloc[-1]), 1e-6)
    efc = max(float(h["EFC"].iloc[-1]), 1e-6)
    hours = age * 24
    t = h["t_mean"].to_numpy(float)
    return {
        "time": age / efc,
        "hot": wm(np.clip(t - T_HOT, 0, None)),
        "high_soc": float(h["high_soc_hours_cumulative"].iloc[-1]) / hours,
        "low_soc": wm(np.clip(SOC_LOW - h["soc_mean"].to_numpy(float), 0, None)),
        "current": wm(h["i_rms"]),
        "cold": wm(np.clip(T_COLD - t, 0, None)),
        "cycles": efc / age,
    }


def _cu_with_age(h: pd.DataFrame) -> pd.DataFrame:
    cu = h.dropna(subset=["EFC_last_cu", "soh_last_cu"]).drop_duplicates("EFC_last_cu")
    efc_rows = h["EFC"].to_numpy(float)
    ages = [float(h["age_days"].iloc[int(np.argmin(np.abs(efc_rows - e)))]) for e in cu["EFC_last_cu"].to_numpy(float)]
    return cu.assign(age_cu=ages)


def cu_rate_days(h: pd.DataFrame) -> float:
    """Pente de perte de SoH entre check-ups en fonction du temps (points / 100 jours), NaN si < 3 CU."""
    cu = _cu_with_age(h)
    if len(cu) < 3 or np.ptp(cu["age_cu"].to_numpy(float)) < 1:
        return np.nan
    slope = np.polyfit(cu["age_cu"].to_numpy(float), cu["soh_last_cu"].to_numpy(float), 1)[0]
    return float(-slope * 100)


def cu_rate(h: pd.DataFrame) -> float:
    """Pente de perte de SoH entre check-ups (points / 100 EFC), NaN si < 3 CU."""
    cu = h.dropna(subset=["EFC_last_cu", "soh_last_cu"]).drop_duplicates("EFC_last_cu")
    if len(cu) < 3:
        return np.nan
    slope = np.polyfit(cu["EFC_last_cu"].to_numpy(float), cu["soh_last_cu"].to_numpy(float), 1)[0]
    return float(-slope * 100)


@st.cache_data(show_spinner="Profil de référence du parc…")
def fleet_reference(_df: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for cell, g in _df.groupby("cell_id", sort=False):
        d = indicators(g)
        d["cell_id"] = cell
        d["rate"] = cu_rate(g)
        d["rate_days"] = cu_rate_days(g)
        w = g["duration_hours"].clip(lower=0).to_numpy(float)
        w = w if w.sum() > 0 else np.ones(len(g))
        d["t_avg"] = float(np.average(g["t_mean"].to_numpy(float), weights=w))
        d["soc_avg"] = float(np.average(g["soc_mean"].to_numpy(float), weights=w))
        d["corpus"] = g["corpus"].iloc[0] if "corpus" in g else ""
        rows.append(d)
    return pd.DataFrame(rows).set_index("cell_id")


def scores(ind: dict, ref: pd.DataFrame) -> dict:
    out = {}
    for k, v in ind.items():
        col = ref[k].to_numpy(float)
        out[k] = 0.0 if v <= 1e-9 and k not in ("time", "current", "cycles") else float((col < v).mean() * 100)
    return out


@st.cache_resource(show_spinner=False)
def explain_model(_ref: pd.DataFrame, key: str):
    d = _ref.dropna(subset=["rate"])
    d = d[d["rate"] > 0]
    X = d[list(CAUSES)].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1
    y = np.log(d["rate"].to_numpy(float))
    m = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit((X - mu) / sd, y)
    r2 = float(m.score((X - mu) / sd, y))
    return {"coef": dict(zip(CAUSES, m.coef_)), "mu": dict(zip(CAUSES, mu)), "sd": dict(zip(CAUSES, sd)),
            "intercept": float(m.intercept_), "r2": r2, "n": len(d)}


def attribution(ind: dict, em: dict) -> pd.DataFrame:
    rows = []
    for k in CAUSES:
        z = (ind[k] - em["mu"][k]) / em["sd"][k]
        c = em["coef"][k] * z
        rows.append({"cause": CAUSES[k], "key": k, "facteur": float(np.exp(c)), "log": c})
    out = pd.DataFrame(rows).sort_values("log", ascending=False)
    out["vitesse_predite"] = float(np.exp(em["intercept"] + out["log"].sum()))
    return out


def calendar_vs_cycling(h: pd.DataFrame) -> dict | None:
    """SoH_CU = s0 - a·√âge - b·EFC (a, b >= 0) sur les check-ups de la batterie."""
    cu = h.dropna(subset=["EFC_last_cu", "soh_last_cu"]).drop_duplicates("EFC_last_cu")
    if len(cu) < 3:
        return None
    efc_rows = h["EFC"].to_numpy(float)
    ages = []
    for e in cu["EFC_last_cu"].to_numpy(float):
        ages.append(float(h["age_days"].iloc[int(np.argmin(np.abs(efc_rows - e)))]))
    A = np.column_stack([np.ones(len(cu)), -np.sqrt(np.clip(ages, 0, None)), -cu["EFC_last_cu"].to_numpy(float)])
    y = cu["soh_last_cu"].to_numpy(float)
    res = lsq_linear(A, y, bounds=([90, 0, 0], [101, np.inf, np.inf]))
    s0, a, b = res.x
    age_now, efc_now = float(h["age_days"].iloc[-1]), float(h["EFC"].iloc[-1])
    cal, cyc = a * np.sqrt(age_now), b * efc_now
    tot = cal + cyc
    return {"s0": s0, "a": a, "b": b, "calendaire": cal, "cyclage": cyc,
            "part_calendaire": cal / tot if tot > 0 else np.nan, "n_cu": len(cu)}


def sankey_links(sc: dict) -> tuple[list, list]:
    """Noeuds et liens pondérés par les scores d'exposition de la cellule."""
    nodes = ([("cause", k, CAUSES[k]) for k in CAUSES] + [("mode", k, v) for k, v in MODES.items()]
             + [("mech", k, v) for k, v in MECHS.items()] + [("effect", k, v) for k, v in EFFECTS.items()])
    pos = {(t, k): i for i, (t, k, _) in enumerate(nodes)}
    links, mode_in, mech_in = [], {}, {}
    for c, modes in CAUSE_MODE.items():
        v = max(sc.get(c, 0.0), 0.5) / len(modes)
        for m in modes:
            links.append((pos[("cause", c)], pos[("mode", m)], v, c))
            mode_in[m] = mode_in.get(m, 0) + v
    for m, mechs in MODE_MECH.items():
        for me in mechs:
            v = mode_in.get(m, 0) / len(mechs)
            links.append((pos[("mode", m)], pos[("mech", me)], v, None))
            mech_in[me] = mech_in.get(me, 0) + v
    for me, effs in MECH_EFFECT.items():
        for e in effs:
            links.append((pos[("mech", me)], pos[("effect", e)], mech_in.get(me, 0) / len(effs), None))
    return nodes, links


T_BINS = [-np.inf, 10, 20, 30, 40, np.inf]
T_LABELS = ["< 10 °C", "10-20 °C", "20-30 °C", "30-40 °C", "≥ 40 °C"]
SOC_BINS = [-np.inf, 0.3, 0.5, 0.7, np.inf]
SOC_LABELS = ["SoC < 30 %", "30-50 %", "50-70 %", "≥ 70 %"]


def comfort_map(ref: pd.DataFrame, metric: str = "rate") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Médiane de la vitesse d'usure par tranche de température et de SoC moyens (une valeur par cellule)."""
    d = ref.dropna(subset=[metric]).copy()
    d["T"] = pd.cut(d["t_avg"], T_BINS, labels=T_LABELS)
    d["S"] = pd.cut(d["soc_avg"], SOC_BINS, labels=SOC_LABELS)
    med = d.pivot_table(index="S", columns="T", values=metric, aggfunc="median", observed=False)
    cnt = d.pivot_table(index="S", columns="T", values=metric, aggfunc="count", observed=False)
    return med.reindex(index=SOC_LABELS, columns=T_LABELS), cnt.reindex(index=SOC_LABELS, columns=T_LABELS).fillna(0)


def bin_of(t_avg: float, soc_avg: float) -> tuple[str, str]:
    ti = int(np.clip(np.searchsorted(T_BINS[1:-1], t_avg, side="right"), 0, len(T_LABELS) - 1))
    si = int(np.clip(np.searchsorted(SOC_BINS[1:-1], soc_avg, side="right"), 0, len(SOC_LABELS) - 1))
    return T_LABELS[ti], SOC_LABELS[si]
