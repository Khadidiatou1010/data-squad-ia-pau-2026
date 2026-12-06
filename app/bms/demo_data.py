"""Données SYNTHÉTIQUES au schéma de train.parquet (aucune donnée Daher).

Servent uniquement à développer et tester l'interface sans les vraies données
(confidentielles). L'interface affiche un bandeau « données synthétiques » quand
elles sont utilisées. Forme physique simplifiée :
SoH = 100 - a·√âge - b·EFC - cassure, avec a qui croît avec la chaleur et le SoC
(croissance de la SEI) et b qui croît au froid et à fort courant (dépôt de lithium).
"""
import numpy as np
import pandas as pd

FEATURES = [
    "EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min",
    "t_max", "t_delta", "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah",
    "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
    "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
    "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu", "EFC_last_cu",
]


def make_demo_train(n_cells=(20, 4, 6), seed=2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    domains = ["domain_" + rng.bytes(8).hex() for _ in n_cells]
    frames = []
    for dom, k_cells in zip(domains, n_cells):
        for _ in range(k_cells):
            frames.append(_one_cell(rng, dom))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def _one_cell(rng, domain_id):
    cell_id = "cell_" + rng.bytes(8).hex()
    T = float(rng.choice([2, 10, 25, 25, 40, 50]))
    soc = float(rng.uniform(0.2, 0.85))
    efc_per_day = float(rng.uniform(1.0, 9.0))
    current = float(rng.uniform(0.7, 3.0))                      # A efficaces
    n = int(rng.integers(150, 1400))

    # Vitesses : SEI (calendaire) accélérée par chaleur et SoC ; cyclage par froid et courant
    a = 0.55 * np.exp(0.045 * (T - 25)) * (0.6 + 1.2 * soc) * rng.uniform(0.7, 1.3)
    b = 0.010 * (1 + 2.5 * max(0, 15 - T) / 15) * (0.8 + 0.25 * current) * rng.uniform(0.7, 1.3)
    knee = rng.uniform(500, 2500)
    c = rng.uniform(0, 4e-5)

    d_efc = np.where(rng.random(n) < 0.02, rng.uniform(0.3, 0.9, n), 1.0)
    efc = np.cumsum(d_efc) + rng.uniform(0.5, 1.5)
    d_age = d_efc / efc_per_day * rng.uniform(0.8, 1.2, n)
    age = np.cumsum(d_age) + 0.5
    soh = 98.5 - a * np.sqrt(age) - b * efc - c * np.clip(efc - knee, 0, None) ** 2
    soh = np.clip(soh, 30, 100)

    # Check-ups environ tous les 70 EFC
    cu_rows = np.unique(np.r_[0 if rng.random() < 0.8 else 4,
                              np.arange(int(rng.integers(55, 85)), n, int(rng.integers(55, 85)))])
    cu_rows = cu_rows[cu_rows < n]
    last_cu = np.full(n, -1)
    last_cu[cu_rows] = cu_rows
    last_cu = np.maximum.accumulate(last_cu)
    has_cu = last_cu >= 0
    noise_cu = rng.normal(0, 0.15, n)
    soh_last_cu = np.where(has_cu, soh[np.clip(last_cu, 0, None)] + noise_cu[np.clip(last_cu, 0, None)], np.nan)
    efc_last_cu = np.where(has_cu, efc[np.clip(last_cu, 0, None)], np.nan)

    t_mean = T + 2.0 + rng.normal(0, 1.0, n)
    t_delta = rng.uniform(1, 6, n)
    soc_mean = np.clip(soc + rng.normal(0, 0.03, n), 0.02, 0.98)
    duration_h = d_age * 24
    dur = pd.Series(duration_h)
    df = pd.DataFrame({
        "cell_id": cell_id, "domain_id": domain_id,
        "point_index": np.arange(n) + np.cumsum(rng.random(n) < 0.01),
        "soh_pct": soh,
        "EFC": efc, "age_days": age.astype("float32"),
        "v_mean": (3.35 + 0.75 * soc_mean + rng.normal(0, 0.02, n)).astype("float32"),
        "v_std": rng.uniform(0.15, 0.4, n).astype("float32"),
        "i_mean": rng.normal(0, 0.1, n).astype("float32"),
        "i_std": (current + rng.normal(0, 0.1, n)).astype("float32"),
        "i_rms": (current + rng.normal(0, 0.1, n)).astype("float32"),
        "t_mean": t_mean.astype("float32"),
        "t_min": (t_mean - t_delta / 2).astype("float32"),
        "t_max": (t_mean + t_delta / 2).astype("float32"),
        "t_delta": t_delta.astype("float32"),
        "soc_mean": soc_mean.astype("float32"),
        "soc_std": rng.uniform(0.05, 0.2, n).astype("float32"),
        "soc_delta": rng.normal(0, 0.05, n).astype("float32"),
        "rest_fraction": rng.uniform(0.02, 0.3, n).astype("float32"),
        "charge_Ah": (d_efc * 30 + rng.normal(0, 0.3, n)).astype("float32"),
        "discharge_Ah": (d_efc * 30 + rng.normal(0, 0.3, n)).astype("float32"),
        "max_rest_hours": rng.uniform(0, 2, n).astype("float32"),
        "duration_hours": duration_h.astype("float32"),
        "delta_EFC": d_efc,
        "high_soc_hours_cumulative": (dur * float(soc > 0.7) * 0.6 + dur * 0.05).cumsum().astype("float32"),
        "hot_hours_cumulative": (dur * float(T >= 40)).cumsum().astype("float32"),
        "cold_hours_cumulative": (dur * float(T <= 5)).cumsum().astype("float32"),
        "high_c_rate_hours_cumulative": (dur * float(current > 2.2) * 0.3).cumsum().astype("float32"),
        "has_cu": has_cu,
        "soh_last_cu": soh_last_cu.astype("float32"),
        "EFC_last_cu": efc_last_cu,
    })
    return df
