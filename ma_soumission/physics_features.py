"""Causal electrochemical feature extraction and robust prior estimation.

Implements domain-invariant physical transformations grounded in lithium-ion
degradation theory (Ploehn et al. 2004; Schmalstieg et al. 2014; Waldmann et al.
2014; Yang et al. 2017; Attia et al. 2022; Luh & Blank 2024):
    - Faraday nominal capacity inference for dimensionless C-rate invariance.
    - Causal check-up vs. active cycling regime separation.
    - Stationary operational cadence projection for future calendar age.
    - OCV-corrected operando polarization proxy and thermal Joule-rise shifts.
    - Arrhenius-Tafel-Plating physical covariate vector and Huber-Ridge IRLS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

T_REF_K = 298.15
KAPPA_OCV_V = 0.75

FEATURE_NAMES = (
    "intercept",
    "arrh_hot",
    "arrh_cold",
    "cold_x_crate",
    "log_crate",
    "log_soc_std",
    "soc_mean",
    "soc_excess",
    "log_nu",
    "rest_fraction",
    "frac_cold_hours",
    "frac_hot_hours",
    "frac_hsoc_hours",
    "frac_hc_hours",
    "is_single_row",
)

OPERANDO_FEATURE_NAMES = FEATURE_NAMES + ("dz_log", "delta_trise")


_RAW_COLS = [
    "EFC", "age_days", "delta_EFC", "charge_Ah", "discharge_Ah",
    "v_std", "i_std", "i_rms", "t_mean", "t_min", "t_max",
    "soc_mean", "soc_std", "rest_fraction", "EFC_last_cu", "soh_last_cu",
    "hot_hours_cumulative", "cold_hours_cumulative",
    "high_soc_hours_cumulative", "high_c_rate_hours_cumulative",
]


def extract_cell_arrays(cell_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a chronologically sorted cell DataFrame into cached float arrays."""
    m = cell_df[_RAW_COLS].to_numpy(dtype=float)
    return {
        "efc": m[:, 0],
        "age": m[:, 1],
        "de": m[:, 2],
        "q_sum": m[:, 3] + m[:, 4],
        "v_std": m[:, 5],
        "i_std": m[:, 6],
        "i_rms": m[:, 7],
        "t_mean": m[:, 8],
        "t_min": m[:, 9],
        "t_max": m[:, 10],
        "soc_mean": m[:, 11],
        "soc_std": m[:, 12],
        "rest": m[:, 13],
        "efc_cu": m[:, 14],
        "soh_cu": m[:, 15],
        "hot_h": m[:, 16],
        "cold_h": m[:, 17],
        "hsoc_h": m[:, 18],
        "hc_h": m[:, 19],
    }


def extract_causal_state_from_arrays(d: dict[str, np.ndarray], end_idx: int) -> dict:
    """Compute causal physical state and stress vector from prefix arrays [:end_idx]."""
    efc = d["efc"][:end_idx]
    age = d["age"][:end_idx]
    de = d["de"][:end_idx]
    q_sum = d["q_sum"][:end_idx]

    ok_cn = (de > 0.5) & np.isfinite(q_sum) & np.isfinite(de)
    c_nom = float(np.median(q_sum[ok_cn] / (2.0 * de[ok_cn]))) if ok_cn.any() else 3.0
    c_nom = float(np.clip(c_nom, 0.5, 20.0))

    efc_cu = d["efc_cu"][:end_idx]
    soh_cu = d["soh_cu"][:end_idx]
    valid_cu = np.isfinite(efc_cu) & np.isfinite(soh_cu)

    if valid_cu.any():
        v_idx = np.flatnonzero(valid_cu)
        ev = efc_cu[v_idx]
        sv = soh_cu[v_idx]
        tv = age[v_idx]
        chg = np.empty(len(v_idx), dtype=bool)
        chg[0] = True
        chg[1:] = ev[1:] != ev[:-1]
        cu_e = ev[chg]
        cu_s = sv[chg]
        cu_t = tv[chg]
        e0, s0, t0 = float(cu_e[-1]), float(cu_s[-1]), float(cu_t[-1])
    else:
        cu_e = np.empty(0, dtype=float)
        cu_s = np.empty(0, dtype=float)
        cu_t = np.empty(0, dtype=float)
        e0, s0, t0 = 0.0, 100.0, 0.0

    if end_idx == 1:
        cyc = np.ones(1, dtype=bool)
    else:
        jumps = np.empty(end_idx, dtype=bool)
        jumps[0] = True
        jumps[1:] = (efc_cu[1:] != efc_cu[:-1]) & valid_cu[1:]
        cyc = (~jumps) & (de > 0.1)
        if cyc.sum() < 2:
            cyc = np.ones(end_idx, dtype=bool)
            cyc[0] = False

    t_c = float(np.median(d["t_mean"][:end_idx][cyc]))
    t_k = max(240.0, t_c + 273.15)
    c_rate = float(np.median((d["i_rms"][:end_idx] / c_nom)[cyc]))
    soc = float(np.median(d["soc_mean"][:end_idx][cyc]))
    soc_std = float(np.median(d["soc_std"][:end_idx][cyc]))
    rest = float(np.median(d["rest"][:end_idx][cyc]))

    if end_idx >= 8 and efc[-1] > efc[0] + 2.0:
        w0 = max(0, end_idx - max(32, end_idx // 2))
        nu = float(np.clip((age[-1] - age[w0]) / max(efc[-1] - efc[w0], 1e-3), 0.01, 20.0))
    else:
        nu = float(np.clip(age[-1] / max(efc[-1], 0.5), 0.01, 20.0))

    v_s = d["v_std"][:end_idx][cyc]
    i_s = (d["i_std"][:end_idx] / c_nom)[cyc]
    s_s = d["soc_std"][:end_idx][cyc]
    tr = (d["t_max"][:end_idx] - d["t_min"][:end_idx])[cyc]
    z_vec = np.sqrt(np.maximum(1e-5, v_s**2 - (KAPPA_OCV_V * s_s) ** 2)) / np.maximum(i_s, 0.05)

    if len(z_vec) >= 20:
        k0 = min(15, len(z_vec) // 3)
        z_init = max(float(np.median(z_vec[:k0])), 1e-4)
        z_recent = float(np.median(z_vec[-k0:]))
        dz_log = float(np.clip(np.log(z_recent / z_init), -1.5, 2.5))
        dtrise = float(np.clip(np.median(tr[-k0:]) - np.median(tr[:k0]), -5.0, 15.0))
    else:
        dz_log, dtrise = 0.0, 0.0

    tot_h = max(float(age[-1]) * 24.0, 1.0)
    arrh_hot = max(0.0, 1000.0 / T_REF_K - 1000.0 / t_k)
    arrh_cold = max(0.0, 1000.0 / t_k - 1000.0 / T_REF_K)

    z_feat = np.array(
        [
            1.0,
            arrh_hot,
            arrh_cold,
            arrh_cold * c_rate,
            np.log(max(c_rate, 0.05)),
            np.log(max(soc_std, 0.02)),
            soc,
            max(0.0, soc - 0.55),
            np.log(max(nu, 0.02)),
            rest,
            float(np.clip(d["cold_h"][end_idx - 1] / tot_h, 0.0, 1.0)),
            float(np.clip(d["hot_h"][end_idx - 1] / tot_h, 0.0, 1.0)),
            float(np.clip(d["hsoc_h"][end_idx - 1] / tot_h, 0.0, 1.0)),
            float(np.clip(d["hc_h"][end_idx - 1] / tot_h, 0.0, 1.0)),
            1.0 if end_idx == 1 else 0.0,
        ],
        dtype=float,
    )
    z_operando = np.append(z_feat, [dz_log, dtrise])

    return {
        "c_nom": c_nom,
        "cu_e": cu_e,
        "cu_s": cu_s,
        "cu_t": cu_t,
        "e0": e0,
        "s0": s0,
        "t0": t0,
        "efc_cur": float(efc[-1]),
        "age_cur": float(age[-1]),
        "nu": nu,
        "T_c": t_c,
        "c_rate": c_rate,
        "soc": soc,
        "soc_std": soc_std,
        "rest": rest,
        "dz_log": dz_log,
        "dtrise": dtrise,
        "z_feat": z_feat,
        "z_operando": z_operando,
    }


def extract_causal_state(history_df: pd.DataFrame) -> dict:
    """Compute causal physical state directly from a chronologically ordered history_df."""
    arrays = extract_cell_arrays(history_df)
    return extract_causal_state_from_arrays(arrays, len(history_df))


def fit_huber_ridge(
    X: np.ndarray,
    y: np.ndarray,
    reg_diag: np.ndarray,
    delta: float = 0.7,
    n_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Huber-loss Ridge regression via IRLS and return (weights, sandwich_cov)."""
    pen = np.diag(reg_diag)
    w = np.linalg.solve(X.T @ X + pen, X.T @ y)
    wt = np.ones(len(y), dtype=float)
    for _ in range(n_iter):
        r = y - X @ w
        abs_r = np.abs(r)
        wt = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        Xw = X * wt[:, None]
        w = np.linalg.solve(Xw.T @ X + pen, Xw.T @ y)

    r = y - X @ w
    Xw = X * wt[:, None]
    bread = np.linalg.inv(Xw.T @ X + pen)
    meat = (X * ((wt * r) ** 2)[:, None]).T @ X
    cov = bread @ meat @ bread
    return w, cov
