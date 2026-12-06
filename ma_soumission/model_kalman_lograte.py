"""Model 3: Linear-Gaussian Log-Rate & Exponent Kalman State-Space Model.

Tracks the 2D latent degradation state s_j = [ln(-dS/dE)_j, gamma_j - 1]^T
in logarithmic cycle coordinate u = ln(E) across consecutive check-up intervals
(Gebraeel et al. 2005; Saha & Goebel 2009; Yang et al. 2017; Attia et al. 2022):
    s_j = F(du_j) s_{j-1} + eta_j,   eta_j ~ N(0, Q(du_j))
    y_j = h^T s_j + v_j,             v_j ~ N(0, R_j)
Process and observation noise hyperparameters (q_x, q_g, R_0) are calibrated
by maximum marginal likelihood of the Kalman innovations on training cells.
Forecasts integrate the posterior power-law rate analytically, incorporate
operando polarization knee risk above 82% SoH, and saturate below 46% SoH.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

if __package__:
    from .physics_features import (
        OPERANDO_FEATURE_NAMES,
        extract_causal_state,
        extract_causal_state_from_arrays,
        extract_cell_arrays,
        fit_huber_ridge,
    )
    from .model_eb_power import E_REF, GAMMA_GRID_FIT, Z_90
else:
    from physics_features import (
        OPERANDO_FEATURE_NAMES,
        extract_causal_state,
        extract_causal_state_from_arrays,
        extract_cell_arrays,
        fit_huber_ridge,
    )
    from model_eb_power import E_REF, GAMMA_GRID_FIT, Z_90

S_SAT = 46.0
S_FLOOR = 32.0


def _kalman_filter_cell(
    cu_e: np.ndarray,
    cu_s: np.ndarray,
    x_ref: float,
    g_prior: float,
    qx: float,
    qg: float,
    r0_var: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Run 2x2 Huber-clipped Kalman filter across observed check-up intervals."""
    de_cu = np.maximum(np.diff(cu_e), 0.5)
    ds_cu = np.maximum(-np.diff(cu_s), 1e-4)
    u_mid = np.log(np.sqrt(np.maximum(cu_e[:-1], 0.5) * np.maximum(cu_e[1:], 1.0)))
    y_obs = np.log(ds_cu / de_cu)

    g0_init = min(g_prior, -0.20) if len(cu_e) < 3 else g_prior
    x_state = np.array([x_ref + g0_init * (u_mid[0] - np.log(E_REF)), g0_init], dtype=float)
    P = np.diag([0.55 ** 2, 0.25 ** 2])
    std_innovs = []

    for j in range(len(y_obs)):
        if j > 0:
            du = max(0.0, float(u_mid[j] - u_mid[j - 1]))
            F = np.array([[1.0, du], [0.0, 1.0]], dtype=float)
            Q = np.array([[qx * du + 0.004, 0.0], [0.0, qg * du + 0.002]], dtype=float)
            x_state = F @ x_state
            P = F @ P @ F.T + Q

        R = r0_var + 2.0 / max(de_cu[j], 5.0) + 0.03 / max(ds_cu[j], 0.3)
        s_inn = float(P[0, 0] + R)
        raw_inn = float(y_obs[j] - x_state[0])
        std_innovs.append(raw_inn / np.sqrt(s_inn))
        max_inn = 2.5 * np.sqrt(s_inn)
        inn_r = float(np.clip(raw_inn, -max_inn, max_inn))
        K = P[:, 0] / s_inn
        x_state = x_state + K * inn_r
        P = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P

    return x_state, P, u_mid, std_innovs


def _solve_cell_state(model: dict, state: dict) -> dict:
    """Compute filtered posterior state at latest CU for one cell."""
    cu_e, cu_s = state["cu_e"], state["cu_s"]
    e0, s0 = float(state["e0"]), float(state["s0"])
    m_cu = len(cu_e)

    if state["z_feat"][-1] > 0.5 and m_cu < 2:
        return {
            "fallback": True,
            "e0": e0,
            "s0": s0,
            "r_o0": float(model["r_o0"]),
            "r_e0": float(model["r_o0"]),
            "g_post": -0.35,
            "r_post_prior": float(model["r_o0"]),
            "dz_log": 0.0,
            "m_cu": m_cu,
            "P_e0": np.diag([0.55 ** 2, 0.20 ** 2]),
            "std_innovs": [],
        }

    zf = state["z_operando"]
    x_ref = float(np.clip(zf @ model["w_x"], -7.5, 0.5))
    g_prior = float(np.clip(zf @ model["w_g"], -0.55, 0.45))
    r_post_prior = float(np.exp(np.clip(zf @ model["w_post"], -7.5, 0.5)))

    if m_cu < 2:
        e_eval = max(e0, 1.0)
        g_use = min(g_prior, -0.15)
        r_e0 = float(np.exp(np.clip(x_ref + g_use * np.log(e_eval / E_REF), -7.5, 0.5)))
        return {
            "fallback": False,
            "e0": e0,
            "s0": s0,
            "r_e0": r_e0,
            "g_post": g_use,
            "r_post_prior": r_post_prior,
            "dz_log": state["dz_log"],
            "m_cu": m_cu,
            "P_e0": np.diag([0.55 ** 2, 0.20 ** 2]),
            "std_innovs": [],
        }

    x_state, P, u_mid, std_innovs = _kalman_filter_cell(
        cu_e, cu_s, x_ref, g_prior, model["qx"], model["qg"], model["R0"]
    )
    u_e0 = np.log(max(e0, 1.0))
    du_end = max(0.0, float(u_e0 - u_mid[-1]))
    F_end = np.array([[1.0, du_end], [0.0, 1.0]], dtype=float)
    x_e0_vec = F_end @ x_state
    P_e0 = F_end @ P @ F_end.T + np.array([[model["qx"] * du_end, 0.0], [0.0, model["qg"] * du_end]])

    g_post = float(np.clip(x_e0_vec[1], -0.60, 0.55 if m_cu >= 4 else -0.10))
    r_e0 = float(np.exp(np.clip(x_e0_vec[0], -7.5, 0.5)))

    return {
        "fallback": False,
        "e0": e0,
        "s0": s0,
        "r_e0": r_e0,
        "g_post": g_post,
        "r_post_prior": r_post_prior,
        "dz_log": state["dz_log"],
        "m_cu": m_cu,
        "P_e0": P_e0,
        "std_innovs": std_innovs,
    }


def _evaluate_kalman(model: dict, sol: dict, target_efc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate filtered state analytically and compute Kalman predictive std."""
    t_arr = np.maximum(np.asarray(target_efc, dtype=float), sol["e0"])
    e0, s0 = sol["e0"], sol["s0"]

    if sol.get("fallback", False):
        loss = sol["r_o0"] * E_REF * (t_arr ** 0.65 - max(e0, 0.0) ** 0.65) / (E_REF ** 0.65)
        pred = np.clip(s0 - loss, S_FLOOR, 105.0)
        return pred, np.sqrt(0.5 ** 2 + (0.60 * loss) ** 2)

    e_base = max(e0, 1.0)
    gam = sol["g_post"] + 1.0
    if abs(gam) < 1e-3:
        loss = sol["r_e0"] * e_base * np.log(np.maximum(t_arr, e_base) / e_base)
    else:
        loss = sol["r_e0"] * (t_arr ** gam - e_base ** gam) / (gam * (e_base ** (gam - 1.0)))

    s_raw = s0 - loss
    if sol["m_cu"] >= 2 and s0 > 82.0 and (sol["dz_log"] > 0.12 or (sol["m_cu"] >= 4 and sol["g_post"] > 0.05)):
        e_82 = e0 + (s0 - 82.0) / max(sol["r_e0"], 1e-4)
        extra_r = max(0.0, 0.5 * (sol["r_post_prior"] - sol["r_e0"])) * np.clip((sol["dz_log"] - 0.05) * 2.0, 0.0, 1.0)
        s_raw = s_raw - extra_r * np.maximum(0.0, t_arr - e_82)

    pred = np.where(
        s_raw > S_SAT,
        s_raw,
        S_FLOOR + (S_SAT - S_FLOOR) * np.exp(-(S_SAT - s_raw) / (S_SAT - S_FLOOR)),
    )
    pred = np.clip(pred, S_FLOOR, 105.0)

    u_e0 = np.log(e_base)
    du_tgt = np.maximum(0.0, np.log(np.maximum(t_arr, 1.0)) - u_e0)
    P_e0 = sol["P_e0"]
    var_log = (
        P_e0[0, 0]
        + du_tgt * P_e0[0, 1]
        + 0.25 * (du_tgt ** 2) * P_e0[1, 1]
        + 0.5 * model["qx"] * du_tgt
    )
    std_raw = np.sqrt(0.35 ** 2 + (loss ** 2) * np.maximum(var_log, 1e-6))
    return pred, std_raw


def fit(train_df: pd.DataFrame) -> dict:
    """Fit Huber-Ridge priors and Kalman innovation MLE hyperparameters on train_df."""
    rows_x, y_xref, y_g, y_post, r0_list, cu_seqs, cached = [], [], [], [], [], [], []

    for _, g in train_df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        g = g.reset_index(drop=True)
        arr = extract_cell_arrays(g)
        e, s = arr["efc"], g["soh_pct"].to_numpy(dtype=float)
        n = len(e)
        if n < 5 or e[-1] <= e[0]:
            continue
        r0_list.append(max(1e-4, float((s[0] - s[-1]) / max(e[-1] - e[0], 1.0))))

        best = (1e18, 0.02, 0.65)
        for gam in GAMMA_GRID_FIT:
            x = E_REF * (np.maximum(e, 0.0) ** gam - max(e[0], 0.0) ** gam) / (E_REF ** gam)
            y = s[0] - s
            r_ref = max(1e-4, float(np.dot(x, y) / max(np.dot(x, x), 1e-9)))
            mae = float(np.mean(np.abs(y - r_ref * x)))
            if mae < best[0]:
                best = (mae, r_ref, gam)

        r_at_ref = best[1] * best[2]
        m_post = s <= 82.0
        if m_post.sum() >= 5 and e[m_post][-1] > e[m_post][0] + 10.0:
            r_post = max(1e-4, float((s[m_post][0] - s[m_post][-1]) / (e[m_post][-1] - e[m_post][0])))
        else:
            r_post = r_at_ref

        for ei in ([n, min(n, 9)] if n > 9 else [n]):
            st = extract_causal_state_from_arrays(arr, ei)
            rows_x.append(st["z_operando"])
            y_xref.append(np.log(r_at_ref))
            y_g.append(best[2] - 1.0)
            y_post.append(np.log(r_post))

        st_full = extract_causal_state_from_arrays(arr, n)
        if len(st_full["cu_e"]) >= 3:
            cu_seqs.append((st_full["cu_e"], st_full["cu_s"], st_full["z_operando"]))
        cached.append((arr, s))

    X = np.vstack(rows_x)
    reg = np.array([0.0] + [4.0] * (X.shape[1] - 1), dtype=float)
    w_x, cov_x = fit_huber_ridge(X, np.asarray(y_xref), reg, delta=0.7)
    w_g, cov_g = fit_huber_ridge(X, np.asarray(y_g), reg, delta=0.25)
    w_post, cov_post = fit_huber_ridge(X, np.asarray(y_post), reg, delta=0.7)

    qx_val, qg_val, r0_val = 0.12, 0.015, 0.05
    if cu_seqs:
        def nll(theta: np.ndarray) -> float:
            qx, qg, r0_v = np.exp(theta)
            tot = 0.0
            for cu_e, cu_s, zf in cu_seqs:
                xr = float(np.clip(zf @ w_x, -7.5, 0.5))
                gp = float(np.clip(zf @ w_g, -0.55, 0.45))
                de_cu = np.maximum(np.diff(cu_e), 0.5)
                ds_cu = np.maximum(-np.diff(cu_s), 1e-4)
                um = np.log(np.sqrt(np.maximum(cu_e[:-1], 0.5) * np.maximum(cu_e[1:], 1.0)))
                yo = np.log(ds_cu / de_cu)
                xs = np.array([xr + gp * (um[0] - np.log(E_REF)), gp], dtype=float)
                P = np.diag([0.55 ** 2, 0.25 ** 2])
                for j in range(len(yo)):
                    if j > 0:
                        du = max(0.0, float(um[j] - um[j - 1]))
                        F = np.array([[1.0, du], [0.0, 1.0]])
                        xs = F @ xs
                        P = F @ P @ F.T + np.array([[qx * du + 0.004, 0.0], [0.0, qg * du + 0.002]])
                    s_inn = float(P[0, 0] + r0_v + 2.0 / max(de_cu[j], 5.0) + 0.03 / max(ds_cu[j], 0.3))
                    inn = float(yo[j] - xs[0])
                    tot += 0.5 * (np.log(s_inn) + (inn ** 2) / s_inn)
                    K = P[:, 0] / s_inn
                    xs = xs + K * inn
                    P = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P
            return tot

        opt = minimize(
            nll,
            np.log([0.10, 0.02, 0.05]),
            bounds=[(-4.0, -1.4), (-6.0, -1.0), (-5.0, -1.5)],
            method="L-BFGS-B",
        )
        qx_val, qg_val, r0_val = (float(v) for v in np.exp(opt.x))

    model = {
        "w_x": w_x,
        "w_g": w_g,
        "w_post": w_post,
        "cov_priors": (cov_x, cov_g, cov_post),
        "feature_names": OPERANDO_FEATURE_NAMES,
        "r_o0": float(np.median(r0_list)) if r0_list else 0.025,
        "qx": qx_val,
        "qg": qg_val,
        "R0": r0_val,
        "pi_scale": 1.0,
    }

    cell_qs = []
    for arr, truth in cached:
        efc = arr["efc"]
        if len(efc) < 16:
            continue
        ratios = []
        origins = np.linspace(0, len(efc) - 9, min(10, max(1, len(efc) // 8)), dtype=int)
        for o in origins:
            tgt = np.arange(o + 8, len(efc), 8)
            tgt = tgt[efc[tgt] > efc[o]]
            if not tgt.size:
                continue
            st = extract_causal_state_from_arrays(arr, int(o) + 1)
            sol = _solve_cell_state(model, st)
            pred, std_raw = _evaluate_kalman(model, sol, efc[tgt])
            ratios.extend((np.abs(truth[tgt] - pred) / std_raw).tolist())
        if ratios:
            cell_qs.append(float(np.quantile(ratios, 0.90)))
    if len(cell_qs) >= 5:
        model["pi_scale"] = float(np.clip(np.median(cell_qs) / Z_90 * 1.15, 0.8, 2.5))
    return model


def predict(model: dict, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    """Predict future SoH (%) at target_efc from causal history_df."""
    state = extract_causal_state(history_df)
    sol = _solve_cell_state(model, state)
    pred, _ = _evaluate_kalman(model, sol, np.asarray(target_efc, dtype=float))
    return pred


def predict_from_arrays(
    model: dict, arrays: dict[str, np.ndarray], end_idx: int, target_efc, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast equivalent of predict_interval using pre-extracted cell prefix arrays."""
    from scipy.stats import norm

    state = extract_causal_state_from_arrays(arrays, end_idx)
    sol = _solve_cell_state(model, state)
    pred, std_raw = _evaluate_kalman(model, sol, np.asarray(target_efc, dtype=float))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * model.get("pi_scale", 1.0) * std_raw
    return pred, np.clip(pred - half, 0.0, 105.0), np.clip(pred + half, 0.0, 105.0)


def predict_interval(
    model: dict, history_df: pd.DataFrame, target_efc, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_pred, lower, upper) for nominal (1 - alpha) prediction interval."""
    from scipy.stats import norm

    state = extract_causal_state(history_df)
    sol = _solve_cell_state(model, state)
    pred, std_raw = _evaluate_kalman(model, sol, np.asarray(target_efc, dtype=float))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * model.get("pi_scale", 1.0) * std_raw
    return pred, np.clip(pred - half, 0.0, 105.0), np.clip(pred + half, 0.0, 105.0)


def explain_prediction(model: dict, history_df: pd.DataFrame, target_efc) -> dict:
    """Return filtered Kalman state, covariance matrix, standardized innovations, and predictions."""
    state = extract_causal_state(history_df)
    sol = _solve_cell_state(model, state)
    pred, std_raw = _evaluate_kalman(model, sol, np.asarray(target_efc, dtype=float))
    return {
        **sol,
        "c_nom": state["c_nom"],
        "T_c": state["T_c"],
        "c_rate": state["c_rate"],
        "soc": state["soc"],
        "pred": pred,
        "std": model.get("pi_scale", 1.0) * std_raw,
    }
