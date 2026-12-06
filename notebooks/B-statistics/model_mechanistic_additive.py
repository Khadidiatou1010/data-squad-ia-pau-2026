"""Model 2: Mechanistic Additive Calendar-Cyclic-Knee Conjugate Bayesian Model.

Decomposes capacity loss into three electrochemical mechanisms (Ploehn et al.
2004; Schmalstieg et al. 2014; Laresgoiti et al. 2015; Attia et al. 2022):
    S(E) = S_0 - theta_1 * (sqrt(t_hat(E)) - sqrt(t_0))
               - theta_2 * (E - E_0)
               - theta_3 * (psi_soft(E - E_k) - psi_soft(E_0 - E_k))
where theta >= 0 is estimated in closed form via Conjugate Normal-Normal
Ridge-MAP toward Huber-Ridge electrochemical priors, with smooth deep-depletion
saturation below 46% SoH toward 32%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

if __package__:
    from .physics_features import (
        OPERANDO_FEATURE_NAMES,
        extract_causal_state,
        extract_causal_state_from_arrays,
        extract_cell_arrays,
        fit_huber_ridge,
    )
    from .model_eb_power import E_REF, Z_90
else:
    from physics_features import (
        OPERANDO_FEATURE_NAMES,
        extract_causal_state,
        extract_causal_state_from_arrays,
        extract_cell_arrays,
        fit_huber_ridge,
    )
    from model_eb_power import E_REF, Z_90

W_KNEE = 120.0
S_SAT = 46.0
S_FLOOR = 32.0
THETA_FLOORS = np.array([0.05, 0.002, 0.002], dtype=float)


def _softplus(u: np.ndarray | float) -> np.ndarray | float:
    return W_KNEE * np.log1p(np.exp(np.clip(np.asarray(u, dtype=float) / W_KNEE, -20.0, 20.0)))


def _solve_cell_map(model: dict, state: dict) -> dict:
    """Compute closed-form Conjugate Bayesian Ridge-MAP estimate and covariance."""
    cu_e, cu_s, cu_t = state["cu_e"], state["cu_s"], state["cu_t"]
    e0, s0, t0 = float(state["e0"]), float(state["s0"]), float(state["t0"])
    e_cur, t_cur, nu = state["efc_cur"], state["age_cur"], state["nu"]
    m_cu = len(cu_e)

    if state["z_feat"][-1] > 0.5 and m_cu < 2:
        return {
            "fallback": True,
            "e0": e0,
            "s0": s0,
            "t0": t0,
            "e_cur": e_cur,
            "t_cur": t_cur,
            "nu": nu,
            "r_o0": float(model["r_o0"]),
            "theta": np.array([0.0, float(model["r_o0"]), 0.0]),
            "mu_theta": np.array([0.0, float(model["r_o0"]), 0.0]),
            "e_k": e0 + 500.0,
            "df_eff": 0.0,
            "cov_post": np.eye(3) * 0.1,
            "use_3basis": False,
        }

    zf = state["z_operando"]
    mu_th = np.array(
        [
            max(0.01, float(np.exp(np.clip(zf @ model["w1"], -6.0, 2.0)) - THETA_FLOORS[0])),
            max(0.0005, float(np.exp(np.clip(zf @ model["w2"], -8.0, 0.5)) - THETA_FLOORS[1])),
            max(0.0005, float(np.exp(np.clip(zf @ model["w3"], -8.0, 0.5)) - THETA_FLOORS[2])),
        ],
        dtype=float,
    )

    sig2 = 0.09
    if m_cu >= 2:
        phi2 = np.column_stack(
            [
                np.sqrt(np.maximum(cu_t[:-1], 0.0)) - np.sqrt(max(t0, 0.0)),
                cu_e[:-1] - e0,
            ]
        )
        y = s0 - cu_s[:-1]  # negative values since cu_s[:-1] >= s0
        w_rec = np.exp(-(e0 - cu_e[:-1]) / 450.0)
        W = np.diag(w_rec)
        sd2 = np.maximum(0.8 * mu_th[:2], np.array([0.25, 0.01]))
        lam2 = np.diag(1.0 / (sd2 ** 2))
        info2 = (phi2.T @ W @ phi2) / sig2
        cov2 = np.linalg.inv(info2 + lam2)
        th2 = np.maximum(cov2 @ ((phi2.T @ W @ y) / sig2 + lam2 @ mu_th[:2]), 0.0)
        r_cur = float(th2[0] * nu / (2.0 * np.sqrt(max(t0, 0.5))) + th2[1])
    else:
        th2 = mu_th[:2].copy()
        sd2 = np.maximum(0.8 * mu_th[:2], np.array([0.25, 0.01]))
        cov2 = np.diag(sd2 ** 2)
        info2 = np.zeros((2, 2))
        r_cur = float(mu_th[0] * nu / (2.0 * np.sqrt(max(t0, 0.5))) + mu_th[1])

    e_k = e0 + max(0.0, s0 - 82.0) / max(r_cur, 1e-3) if s0 > 82.0 else e0 - 60.0
    use_3basis = (m_cu >= 3) and not (s0 > 84.0 and state["dz_log"] < 0.12)

    if not use_3basis:
        th = np.array([th2[0], th2[1], 0.0], dtype=float)
        cov_full = np.zeros((3, 3), dtype=float)
        cov_full[:2, :2] = cov2
        df_eff = float(np.trace(cov2 @ info2)) if m_cu >= 2 else 0.0
    else:
        phi3 = np.column_stack([phi2, _softplus(cu_e[:-1] - e_k) - _softplus(e0 - e_k)])
        sd3 = 0.03 if s0 < 84.0 else max(0.5 * mu_th[2], 0.005)
        prior_sd = np.maximum(0.8 * mu_th, np.array([0.25, 0.01, sd3]))
        lam3 = np.diag(1.0 / (prior_sd ** 2))
        info3 = (phi3.T @ W @ phi3) / sig2
        cov_full = np.linalg.inv(info3 + lam3)
        th = np.maximum(cov_full @ ((phi3.T @ W @ y) / sig2 + lam3 @ mu_th), 0.0)
        df_eff = float(np.trace(cov_full @ info3))

    return {
        "fallback": False,
        "e0": e0,
        "s0": s0,
        "t0": t0,
        "e_cur": e_cur,
        "t_cur": t_cur,
        "nu": nu,
        "theta": th,
        "mu_theta": mu_th,
        "e_k": float(e_k),
        "df_eff": df_eff,
        "cov_post": cov_full,
        "use_3basis": use_3basis,
    }


def _evaluate_map(sol: dict, target_efc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate point prediction and analytical conjugate posterior predictive std."""
    t_arr = np.asarray(target_efc, dtype=float)
    e0, s0, t0 = sol["e0"], sol["s0"], sol["t0"]

    if sol.get("fallback", False):
        t_pos = np.maximum(t_arr, 0.0)
        loss = sol["r_o0"] * E_REF * (t_pos ** 0.65 - max(e0, 0.0) ** 0.65) / (E_REF ** 0.65)
        pred = np.clip(s0 - loss, S_FLOOR, 105.0)
        std_raw = np.sqrt(0.5 ** 2 + (0.55 * loss) ** 2)
        return pred, std_raw

    t_hat = np.maximum(0.0, sol["t_cur"] + sol["nu"] * (t_arr - sol["e_cur"]))
    d_phi = np.column_stack(
        [
            np.sqrt(t_hat) - np.sqrt(max(t0, 0.0)),
            t_arr - e0,
            _softplus(t_arr - sol["e_k"]) - _softplus(e0 - sol["e_k"]),
        ]
    )
    raw = s0 - d_phi @ sol["theta"]
    pred = np.where(
        raw > S_SAT,
        raw,
        S_FLOOR + (S_SAT - S_FLOOR) * np.exp(-(S_SAT - raw) / (S_SAT - S_FLOOR)),
    )
    pred = np.clip(pred, S_FLOOR, 105.0)

    epi_var = np.einsum("ij,jk,ik->i", d_phi, sol["cov_post"], d_phi)
    dE = np.maximum(t_arr - e0, 0.0)
    var_raw = (0.35 ** 2) + epi_var + (0.008 * dE) ** 2
    return pred, np.sqrt(np.maximum(var_raw, 1e-6))


def fit(train_df: pd.DataFrame) -> dict:
    """Extract NNLS mechanism decompositions and fit Huber-Ridge priors on train_df."""
    rows_x, t1_list, t2_list, t3_list, r0_list = [], [], [], [], []
    cached = []

    for _, g in train_df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        g = g.reset_index(drop=True)
        arr = extract_cell_arrays(g)
        e, t, s = arr["efc"], arr["age"], g["soh_pct"].to_numpy(dtype=float)
        n = len(e)
        if n < 5 or e[-1] <= e[0]:
            continue
        r0_list.append(max(1e-4, float((s[0] - s[-1]) / max(e[-1] - e[0], 1.0))))

        idx82 = np.where(s <= 82.0)[0]
        e_k = float(e[idx82[0]]) if len(idx82) else float(0.9 * e[-1])
        phi = np.column_stack(
            [
                np.sqrt(np.maximum(t, 0.0)) - np.sqrt(max(t[0], 0.0)),
                e - e[0],
                _softplus(e - e_k) - _softplus(e[0] - e_k),
            ]
        )
        th, _ = nnls(phi, s[0] - s)

        for ei in ([n, min(n, 9), 1] if n > 9 else [n, 1]):
            st = extract_causal_state_from_arrays(arr, ei)
            rows_x.append(st["z_operando"])
            t1_list.append(th[0])
            t2_list.append(th[1])
            t3_list.append(th[2])
        cached.append((arr, s))

    X = np.vstack(rows_x)
    reg = np.array([0.0] + [3.0] * (X.shape[1] - 1), dtype=float)
    w1, cov1 = fit_huber_ridge(X, np.log(np.asarray(t1_list) + THETA_FLOORS[0]), reg, delta=0.8)
    w2, cov2 = fit_huber_ridge(X, np.log(np.asarray(t2_list) + THETA_FLOORS[1]), reg, delta=0.8)
    w3, cov3 = fit_huber_ridge(X, np.log(np.asarray(t3_list) + THETA_FLOORS[2]), reg, delta=0.8)

    model = {
        "w1": w1,
        "w2": w2,
        "w3": w3,
        "cov_priors": (cov1, cov2, cov3),
        "feature_names": OPERANDO_FEATURE_NAMES,
        "r_o0": float(np.median(r0_list)) if r0_list else 0.025,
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
            sol = _solve_cell_map(model, st)
            pred, std_raw = _evaluate_map(sol, efc[tgt])
            ratios.extend((np.abs(truth[tgt] - pred) / std_raw).tolist())
        if ratios:
            cell_qs.append(float(np.quantile(ratios, 0.90)))
    if len(cell_qs) >= 5:
        model["pi_scale"] = float(np.clip(np.median(cell_qs) / Z_90 * 1.15, 0.8, 2.5))
    return model


def predict(model: dict, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    """Predict future SoH (%) at target_efc from causal history_df."""
    state = extract_causal_state(history_df)
    sol = _solve_cell_map(model, state)
    pred, _ = _evaluate_map(sol, np.asarray(target_efc, dtype=float))
    return pred


def predict_from_arrays(
    model: dict, arrays: dict[str, np.ndarray], end_idx: int, target_efc, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast equivalent of predict_interval using pre-extracted cell prefix arrays."""
    from scipy.stats import norm

    state = extract_causal_state_from_arrays(arrays, end_idx)
    sol = _solve_cell_map(model, state)
    pred, std_raw = _evaluate_map(sol, np.asarray(target_efc, dtype=float))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * model.get("pi_scale", 1.0) * std_raw
    return pred, np.clip(pred - half, 0.0, 105.0), np.clip(pred + half, 0.0, 105.0)


def predict_interval(
    model: dict, history_df: pd.DataFrame, target_efc, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_pred, lower, upper) for nominal (1 - alpha) prediction interval."""
    from scipy.stats import norm

    state = extract_causal_state(history_df)
    sol = _solve_cell_map(model, state)
    pred, std_raw = _evaluate_map(sol, np.asarray(target_efc, dtype=float))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * model.get("pi_scale", 1.0) * std_raw
    return pred, np.clip(pred - half, 0.0, 105.0), np.clip(pred + half, 0.0, 105.0)


def explain_prediction(model: dict, history_df: pd.DataFrame, target_efc) -> dict:
    """Return decomposed mechanism coefficients, effective DoF, posterior cov, and predictions."""
    state = extract_causal_state(history_df)
    sol = _solve_cell_map(model, state)
    pred, std_raw = _evaluate_map(sol, np.asarray(target_efc, dtype=float))
    return {
        **sol,
        "c_nom": state["c_nom"],
        "T_c": state["T_c"],
        "c_rate": state["c_rate"],
        "soc": state["soc"],
        "dz_log": state["dz_log"],
        "pred": pred,
        "std": model.get("pi_scale", 1.0) * std_raw,
    }
