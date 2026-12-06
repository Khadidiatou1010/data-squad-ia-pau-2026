"""Model 1: Physics-Prior Empirical Bayes Power-Law Shrinkage Model.

Implements a dimensionally invariant power-law degradation trajectory
anchored at the latest observed check-up (Bloom et al. 2001; Ploehn et al.
2004; Lu & Meeker 1993; Efron & Morris 1975):
    S(E) = S_0 - r_ref * E_ref * (E^gamma - E_0^gamma) / E_ref^gamma
where r_ref is the characteristic degradation rate at E_ref = 200 EFC.
The cell-specific log-rate eta = ln(r_ref) and exponent gamma are shrunk
via Laplace Empirical Bayes / James-Stein estimation toward Huber-Ridge
electrochemical priors learned from training cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

if __package__:
    from .physics_features import (
        FEATURE_NAMES,
        extract_causal_state,
        extract_causal_state_from_arrays,
        extract_cell_arrays,
        fit_huber_ridge,
    )
else:
    from physics_features import (
        FEATURE_NAMES,
        extract_causal_state,
        extract_causal_state_from_arrays,
        extract_cell_arrays,
        fit_huber_ridge,
    )

E_REF = 200.0
GAMMA_GRID_FIT = (0.45, 0.55, 0.65, 0.78, 0.92, 1.08, 1.25, 1.45)
Z_90 = 1.6448536269514722


def _solve_cell_posterior(model: dict, state: dict) -> dict:
    """Compute exact Empirical Bayes MAP estimate and posterior variance for one cell."""
    z_feat = state["z_feat"]
    mu_eta = float(z_feat @ model["w_eta"])
    mu_gam = float(np.clip(z_feat @ model["w_gam"], 0.45, 1.35))
    cu_e, cu_s = state["cu_e"], state["cu_s"]
    e0, s0 = float(state["e0"]), float(state["s0"])
    m_cu = len(cu_e)

    if m_cu < 2:
        # Prior-only regime (m <= 1); use population fallback at single checkup-only row
        if len(z_feat) > 0 and z_feat[-1] > 0.5 and m_cu == 1:
            r_ref = float(model["r_o0"])
            gam = 0.65
            eta = float(np.log(max(r_ref, 1e-4)))
        else:
            r_ref = float(np.exp(np.clip(mu_eta, -9.0, 1.5)))
            gam = min(mu_gam, 0.85)
            eta = float(np.log(r_ref))
        return {
            "e0": e0,
            "s0": s0,
            "eta": eta,
            "r_ref": r_ref,
            "gamma": gam,
            "mu_eta": mu_eta,
            "mu_gam": mu_gam,
            "shrink_w": 0.0,
            "var_eta": float(model["tau_eta"] ** 2),
            "var_gam": float(model["tau_gam"] ** 2),
            "m_cu": m_cu,
        }

    if m_cu == 2:
        # Closed-form James-Stein log-rate shrinkage at diffusion exponent gamma = 0.65
        gam = 0.65
        x0 = E_REF * (max(cu_e[0], 0.0) ** gam - max(e0, 0.0) ** gam) / (E_REF ** gam)
        y0 = cu_s[0] - s0
        r_obs = max(1e-4, float(-y0 / min(x0, -1e-6)))
        span = max(0.0, e0 - cu_e[0])
        w_eb = span / (span + 20.0)
        eta = w_eb * np.log(r_obs) + (1.0 - w_eb) * mu_eta
        r_ref = float(np.exp(np.clip(eta, -9.0, 1.5)))
        var_eta = ((1.0 - w_eb) ** 2) * (model["tau_eta"] ** 2) + (w_eb ** 2) * (0.25 ** 2)
        return {
            "e0": e0,
            "s0": s0,
            "eta": float(eta),
            "r_ref": r_ref,
            "gamma": gam,
            "mu_eta": mu_eta,
            "mu_gam": mu_gam,
            "shrink_w": float(w_eb),
            "var_eta": float(var_eta),
            "var_gam": 0.04,
            "m_cu": m_cu,
        }

    sig2 = model["sigma_eps"] ** 2
    tau_e2 = model["tau_eta"] ** 2
    tau_g2 = model["tau_gam"] ** 2
    w_rec = np.exp(-(e0 - cu_e[:-1]) / 600.0)

    best = (1e18, np.exp(mu_eta), mu_gam, mu_eta, 0.5, tau_e2)
    for gam in GAMMA_GRID_FIT:
        x = E_REF * (np.maximum(cu_e[:-1], 0.0) ** gam - max(e0, 0.0) ** gam) / (E_REF ** gam)
        y = cu_s[:-1] - s0
        denom = float(np.sum(w_rec * x * x))
        r_ols = max(1e-4, float(-np.sum(w_rec * x * y) / max(denom, 1e-9)))
        eta = 0.7 * np.log(r_ols) + 0.3 * mu_eta
        info_c = 0.0
        for _ in range(5):
            r_val = np.exp(eta)
            res = y + r_val * x
            info_c = float(np.sum(w_rec * ((r_val * x) ** 2 + res * r_val * x)) / sig2)
            grad = float(np.sum(w_rec * res * r_val * x) / sig2 + (eta - mu_eta) / tau_e2)
            hess = max(info_c + 1.0 / tau_e2, 1e-6)
            eta = float(np.clip(eta - np.clip(grad / hess, -1.0, 1.0), -9.0, 1.5))

        r_val = float(np.exp(eta))
        obj = (
            0.5 * float(np.sum(w_rec * (y + r_val * x) ** 2)) / sig2
            + 0.5 * ((eta - mu_eta) ** 2) / tau_e2
            + 0.5 * ((gam - mu_gam) ** 2) / tau_g2
        )
        if obj < best[0]:
            info_pos = max(info_c, 0.0)
            w_eb = info_pos / (info_pos + 1.0 / tau_e2)
            var_eta = 1.0 / max(info_pos + 1.0 / tau_e2, 1e-6)
            best = (obj, r_val, gam, eta, w_eb, var_eta)

    return {
        "e0": e0,
        "s0": s0,
        "eta": float(best[3]),
        "r_ref": float(best[1]),
        "gamma": float(best[2]),
        "mu_eta": mu_eta,
        "mu_gam": mu_gam,
        "shrink_w": float(best[4]),
        "var_eta": float(best[5]),
        "var_gam": float(tau_g2 * 0.35),
        "m_cu": m_cu,
    }


def _evaluate_post(post: dict, target_efc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate point prediction and raw analytical delta-method std."""
    t_arr = np.asarray(target_efc, dtype=float)
    e0 = max(post["e0"], 0.0)
    gam = post["gamma"]
    t_pos = np.maximum(t_arr, 0.0)
    basis = E_REF * (t_pos ** gam - e0 ** gam) / (E_REF ** gam)
    loss = post["r_ref"] * basis
    pred = np.clip(post["s0"] - loss, 25.0, 105.0)

    eps = 1e-3
    basis_p = E_REF * (t_pos ** (gam + eps) - e0 ** (gam + eps)) / (E_REF ** (gam + eps))
    dloss_dgam = post["r_ref"] * (basis_p - basis) / eps
    var_raw = (0.35 ** 2) + (loss ** 2) * post["var_eta"] + (dloss_dgam ** 2) * post["var_gam"]
    return pred, np.sqrt(np.maximum(var_raw, 1e-6))


def fit(train_df: pd.DataFrame) -> dict:
    """Fit Huber-Ridge physics priors and Empirical Bayes hyperparameters on train_df."""
    rows_x, rows_eta, rows_gam, r0_list = [], [], [], []
    cached = []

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

        for ei in ([n, min(n, 9), 1] if n > 9 else [n, 1]):
            st = extract_causal_state_from_arrays(arr, ei)
            rows_x.append(st["z_feat"])
            rows_eta.append(np.log(best[1]))
            rows_gam.append(best[2])
        cached.append((arr, s))

    X = np.vstack(rows_x)
    y_eta = np.asarray(rows_eta, dtype=float)
    y_gam = np.asarray(rows_gam, dtype=float)
    reg = np.array([0.0] + [3.0] * (X.shape[1] - 1), dtype=float)
    w_eta, cov_eta = fit_huber_ridge(X, y_eta, reg, delta=0.7)
    w_gam, cov_gam = fit_huber_ridge(X, y_gam, reg, delta=0.25)

    res_eta = y_eta - X @ w_eta
    res_gam = y_gam - X @ w_gam
    model = {
        "w_eta": w_eta,
        "w_gam": w_gam,
        "cov_eta": cov_eta,
        "cov_gam": cov_gam,
        "feature_names": FEATURE_NAMES,
        "r_o0": float(np.median(r0_list)) if r0_list else 0.025,
        "tau_eta": float(np.clip(np.median(np.abs(res_eta)) * 1.4826, 0.5, 1.2)),
        "tau_gam": float(np.clip(np.median(np.abs(res_gam)) * 1.4826, 0.2, 0.5)),
        "sigma_eps": 0.20,
        "pi_scale": 1.0,
    }

    # Calibrate prediction-interval multiplier equally across training cells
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
            post = _solve_cell_posterior(model, st)
            pred, std_raw = _evaluate_post(post, efc[tgt])
            ratios.extend((np.abs(truth[tgt] - pred) / std_raw).tolist())
        if ratios:
            cell_qs.append(float(np.quantile(ratios, 0.90)))
    if len(cell_qs) >= 5:
        model["pi_scale"] = float(np.clip(np.median(cell_qs) / Z_90 * 1.15, 0.8, 2.5))
    return model


def predict(model: dict, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    """Predict future SoH (%) at target_efc from causal history_df."""
    state = extract_causal_state(history_df)
    post = _solve_cell_posterior(model, state)
    pred, _ = _evaluate_post(post, np.asarray(target_efc, dtype=float))
    return pred


def predict_from_arrays(
    model: dict, arrays: dict[str, np.ndarray], end_idx: int, target_efc, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast equivalent of predict_interval using pre-extracted cell prefix arrays."""
    from scipy.stats import norm

    state = extract_causal_state_from_arrays(arrays, end_idx)
    post = _solve_cell_posterior(model, state)
    pred, std_raw = _evaluate_post(post, np.asarray(target_efc, dtype=float))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * model.get("pi_scale", 1.0) * std_raw
    return pred, np.clip(pred - half, 0.0, 105.0), np.clip(pred + half, 0.0, 105.0)


def predict_interval(
    model: dict, history_df: pd.DataFrame, target_efc, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_pred, lower, upper) for nominal (1 - alpha) prediction interval."""
    from scipy.stats import norm

    state = extract_causal_state(history_df)
    post = _solve_cell_posterior(model, state)
    pred, std_raw = _evaluate_post(post, np.asarray(target_efc, dtype=float))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * model.get("pi_scale", 1.0) * std_raw
    return pred, np.clip(pred - half, 0.0, 105.0), np.clip(pred + half, 0.0, 105.0)


def explain_prediction(model: dict, history_df: pd.DataFrame, target_efc) -> dict:
    """Return posterior parameters, shrinkage weight, conditional bias, and predictions."""
    state = extract_causal_state(history_df)
    post = _solve_cell_posterior(model, state)
    pred, std_raw = _evaluate_post(post, np.asarray(target_efc, dtype=float))
    return {
        **post,
        "c_nom": state["c_nom"],
        "T_c": state["T_c"],
        "c_rate": state["c_rate"],
        "soc": state["soc"],
        "pred": pred,
        "std": model.get("pi_scale", 1.0) * std_raw,
    }
