"""Run full experimental suite for the three physics-statistical models.

Verifies DataFrame vs. cached-array numerical equivalence, executes 5-fold cell
cross-validation, Leave-One-Domain-Out corpus transfer, and learning curves
(10%, 25%, 50%, 100% cells), and saves quantitative results to results/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluation as ev
import model_eb_power as m1
import model_mechanistic_additive as m2
import model_kalman_lograte as m3
from physics_features import FEATURE_NAMES, OPERANDO_FEATURE_NAMES, extract_causal_state


def verify_dataframe_parity(df: pd.DataFrame, cache: dict[str, dict]) -> None:
    """Assert exact numerical parity between DataFrame predict_interval and predict_from_arrays."""
    tr_cells, te_cells = next(ev.cell_folds(df))
    tr_df = df[df["cell_id"].isin(tr_cells)]
    c0 = te_cells[0]
    g0 = cache[c0]["df"]
    efc = cache[c0]["efc"]

    for name, mod in [("M1", m1), ("M2", m2), ("M3", m3)]:
        fitted = mod.fit(tr_df)
        max_diff = 0.0
        for o in (0, 24, min(len(g0) - 16, 120)):
            tgt = np.arange(o + 8, len(g0), 8)
            tgt = tgt[efc[tgt] > efc[o]]
            if not tgt.size:
                continue
            p_df, lo_df, hi_df = mod.predict_interval(fitted, g0.iloc[: o + 1], efc[tgt])
            p_ar, lo_ar, hi_ar = mod.predict_from_arrays(fitted, cache[c0], o + 1, efc[tgt])
            max_diff = max(
                max_diff,
                float(np.max(np.abs(p_df - p_ar))),
                float(np.max(np.abs(lo_df - lo_ar))),
                float(np.max(np.abs(hi_df - hi_ar))),
            )
        assert max_diff < 1e-11, f"{name} parity failed: max_diff={max_diff}"
        print(f"[Parity OK] {name}: max |df - array| = {max_diff:.2e}")


def main() -> None:
    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    df = ev.load_dataset()
    cache = ev.build_cell_cache(df)
    verify_dataframe_parity(df, cache)

    specs = [
        ("mean_rate", ev.fit_mean_rate, ev.predict_mean_rate, None, None),
        ("constant_cu", ev.fit_constant_cu, ev.predict_constant_cu, None, None),
        ("M1_PhysicsEBPower", m1.fit, m1.predict, m1.predict_interval, m1.predict_from_arrays),
        ("M2_MechanisticAdditiveMAP", m2.fit, m2.predict, m2.predict_interval, m2.predict_from_arrays),
        ("M3_KalmanLogRateSS", m3.fit, m3.predict, m3.predict_interval, m3.predict_from_arrays),
    ]

    summary_rows = []
    cv_frames, lodo_frames, stage_rows = [], [], []

    for name, fit_fn, pred_fn, int_fn, arr_fn in specs:
        cv_sum, cv_df = ev.cross_validate(
            name, fit_fn, pred_fn, df,
            interval_fn=int_fn, array_interval_fn=arr_fn, cache=cache,
        )
        lodo_sum, lodo_df = ev.transfer_validate(
            name, fit_fn, pred_fn, df,
            interval_fn=int_fn, array_interval_fn=arr_fn, cache=cache,
        )
        cv_frames.append(cv_df)
        lodo_frames.append(lodo_df)

        for tag, s in [("5-CV", cv_sum), ("LODO", lodo_sum)]:
            row = {
                "model": name,
                "protocol": tag,
                "mae_macro": s["mae_macro"],
                "mae_worst_cell": s["mae_worst_cell"],
                "optimistic_gt1pct": s["optimistic_gt1pct"],
                "pi90_cov": s["pi90_cov"],
                "pi90_width": s["pi90_width"],
                "train_seconds": s["train_seconds"],
                "inference_seconds": s["inference_seconds"],
            }
            for dom, val in s["mae_by_domain"].items():
                row[f"mae_{dom}"] = val
            summary_rows.append(row)
            stage_rows.append({"model": name, "protocol": tag, **s["stage_mae"], **s["horizon_mae"]})
            print(
                f"{name:26s} [{tag:4s}] | MAE={s['mae_macro']:.4f} | worst={s['mae_worst_cell']:.2f} "
                f"| PI90={s['pi90_cov']:.3f} (w={s['pi90_width']:.2f}) | opt>1%={s['optimistic_gt1pct']:.3f} "
                f"| train={s['train_seconds']:.2f}s inf={s['inference_seconds']:.2f}s"
            )

    pd.DataFrame(summary_rows).to_csv(res_dir / "summary_metrics.csv", index=False)
    pd.concat(cv_frames, ignore_index=True).to_csv(res_dir / "per_cell_cv.csv", index=False)
    pd.concat(lodo_frames, ignore_index=True).to_csv(res_dir / "per_cell_lodo.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(res_dir / "stage_horizon_breakdown.csv", index=False)

    # Learning curves for the three physics-statistical models
    lc_frames = []
    for name, fit_fn, pred_fn, _, arr_fn in specs[2:]:
        lc = ev.learning_curve(
            name, fit_fn, pred_fn, df,
            fractions=(0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2),
            array_interval_fn=arr_fn, cache=cache,
        )
        lc_frames.append(lc)
        print(f"Learning curve {name}:")
        print(lc.groupby("fraction")["mae_macro"].agg(["mean", "std"]).round(4).to_string())
    pd.concat(lc_frames, ignore_index=True).to_csv(res_dir / "learning_curves.csv", index=False)

    # Fit full-dataset models for parameter tables & diagnostics
    m1_full = m1.fit(df)
    m2_full = m2.fit(df)
    m3_full = m3.fit(df)

    prior_tbl = pd.DataFrame({"feature": OPERANDO_FEATURE_NAMES})
    w_eta_pad = np.append(m1_full["w_eta"], [np.nan, np.nan])
    w_gam_pad = np.append(m1_full["w_gam"], [np.nan, np.nan])
    prior_tbl["M1_w_eta"] = w_eta_pad
    prior_tbl["M1_w_gamma"] = w_gam_pad
    prior_tbl["M2_w1_cal"] = m2_full["w1"]
    prior_tbl["M2_w2_cyc"] = m2_full["w2"]
    prior_tbl["M2_w3_knee"] = m2_full["w3"]
    prior_tbl["M3_w_xref"] = m3_full["w_x"]
    prior_tbl["M3_w_g"] = m3_full["w_g"]
    prior_tbl["M3_w_post"] = m3_full["w_post"]
    prior_tbl.to_csv(res_dir / "physics_priors_weights.csv", index=False)

    diag = {
        "M1": {
            "tau_eta": m1_full["tau_eta"],
            "tau_gam": m1_full["tau_gam"],
            "sigma_eps": m1_full["sigma_eps"],
            "r_o0": m1_full["r_o0"],
            "pi_scale": m1_full["pi_scale"],
        },
        "M2": {
            "r_o0": m2_full["r_o0"],
            "pi_scale": m2_full["pi_scale"],
        },
        "M3": {
            "r_o0": m3_full["r_o0"],
            "qx": m3_full["qx"],
            "qg": m3_full["qg"],
            "R0": m3_full["R0"],
            "pi_scale": m3_full["pi_scale"],
        },
    }
    (res_dir / "estimator_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("\nSaved all results to", res_dir)


if __name__ == "__main__":
    main()
