"""Standalone evaluation protocol replicating officiel/evaluate_future_soh.py.

Implements:
    - Exact 5-fold cell-grouped CV (deterministic balanced modulo assignment on
      sorted unique cell IDs matching GroupKFold on unit-size cell groups).
    - Leave-One-Domain-Out (LODO) corpus transfer validation.
    - Learning curves across training cell fractions (10%, 25%, 50%, 100%).
    - Official MAE_macro, per-domain MAE, origin-stage breakdown, worst-cell
      error, optimistic-overestimation rate, and 90% prediction interval coverage.
    - Official baselines (mean_rate and constant_cu).
"""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd

if __package__:
    from .physics_features import extract_cell_arrays
else:
    from physics_features import extract_cell_arrays

ORIGIN_STRIDE = 8
TARGET_STRIDE = 8


def load_dataset(path: str | None = None) -> pd.DataFrame:
    """Load train.parquet sorted deterministically by cell_id and point_index."""
    from pathlib import Path

    if path is None:
        path = Path(__file__).resolve().parents[2] / "data" / "train.parquet"
    df = pd.read_parquet(path)
    return df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def build_cell_cache(df: pd.DataFrame) -> dict[str, dict]:
    """Pre-extract sorted per-cell arrays for fast cross-validation."""
    cache = {}
    for cid, g in df.groupby("cell_id", sort=False):
        g_s = g.sort_values("point_index").reset_index(drop=True)
        arr = extract_cell_arrays(g_s)
        arr["domain_id"] = str(g_s["domain_id"].iloc[0])
        arr["soh_pct"] = g_s["soh_pct"].to_numpy(dtype=float)
        arr["df"] = g_s
        cache[str(cid)] = arr
    return cache


def cell_folds(df: pd.DataFrame, n_splits: int = 5):
    """Yield (train_cells, test_cells) splits with whole cells kept intact."""
    cells = np.sort(df["cell_id"].unique())
    fold_idx = np.arange(len(cells)) % n_splits
    for k in range(n_splits):
        yield cells[fold_idx != k], cells[fold_idx == k]


def domain_folds(df: pd.DataFrame):
    """Yield Leave-One-Domain-Out (train_cells, test_cells) splits."""
    for dom in sorted(df["domain_id"].unique()):
        tr = df.loc[df["domain_id"] != dom, "cell_id"].unique()
        te = df.loc[df["domain_id"] == dom, "cell_id"].unique()
        yield np.sort(tr), np.sort(te)


def subsample_cells(cells: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """Sample a subset of training cells reproducibly for learning curves."""
    rng = np.random.default_rng(seed)
    k = max(1, int(round(fraction * len(cells))))
    return rng.choice(cells, size=k, replace=False)


def evaluate_cells(
    model,
    predict_fn: Callable,
    df: pd.DataFrame,
    test_cells,
    interval_fn: Callable | None = None,
    cache: dict[str, dict] | None = None,
    array_interval_fn: Callable | None = None,
    z_90: float = 1.6448536269514722,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate a fitted model over test_cells using the exact official stride protocol."""
    records = []
    stage_errs = {"o0": [], "ncu1": [], "ncu2": [], "ncu3+": []}
    horizon_bins = [(0, 100), (100, 300), (300, 600), (600, 1200), (1200, 1e9)]
    horizon_errs = {b: [] for b in horizon_bins}
    t0 = perf_counter()

    for cid in test_cells:
        if cache is not None and cid in cache:
            entry = cache[cid]
            g_df = entry["df"]
            efc = entry["efc"]
            truth = entry["soh_pct"]
            efc_cu = entry["efc_cu"]
            dom = entry["domain_id"]
        else:
            g_df = df[df["cell_id"] == cid].sort_values("point_index").reset_index(drop=True)
            efc = g_df["EFC"].to_numpy(dtype=float)
            truth = g_df["soh_pct"].to_numpy(dtype=float)
            efc_cu = g_df["EFC_last_cu"].to_numpy(dtype=float)
            dom = str(g_df["domain_id"].iloc[0])

        m_cell = deepcopy(model)
        err_sum = 0.0
        n_pairs = 0
        opt_count = 0
        cov_hits = 0
        width_sum = 0.0

        for o in range(0, len(g_df), ORIGIN_STRIDE):
            tgt = np.arange(o + TARGET_STRIDE, len(g_df), TARGET_STRIDE)
            tgt = tgt[efc[tgt] > efc[o]]
            if not tgt.size:
                continue

            t_efc = efc[tgt]
            if array_interval_fn is not None and cache is not None and cid in cache:
                pred, lo, hi = array_interval_fn(m_cell, entry, o + 1, t_efc)
                cov_hits += int(np.sum((truth[tgt] >= lo) & (truth[tgt] <= hi)))
                width_sum += float(np.sum(hi - lo))
            elif interval_fn is not None:
                hist = g_df.iloc[: o + 1]
                pred, lo, hi = interval_fn(m_cell, hist, t_efc)
                cov_hits += int(np.sum((truth[tgt] >= lo) & (truth[tgt] <= hi)))
                width_sum += float(np.sum(hi - lo))
            else:
                hist = g_df.iloc[: o + 1]
                pred = np.asarray(predict_fn(m_cell, hist, t_efc), dtype=float)

            if pred.shape != tgt.shape or not np.isfinite(pred).all():
                raise ValueError(f"Invalid prediction for {cid} at origin {o}.")

            diff = pred - truth[tgt]
            ae = np.abs(diff)
            err_sum += float(ae.sum())
            opt_count += int(np.sum(diff > 1.0))
            n_pairs += len(tgt)

            ev_pre = efc_cu[: o + 1]
            ev_fin = ev_pre[np.isfinite(ev_pre)]
            n_cu = int(np.sum(ev_fin[1:] != ev_fin[:-1]) + 1) if len(ev_fin) else 0
            if n_cu <= 1:
                stage_errs["o0" if o == 0 else "ncu1"].append(float(ae.mean()))
            elif n_cu == 2:
                stage_errs["ncu2"].append(float(ae.mean()))
            else:
                stage_errs["ncu3+"].append(float(ae.mean()))

            horizons = t_efc - efc[o]
            for b in horizon_bins:
                mask = (horizons > b[0]) & (horizons <= b[1])
                if mask.any():
                    horizon_errs[b].append(float(ae[mask].mean()))

        if n_pairs:
            has_pi = (interval_fn is not None) or (array_interval_fn is not None and cache is not None)
            records.append(
                {
                    "cell_id": cid,
                    "domain_id": dom,
                    "mae": err_sum / n_pairs,
                    "n_pairs": n_pairs,
                    "optimistic_gt1pct": opt_count / n_pairs,
                    "pi90_cov": cov_hits / n_pairs if has_pi else np.nan,
                    "pi90_width": width_sum / n_pairs if has_pi else np.nan,
                }
            )

    elapsed = perf_counter() - t0
    cell_df = pd.DataFrame(records)
    has_pi = (interval_fn is not None) or (array_interval_fn is not None and cache is not None)
    summary = {
        "mae_macro": float(cell_df["mae"].mean()),
        "mae_worst_cell": float(cell_df["mae"].max()),
        "mae_by_domain": cell_df.groupby("domain_id")["mae"].mean().to_dict(),
        "optimistic_gt1pct": float(cell_df["optimistic_gt1pct"].mean()),
        "pi90_cov": float(cell_df["pi90_cov"].mean()) if has_pi else np.nan,
        "pi90_width": float(cell_df["pi90_width"].mean()) if has_pi else np.nan,
        "stage_mae": {k: float(np.mean(v)) if v else np.nan for k, v in stage_errs.items()},
        "horizon_mae": {f"{int(b[0])}-{int(b[1]) if b[1] < 1e8 else 'max'}": float(np.mean(v)) if v else np.nan for b, v in horizon_errs.items()},
        "inference_seconds": elapsed,
        "_stage_raw": stage_errs,
        "_horizon_raw": horizon_errs,
    }
    return cell_df, summary


def _run_folds(
    name: str,
    fit_fn: Callable,
    predict_fn: Callable,
    df: pd.DataFrame,
    folds,
    protocol: str,
    interval_fn: Callable | None = None,
    array_interval_fn: Callable | None = None,
    train_fraction: float = 1.0,
    seed: int = 0,
    cache: dict[str, dict] | None = None,
) -> tuple[dict, pd.DataFrame]:
    cell_frames = []
    train_secs = 0.0
    inf_secs = 0.0
    stage_all = {"o0": [], "ncu1": [], "ncu2": [], "ncu3+": []}
    hor_all = {}
    for k, (tr, te) in enumerate(folds):
        if train_fraction < 1.0:
            tr = subsample_cells(tr, train_fraction, seed + k)
        t0 = perf_counter()
        model = fit_fn(df[df["cell_id"].isin(tr)])
        train_secs += perf_counter() - t0
        cdf, csumm = evaluate_cells(
            model, predict_fn, df, te,
            interval_fn=interval_fn, cache=cache, array_interval_fn=array_interval_fn,
        )
        inf_secs += csumm["inference_seconds"]
        for sk, sv in csumm["_stage_raw"].items():
            stage_all[sk].extend(sv)
        for hk, hv in csumm["_horizon_raw"].items():
            hor_all.setdefault(hk, []).extend(hv)
        cdf["fold"] = k
        cdf["model"] = name
        cdf["protocol"] = protocol
        cdf["train_fraction"] = train_fraction
        cdf["seed"] = seed
        cell_frames.append(cdf)

    all_cells = pd.concat(cell_frames, ignore_index=True)
    has_pi = (interval_fn is not None) or (array_interval_fn is not None and cache is not None)
    summary = {
        "model": name,
        "protocol": protocol,
        "train_fraction": train_fraction,
        "seed": seed,
        "mae_macro": float(all_cells["mae"].mean()),
        "mae_worst_cell": float(all_cells["mae"].max()),
        "mae_by_domain": all_cells.groupby("domain_id")["mae"].mean().to_dict(),
        "optimistic_gt1pct": float(all_cells["optimistic_gt1pct"].mean()),
        "pi90_cov": float(all_cells["pi90_cov"].mean()) if has_pi else np.nan,
        "pi90_width": float(all_cells["pi90_width"].mean()) if has_pi else np.nan,
        "stage_mae": {k: float(np.mean(v)) if v else np.nan for k, v in stage_all.items()},
        "horizon_mae": {f"{int(b[0])}-{int(b[1]) if b[1] < 1e8 else 'max'}": float(np.mean(v)) if v else np.nan for b, v in hor_all.items()},
        "train_seconds": train_secs,
        "inference_seconds": inf_secs,
    }
    return summary, all_cells


def cross_validate(
    name: str,
    fit_fn: Callable,
    predict_fn: Callable,
    df: pd.DataFrame,
    n_splits: int = 5,
    interval_fn: Callable | None = None,
    array_interval_fn: Callable | None = None,
    train_fraction: float = 1.0,
    seed: int = 0,
    cache: dict[str, dict] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Run 5-fold cell-grouped cross-validation."""
    return _run_folds(
        name, fit_fn, predict_fn, df, cell_folds(df, n_splits), "cv_cells",
        interval_fn=interval_fn, array_interval_fn=array_interval_fn,
        train_fraction=train_fraction, seed=seed, cache=cache,
    )


def transfer_validate(
    name: str,
    fit_fn: Callable,
    predict_fn: Callable,
    df: pd.DataFrame,
    interval_fn: Callable | None = None,
    array_interval_fn: Callable | None = None,
    cache: dict[str, dict] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Run Leave-One-Domain-Out corpus transfer evaluation."""
    return _run_folds(
        name, fit_fn, predict_fn, df, domain_folds(df), "lodo_transfer",
        interval_fn=interval_fn, array_interval_fn=array_interval_fn, cache=cache,
    )


def learning_curve(
    name: str,
    fit_fn: Callable,
    predict_fn: Callable,
    df: pd.DataFrame,
    fractions: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0),
    seeds: tuple[int, ...] = (0, 1, 2),
    array_interval_fn: Callable | None = None,
    cache: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Evaluate MAE_macro as a function of training cell fraction."""
    rows = []
    for frac in fractions:
        for s in (seeds if frac < 1.0 else (0,)):
            summ, _ = cross_validate(
                name, fit_fn, predict_fn, df,
                array_interval_fn=array_interval_fn, train_fraction=frac, seed=s, cache=cache,
            )
            rows.append(
                {
                    "model": name,
                    "fraction": frac,
                    "seed": s,
                    "mae_macro": summ["mae_macro"],
                    "pi90_cov": summ["pi90_cov"],
                    "train_seconds": summ["train_seconds"],
                }
            )
    return pd.DataFrame(rows)


# --- Reference baselines matching officiel/train_mean_rate.py ----------------

def fit_mean_rate(train_df: pd.DataFrame) -> dict:
    """Official mean_rate baseline: mean per-cell average capacity loss per EFC."""
    rates = []
    for _, c in train_df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        dx = np.diff(c["EFC"].to_numpy(float))
        dy = np.diff(c["soh_pct"].to_numpy(float))
        ok = (dx > 0) & np.isfinite(dx) & np.isfinite(dy)
        if ok.any():
            rates.append(float(np.mean(-dy[ok] / dx[ok])))
    return {"rate": float(np.mean(rates))}


def predict_mean_rate(model: dict, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    """Predict linearly from latest CU using official mean_rate."""
    last = history_df.iloc[-1]
    soh0, efc0 = last["soh_last_cu"], last["EFC_last_cu"]
    if not (np.isfinite(soh0) and np.isfinite(efc0)):
        soh0, efc0 = 100.0, 0.0
    return soh0 - model["rate"] * (np.asarray(target_efc, dtype=float) - efc0)


def fit_constant_cu(train_df: pd.DataFrame) -> dict:
    """Zero-drift reference baseline holding the latest observed CU SoH constant."""
    return {}


def predict_constant_cu(model: dict, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    """Return constant last CU SoH for all future horizons."""
    last = history_df.iloc[-1]
    soh0 = last["soh_last_cu"]
    if not np.isfinite(soh0):
        soh0 = 100.0
    return np.full_like(np.asarray(target_efc, dtype=float), float(soh0))
