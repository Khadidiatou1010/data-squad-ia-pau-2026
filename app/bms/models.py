"""Branchement des modèles de l'équipe. Deux familles :

1. Modèles FIGÉS (le modèle final de l'équipe) : un dossier de soumission (ma_soumission/ par défaut)
   avec submission.py (load_model, predict [, predict_interval]) et ses fichiers (features.py,
   model.joblib…). Chargé une seule fois, jamais réentraîné. Le .joblib est ouvert par un
   désérialiseur restreint (bms/safe_load.py) : une classe hors scikit-learn / numpy… est refusée.
   Ce modèle a vu toutes les cellules du train : sur ces cellules, l'erreur affichée est optimiste
   (« vue à l'entraînement »). Le score honnête est celui de la validation croisée (results/).
2. Modèles ENTRAÎNABLES (src/models/<nom>.py : fit / predict), comme mean_rate : une cellule du train
   est prédite par un modèle entraîné SANS elle (5 plis par cellule) ; erreur honnête.

Incertitude : predict_interval du module s'il existe ; sinon calibration.csv livré dans le dossier du
modèle figé (erreurs hors-échantillon par horizon, voir scripts/calibration_oof.py) ; sinon bande
empirique à 90 % calculée ici (hors-échantillon pour les entraînables, optimiste pour les figés).
"""
import hashlib
import importlib
import importlib.util
import os
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import GroupKFold

from . import config as C
from .data import FEATURES, TARGET
from .safe_load import ForbiddenClass, SafeUnpickler, safe_joblib, single_thread

if str(C.ROOT) not in sys.path:
    sys.path.insert(0, str(C.ROOT))

HORIZON_BINS = [0, 25, 50, 100, 200, 400, 800, 1600, np.inf]
RISE_TOL = 0.5          # points de SoH : remontée tolérée avant de déclarer la prévision hors zone fiable
PACKAGE_FILES = ("*.py", "*.joblib", "*.pkl", "*.json", "*.csv", "*.txt")


# ----------------------------------------------------------------------------------
# Découverte des modèles
# ----------------------------------------------------------------------------------
def package_dirs() -> list:
    """Dossiers de modèles figés : contiennent submission.py."""
    cands = [C.ROOT / d for d in C.PACKAGE_DIRS]
    cands += sorted((C.ROOT / "submissions").glob("*")) if (C.ROOT / "submissions").exists() else []
    cands += [Path(p).resolve() for p in os.environ.get("BMS_MODEL_DIRS", "").split(os.pathsep) if p]
    out, seen = [], set()
    for d in cands:
        if (d / "submission.py").exists() and d.resolve() not in seen:
            seen.add(d.resolve())
            out.append(d)
    return out


def _package_files(d) -> list:
    files = []
    for pat in PACKAGE_FILES:
        files += [f for f in d.glob(pat) if f.is_file() and not f.name.startswith(".")]
    return sorted(set(files))


def _models_signature() -> tuple:
    sig = [(p.name, p.stat().st_mtime) for p in C.MODELS_DIR.glob("*.py")]
    for d in package_dirs():
        sig += [(str(f), f.stat().st_mtime, f.stat().st_size) for f in _package_files(d)]
    return tuple(sorted(sig))


def _load_package(d):
    """Importe submission.py du dossier (avec ses modules locaux) et appelle load_model() en mode sûr."""
    local = [p.stem for p in d.glob("*.py")]
    saved = {m: sys.modules.pop(m) for m in local if m in sys.modules}
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location(f"bms_pkg_{d.name}", d / "submission.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with safe_joblib() as warns:
            model = mod.load_model() if hasattr(mod, "load_model") else None
        classes = sorted(SafeUnpickler.seen)
    finally:
        if str(d) in sys.path:
            sys.path.remove(str(d))
        for m in local:
            sys.modules.pop(m, None)
        sys.modules.update(saved)
    return mod, model, list(warns), classes


@st.cache_resource(show_spinner="Chargement des modèles…")
def discover(_sig: tuple) -> dict:
    """{nom: info} : modèles figés (dossiers de soumission) puis entraînables (src/models/)."""
    out = {}
    for d in package_dirs():
        files = _package_files(d)
        h = hashlib.sha256()
        hashes = {}
        for f in files:
            b = f.read_bytes()
            hashes[f.name] = hashlib.sha256(b).hexdigest()
            h.update(f.name.encode() + hashes[f.name].encode())
        name = d.name
        info = {"kind": "fige", "path": str(d.relative_to(C.ROOT)) if d.is_relative_to(C.ROOT) else str(d),
                "version": h.hexdigest()[:10], "files": hashes, "module": None, "model": None,
                "interval": False, "error": None, "warnings": [], "classes": [],
                "calibration_file": str(d / "calibration.csv") if (d / "calibration.csv").exists() else None}
        try:
            mod, model, warns, classes = _load_package(d)
            if not hasattr(mod, "predict"):
                info["error"] = "submission.py sans predict : ignoré"
            else:
                single_thread(model)                     # mêmes prédictions, plus rapide en petits lots
                info.update(module=mod, model=model, interval=hasattr(mod, "predict_interval"),
                            warnings=warns, classes=classes)
        except ForbiddenClass as e:
            info["error"] = f"REFUSÉ pour sécurité : {e}"
        except Exception as e:
            info["error"] = f"{type(e).__name__}: {e}"
        out[name] = info
    for path in sorted(C.MODELS_DIR.glob("*.py")):
        name = path.stem
        if name.startswith("_"):
            continue
        key = name if name not in out else f"{name} (src)"
        info = {"kind": "entrainable", "path": str(path.relative_to(C.ROOT)),
                "version": hashlib.sha256(path.read_bytes()).hexdigest()[:10], "files": {},
                "module": None, "model": None, "interval": False, "error": None, "warnings": [],
                "classes": [], "calibration_file": None, "src_name": name}
        try:
            mod = importlib.reload(importlib.import_module(f"src.models.{name}"))
            if not (hasattr(mod, "fit") and hasattr(mod, "predict")):
                info["error"] = "pas de fit/predict : ignoré"
            else:
                info["module"] = mod
                info["interval"] = hasattr(mod, "predict_interval")
        except Exception as e:                              # un modèle cassé ne casse pas l'interface
            info["error"] = f"{type(e).__name__}: {e}"
        out[key] = info
    return out


def available() -> dict:
    return {k: v for k, v in discover(_models_signature()).items() if v["module"] is not None}


def all_models() -> dict:
    return discover(_models_signature())


NOMS_LISIBLES = {
    "ma_soumission": "Physics Forest (notre modèle)",
    "modele_final": "Physics Forest (notre modèle)",
    "mean_rate": "Référence : taux de perte moyen",
    "gru_simple": "Référence Daher : GRU",
}


def label(name: str) -> str:
    return NOMS_LISIBLES.get(name, name)


def in_sample(name: str, df: pd.DataFrame, cell: str) -> bool:
    """Vrai si la cellule a servi à entraîner le modèle utilisé pour la prédire."""
    if not C.TRAIN_PATH.exists():                        # données synthétiques : jamais vues par le modèle
        return False
    return available()[name]["kind"] == "fige" and cell in folds(df, f"{df['cell_id'].nunique()}-{len(df)}")


# ----------------------------------------------------------------------------------
# Entraînement hors-échantillon (modèles entraînables, mis en cache)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def folds(_df: pd.DataFrame, key: str) -> dict:
    """cell_id -> numéro de pli (GroupKFold déterministe, comme src.data.cell_folds)."""
    cells = _df["cell_id"].unique()
    out = {}
    for k, (_, te) in enumerate(GroupKFold(n_splits=min(C.N_FOLDS, len(cells))).split(cells, groups=cells)):
        for c in cells[te]:
            out[c] = k
    return out


@st.cache_resource(show_spinner="Entraînement du modèle (une fois, puis mis en cache sur disque)…")
def fitted(name: str, version: str, fold: int, _df: pd.DataFrame, key: str):
    """Modèle entraîné sans le pli `fold` (-1 : tout le train). Cache disque : data/bms_registry/cache/."""
    cache = C.REGISTRY_DIR / "cache" / f"{name}_{version}_{key}_pli{fold}.pkl"
    if cache.exists():
        try:
            with open(cache, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    mod = available()[name]["module"]
    if fold < 0:
        train = _df
    else:
        fmap = folds(_df, key)
        train = _df[_df["cell_id"].map(fmap) != fold]
    model = mod.fit(train.drop(columns=["corpus"], errors="ignore"))
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(model, f)
    except Exception:                                   # modèle non sérialisable : cache mémoire seulement
        cache.unlink(missing_ok=True)
    return model


def model_for(name: str, df: pd.DataFrame, cell: str):
    info = available()[name]
    if info["kind"] == "fige":
        return info["module"], info["model"]
    key = f"{df['cell_id'].nunique()}-{len(df)}"
    fold = folds(df, key).get(cell, -1)                 # -1 : cellule hors train -> tout le train
    return info["module"], fitted(name, info["version"], fold, df, key)


# ----------------------------------------------------------------------------------
# Prédiction
# ----------------------------------------------------------------------------------
def predict(mod, model, hist: pd.DataFrame, target_efc, copy: bool = True) -> np.ndarray:
    target_efc = np.asarray(target_efc, dtype=float)
    if target_efc.size == 0:
        return np.array([])
    m = deepcopy(model) if copy else model
    out = np.asarray(mod.predict(m, hist[FEATURES].copy(), target_efc), dtype=float).ravel()
    if out.shape != target_efc.shape:
        raise ValueError(f"predict a renvoyé {out.shape} valeurs pour {target_efc.shape} cibles")
    return np.where(np.isfinite(out), out, np.nan)


def _native_interval(mod, model, hist, target_efc):
    res = mod.predict_interval(model, hist[FEATURES].copy(), np.asarray(target_efc, float))
    if isinstance(res, dict):
        lo, hi = res.get("low", res.get("bas")), res.get("high", res.get("haut"))
    elif isinstance(res, pd.DataFrame):
        lo, hi = res.iloc[:, 0], res.iloc[:, 1]
    else:
        arr = np.asarray(res, dtype=float)
        if arr.ndim == 2 and arr.shape[0] == 2:
            lo, hi = arr
        elif arr.ndim == 2 and arr.shape[1] == 2:
            lo, hi = arr[:, 0], arr[:, 1]
        else:
            lo, hi = res
    return np.asarray(lo, float), np.asarray(hi, float)


@st.cache_data(show_spinner="Calibration de l'incertitude sur des cellules hors-échantillon…")
def calibration(name: str, version: str, _df: pd.DataFrame, key: str, max_cells: int = 40) -> pd.DataFrame:
    """Quantiles 5 % / 95 % des résidus (vrai - prévu) par tranche d'horizon, hors-échantillon."""
    rng = np.random.default_rng(0)
    cells = _df["cell_id"].unique()
    cells = rng.choice(cells, size=min(max_cells, len(cells)), replace=False)
    rows = []
    for cell in cells:
        g = _df[_df["cell_id"] == cell].reset_index(drop=True)
        mod, model = model_for(name, _df, cell)
        model = deepcopy(model)                          # une copie par cellule, comme le serveur
        efc, truth = g["EFC"].to_numpy(float), g[TARGET].to_numpy(float)
        origins = np.arange(0, len(g), C.STRIDE * 4)[:40]
        for o in origins:
            t = np.arange(o + C.STRIDE, len(g), C.STRIDE)
            t = t[efc[t] > efc[o]]
            if not t.size:
                continue
            try:
                p = predict(mod, model, g.iloc[: o + 1], efc[t], copy=False)
            except Exception:
                continue
            rows.append(pd.DataFrame({"h": efc[t] - efc[o], "res": truth[t] - p}))
    if not rows:
        return pd.DataFrame(columns=["bin", "q05", "q95", "mae", "n"])
    r = pd.concat(rows).dropna()
    r["bin"] = pd.cut(r["h"], HORIZON_BINS, right=True)
    cal = r.groupby("bin", observed=False)["res"].agg(
        q05=lambda s: s.quantile(0.05), q95=lambda s: s.quantile(0.95),
        mae=lambda s: s.abs().mean(), n="size").reset_index()
    # tranches vides : on reprend la dernière connue (horizons très longs)
    cal[["q05", "q95", "mae"]] = cal[["q05", "q95", "mae"]].ffill().bfill()
    return cal


def read_calibration_file(path: str) -> pd.DataFrame:
    """calibration.csv : colonnes bin_max (25, 50, …, inf), q05, q95 [, mae, n] (format de scripts/calibration_oof.py)."""
    f = pd.read_csv(path)
    f["bin_max"] = f["bin_max"].astype(float)
    f = f.set_index("bin_max").reindex([float(b) for b in HORIZON_BINS[1:]])
    f[["q05", "q95"]] = f[["q05", "q95"]].ffill().bfill()
    f = f.reset_index()
    f["bin"] = [f"({a}, {b}]" for a, b in zip(HORIZON_BINS[:-1], HORIZON_BINS[1:])]
    return f[["bin", "q05", "q95"] + [c for c in ("mae", "n") if c in f.columns]]


def calibration_for(name: str, df: pd.DataFrame) -> tuple:
    """(table de calibration, libellé, honnête ?) selon la famille du modèle."""
    info = available()[name]
    if info["kind"] == "fige" and info["calibration_file"]:
        try:
            return (read_calibration_file(info["calibration_file"]),
                    "bande 90 % livrée avec le modèle (calibration.csv, erreurs hors-échantillon)", True)
        except Exception:
            pass
    cal = calibration(name, info["version"], df, f"{df['cell_id'].nunique()}-{len(df)}")
    if info["kind"] == "fige":
        return cal, "bande 90 % estimée sur des cellules vues à l'entraînement : probablement trop étroite", False
    return cal, "bande empirique 90 % (erreurs hors-échantillon par horizon)", True


def _empirical_interval(cal: pd.DataFrame, pred, horizons):
    if cal.empty:
        return pred - 2.0, pred + 2.0
    # interpolation linéaire entre les centres des tranches : bande lisse, nulle à l'horizon 0
    edges = np.array(HORIZON_BINS[:-1] + [HORIZON_BINS[-2] * 2], dtype=float)
    centers = np.r_[0.0, (edges[:-1] + edges[1:]) / 2]
    q05 = np.r_[0.0, cal["q05"].to_numpy(float)]
    q95 = np.r_[0.0, cal["q95"].to_numpy(float)]
    lo = pred + np.interp(horizons, centers, q05)
    hi = pred + np.interp(horizons, centers, q95)
    return np.minimum(lo, pred), np.maximum(hi, pred)


def forecast(name: str, df: pd.DataFrame, state: dict, cid: str, origin_row: int,
             full: pd.DataFrame, settings: dict) -> dict:
    """Prévision depuis une origine. full = série complète (vérité au-delà de l'origine si connue)."""
    mod, model = model_for(name, df, cid)
    model = deepcopy(model)                              # une copie par cellule, comme le serveur
    info = available()[name]
    hist = full.iloc[: origin_row + 1]
    efc0 = float(hist["EFC"].iloc[-1])

    # Cibles du protocole officiel (+8, +16 lignes...) là où la vérité existe
    efc_all = full["EFC"].to_numpy(float)
    t_idx = np.arange(origin_row + C.STRIDE, len(full), C.STRIDE)
    t_idx = t_idx[efc_all[t_idx] > efc0]
    has_truth = TARGET in full.columns
    proto = pd.DataFrame({
        "efc": efc_all[t_idx],
        "truth": full[TARGET].to_numpy(float)[t_idx] if has_truth else np.nan,
        "row": t_idx, "protocole": True})
    # Extrapolation au-delà des données pour trouver la fin de vie
    start = proto["efc"].max() if len(proto) else efc0
    ext = np.arange(start + 25, efc0 + C.EXTRAPOLATION_EFC + 1, 25.0)
    grid = pd.concat([proto, pd.DataFrame({"efc": ext, "truth": np.nan, "row": -1, "protocole": False})],
                     ignore_index=True)
    grid["horizon"] = grid["efc"] - efc0
    grid["pred"] = predict(mod, model, hist, grid["efc"], copy=False)
    # Zone fiable : le SoH d'une cellule ne remonte pas durablement. Si la prévision remonte de plus de
    # RISE_TOL points au-dessus de son minimum déjà atteint, le modèle extrapole hors de ce qu'il a appris.
    p_ = grid["pred"].to_numpy(float)
    rise = p_ - np.minimum.accumulate(np.where(np.isfinite(p_), p_, np.inf))
    bad = np.flatnonzero(rise > RISE_TOL)
    reliable_until = float(grid["horizon"].iloc[bad[0]]) if bad.size else np.inf

    lo = hi = None
    honest = True
    if info["interval"]:
        try:
            lo, hi = _native_interval(mod, model, hist, grid["efc"])
            src = "intervalle du modèle (predict_interval)"
        except Exception:
            lo = hi = None
    if lo is None:
        cal, src, honest = calibration_for(name, df)
        lo, hi = _empirical_interval(cal, grid["pred"].to_numpy(), grid["horizon"].to_numpy())
    grid["low"], grid["high"] = lo, hi

    soh_now = float(predict(mod, model, hist, [efc0 + 1e-3], copy=False)[0])
    thr = settings.get("soh_eol", C.EOL_THRESHOLD)
    rul_c = _crossing(grid, "pred", thr, soh_now)
    rul_p = _crossing(grid, "low", thr, soh_now)
    return {"grid": grid, "efc0": efc0, "soh_now": soh_now, "rul": rul_c, "rul_prudent": rul_p,
            "interval_source": src, "interval_honest": honest, "model": name, "version": info["version"],
            "kind": info["kind"], "in_sample": in_sample(name, df, cid) and TARGET in full.columns,
            "reliable_until": reliable_until,
            "has_cu": bool(hist["has_cu"].iloc[-1]) if "has_cu" in hist else True}


def _crossing(grid: pd.DataFrame, col: str, thr: float, soh_now: float) -> float:
    if soh_now < thr:
        return 0.0
    below = grid.loc[grid[col] < thr, "horizon"]
    return float(below.min()) if len(below) else np.inf


def status(fc: dict, settings: dict) -> str:
    if not fc["has_cu"] or not np.isfinite(fc["soh_now"]):
        return "nodata"
    if fc["soh_now"] < settings["soh_eol"]:
        return "eol"
    if fc["rul_prudent"] <= settings["rul_maint_efc"]:
        return "maint"
    if fc["soh_now"] < settings["soh_watch"] or fc["rul_prudent"] <= settings["rul_watch_efc"]:
        return "watch"
    return "ok"


def official_cell_mae(name: str, df: pd.DataFrame, cid: str) -> tuple[float, int]:
    """MAE de la cellule selon le protocole officiel (origines toutes les 8 lignes)."""
    mod, model = model_for(name, df, cid)
    model = deepcopy(model)
    g = df[df["cell_id"] == cid].reset_index(drop=True)
    efc, truth = g["EFC"].to_numpy(float), g[TARGET].to_numpy(float)
    err, n = 0.0, 0
    for o in range(0, len(g), C.STRIDE):
        t = np.arange(o + C.STRIDE, len(g), C.STRIDE)
        t = t[efc[t] > efc[o]]
        if not t.size:
            continue
        p = predict(mod, model, g.iloc[: o + 1], efc[t], copy=False)
        err += np.abs(p - truth[t]).sum()
        n += len(t)
    return (err / n if n else np.nan), n


def results_table() -> pd.DataFrame:
    """Scores officiels de l'équipe lus dans results/*.csv (écrits par src/evaluate.py)."""
    rows = []
    for p in sorted(C.RESULTS_DIR.glob("*.csv")):
        try:
            r = pd.read_csv(p)
        except Exception:
            continue
        if {"modele", "protocole", "mae"} <= set(r.columns):
            if "train_fraction" not in r.columns:
                r["train_fraction"] = 1.0
            for (m, prot, frac), g in r.groupby(["modele", "protocole", "train_fraction"]):
                rows.append({"modèle": m, "protocole": prot, "part des cellules": frac,
                             "MAE_macro": g["mae"].mean(), "cellules": len(g),
                             "fichier": p.name})
    return pd.DataFrame(rows)
