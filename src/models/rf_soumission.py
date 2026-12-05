"""La forêt aléatoire SOUMISE le samedi à 20h, au format fit/predict de nos modèles.

Mêmes variables (_features_rf.py = features.py de la soumission), même pipeline (imputation par la
médiane + RandomForest 60 arbres, max_features 0,5, max_samples 0,25, min_samples_leaf 20), même
prédiction (baisse de SoH depuis le dernier check-up, bornée et monotone). Ainsi elle passe dans
A_evaluation, comparer_modeles.py et courbes_rapides.py exactement comme les autres modèles,
avec le même protocole, et ses scores deviennent comparables aux nôtres.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.models import _features_rf as ft

PAS_ORIGINE, PAS_CIBLE, MAX_CIBLES, K = 16, 8, 30, 800.0


def _pente_population(df):
    pentes = []
    for _, g in df.groupby("cell_id", sort=False):
        e, s = g["EFC_last_cu"].to_numpy(float), g["soh_last_cu"].to_numpy(float)
        ok = np.isfinite(e) & np.isfinite(s)
        e_u, pos = np.unique(e[ok], return_index=True)
        if len(e_u) >= 2 and e_u[-1] - e_u[0] > 5:
            pentes.append(-np.polyfit(e_u, s[ok][pos], 1)[0])
    return float(np.median(pentes)) if pentes else 0.03


def fit(train_df):
    df = train_df.sort_values(["cell_id", "point_index"])
    prior = _pente_population(df)
    rng = np.random.default_rng(0)
    X, y = [], []
    for _, g in df.groupby("cell_id", sort=False):
        a = g[ft.COLS].to_numpy(float)
        efc, cible = g["EFC"].to_numpy(float), g["soh_pct"].to_numpy(float)
        for o in range(0, len(g), PAS_ORIGINE):
            t = np.arange(o + PAS_CIBLE, len(g), PAS_CIBLE)
            t = t[(efc[t] > efc[o]) & np.isfinite(cible[t])]
            if not t.size:
                continue
            if len(t) > MAX_CIBLES:
                t = np.sort(rng.choice(t, MAX_CIBLES, replace=False))
            x, soh_cu, efc_cu = ft.resume(a[: o + 1])
            Xo, _ = ft.matrice(x, soh_cu, efc_cu, efc[t], K, prior)
            X.append(Xo)
            y.append(cible[t] - soh_cu)
    est = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestRegressor(n_estimators=60, max_features=0.5, max_samples=0.25, min_samples_leaf=20,
                              n_jobs=-1, random_state=2026))
    est.fit(np.vstack(X), np.concatenate(y))
    est.set_params(randomforestregressor__n_jobs=1)
    return {"est": est, "k": K, "prior": prior}


def predict(model, history_df, target_efc):
    x, soh_cu, efc_cu = ft.resume(history_df[ft.COLS].to_numpy(dtype=float))
    cible = np.asarray(target_efc, dtype=float)
    X, _ = ft.matrice(x, soh_cu, efc_cu, cible, model["k"], model["prior"])
    pred = soh_cu + np.minimum(model["est"].predict(X), 0.0)
    ordre = np.argsort(cible, kind="stable")
    pred[ordre] = np.minimum.accumulate(pred[ordre])
    return np.nan_to_num(pred, nan=soh_cu)
