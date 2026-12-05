"""Modèle semi-empirique (physique) : loi de puissance en EFC + facteurs de stress.

Physique : la perte de capacité due au cyclage suit souvent une loi de puissance de la charge
échangée, Q_perdue ∝ EFC^z (z ≈ 0,5 quand la croissance de la couche SEI domine, z > 1 quand la
dégradation accélère). La vitesse a dépend des conditions : température (loi d'Arrhenius, en 1/T),
fenêtre de SoC, courant, temps passé chaud / froid / à SoC élevé.
    SoH(EFC) = SoH_dernier_CU − a × (E^z − E_dernier_CU^z),   E = EFC / 1000
Étapes de l'entraînement :
 1. z commun à toutes les cellules, choisi pour que la loi colle au mieux aux check-ups ;
 2. pour chaque cellule, son coefficient a ; puis une régression log a ~ conditions (Ridge) :
    c'est l'a priori « physique » d'une cellule d'après ses seules conditions d'usage ;
 3. à l'origine, a de la cellule (sur ses CU connus) rétréci vers cet a priori, comme dans
    pente_retrecie : w = recul / (recul + κ), κ choisi sur des paires d'entraînement.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import COL_CELL, COL_INDEX, FEATURES
from src.models._commun import CUMUL, etat, mae_macro, monotone, paires, points_cu, table_prediction

ZS = np.round(np.arange(0.4, 1.85, 0.05), 2)
KAPPAS = [10, 25, 50, 100, 200, 400, 800, 1600, 1e9]
COND = (["inv_T_cellule", "t_max_cellule", "soc_mean_cellule", "soc_std_cellule", "i_rms_cellule",
         "rest_fraction_cellule", "age_par_efc"] + [f"{c}_par_efc" for c in CUMUL])


def _coef(e, s, z):
    """a tel que s ≈ c − a × (e/1000)^z, par moindres carrés (NaN si moins de 2 CU distincts)."""
    if len(e) < 2:
        return np.nan
    x = (np.asarray(e) / 1000.0) ** z
    if np.ptp(x) <= 1e-12:
        return np.nan
    return float(-np.polyfit(x, s, 1)[0])


def _cond_matrix(rows):
    return np.array([[r.get(c, np.nan) for c in COND] for r in rows], float)


def _a_priori(model, X):
    return np.exp(model["ridge"].predict(X)).clip(model["a_min"], model["a_max"])


def _parts(model, P):
    """Par origine (calculé une fois) : a a priori et a de la cellule, renvoyés ligne à ligne."""
    oids = P["oid"].to_numpy()
    uniq, first, inv = np.unique(oids, return_index=True, return_inverse=True)
    R = P.iloc[first]
    a_prior = _a_priori(model, _cond_matrix(R.to_dict("records")))
    a_cell = np.array([_coef(e, s, model["z"]) for e, s in zip(R["cu_e"], R["cu_s"])])
    return a_prior[inv], a_cell[inv]


def _prevoir_origines(model, P, kappa, parts=None):
    """Prévision pour une table de paires (plusieurs origines possibles)."""
    z = model["z"]
    a_prior, a_cell = _parts(model, P) if parts is None else parts
    span = P["span_cu"].to_numpy(float)
    w = np.where(np.isfinite(a_cell), span / (span + kappa), 0.0)
    a = w * np.nan_to_num(a_cell).clip(min=0) + (1 - w) * a_prior
    E = P["efc_cible"].to_numpy(float) / 1000.0
    E0 = P["efc0"].to_numpy(float) / 1000.0
    return P["soh0"].to_numpy(float) - a * (E ** z - E0 ** z)


def fit(train_df, P=None):
    cellules = [g[FEATURES] for _, g in train_df.sort_values([COL_CELL, COL_INDEX]).groupby(COL_CELL, sort=False)]
    cu = [points_cu(g) for g in cellules]
    # 1. z commun
    best_z, best_sse = 1.0, np.inf
    for z in ZS:
        sse = 0.0
        for e, s in cu:
            if len(e) >= 3:
                x = (e / 1000.0) ** z
                if np.ptp(x) > 1e-12:
                    sse += float(np.sum((np.polyval(np.polyfit(x, s, 1), x) - s) ** 2))
        if sse < best_sse:
            best_z, best_sse = z, sse
    # 2. a priori physique : log a ~ conditions
    etats = [etat(g) for g in cellules]
    a = np.array([_coef(e, s, best_z) for e, s in cu])
    ok = np.isfinite(a) & (a > 0)
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=3.0))
    X = _cond_matrix(etats)
    if ok.sum() >= 3:
        ridge.fit(X[ok], np.log(a[ok]))
    else:
        ridge.fit(X[:1].repeat(2, 0), np.log([0.02, 0.02]))
    model = {"z": float(best_z), "ridge": ridge,
             "a_min": float(np.quantile(a[ok], 0.01)) if ok.any() else 1e-3,
             "a_max": float(np.quantile(a[ok], 0.99)) if ok.any() else 1e3}
    # 3. κ
    P = paires(train_df) if P is None else P
    parts = _parts(model, P)
    scores = {k: mae_macro(P, _prevoir_origines(model, P, k, parts)) for k in KAPPAS}
    model["kappa"] = min(scores, key=scores.get)
    return model


def prevoir(model, P):
    return _prevoir_origines(model, P, model["kappa"])


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(prevoir(model, P), P)
