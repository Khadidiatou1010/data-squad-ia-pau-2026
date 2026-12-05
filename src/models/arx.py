"""ARX : modèle autorégressif à variables exogènes, sur la suite des check-ups.

On travaille sur la VITESSE de dégradation entre deux check-ups consécutifs :
    r_k = (SoH_{k−1} − SoH_k) / (EFC_k − EFC_{k−1})          (points de SoH perdus par EFC)
et on la prédit à partir de son propre passé (partie autorégressive) et des conditions d'usage
pendant l'intervalle (partie exogène) :
    r_k = c + φ1·r_{k−1} + φ2·r_{k−2} + γ1·SoH_{k−1} + γ2·EFC_{k−1} + β·x_k + ε_k
x_k = température moyenne et max, SoC moyen et dispersion, courant efficace, part de repos, durée
des lignes, heures passées chaud / froid / SoC élevé / fort courant par EFC.
Coefficients estimés par régression Ridge sur les intervalles de toutes les cellules d'entraînement
(pondérée par la longueur de l'intervalle, la vitesse étant plus fiable sur un long intervalle).

Prévision : on avance pas à pas (pas = écart habituel entre check-ups de la cellule) à partir du
dernier SoH mesuré, en réinjectant chaque vitesse prédite comme retard suivant ; les conditions
futures sont supposées égales aux conditions récentes. On lit ensuite le SoH aux EFC demandés.

Seules les valeurs MESURÉES (soh_last_cu) sont utilisées comme passé, jamais soh_pct : soh_pct est
interpolée avec des check-ups futurs, l'utiliser donnerait des scores trop beaux et faux.
"""
import numpy as np
import pandas as pd

from src.data import COL_CELL, COL_EFC, COL_INDEX, FEATURES
from src.models._commun import CUMUL, EXOG, FENETRE, monotone, points_cu, table_prediction

N_PAS_MAX = 300


def exog_lignes(rows):
    """Conditions d'usage sur un ensemble de lignes : moyennes + heures de stress par EFC."""
    X = rows[EXOG].to_numpy(float)
    moy = [np.nanmean(c) if np.isfinite(c).any() else np.nan for c in X.T]
    efc = rows[COL_EFC].to_numpy(float)
    d_efc = efc[-1] - efc[0] if len(efc) > 1 else np.nan
    cum = []
    for c in CUMUL:
        v = rows[c].to_numpy(float)
        cum.append((v[-1] - v[0]) / d_efc if (len(v) > 1 and d_efc and d_efc > 0) else np.nan)
    return moy + cum


def _retards(e, s, rmin, rmax):
    """Vitesses entre CU consécutifs (dernières en fin de tableau), bornées."""
    if len(e) < 2:
        return np.empty(0)
    de = np.diff(e)
    r = np.where(de > 0.5, -np.diff(s) / np.where(de > 0, de, 1), np.nan)
    return np.clip(r, rmin, rmax)


def fit(train_df):
    lignes, cibles, poids, pas = [], [], [], []
    for _, g in train_df.sort_values([COL_CELL, COL_INDEX]).groupby(COL_CELL, sort=False):
        g = g[FEATURES].reset_index(drop=True)
        e, s = points_cu(g)
        if len(e) < 2:
            continue
        pas.extend(np.diff(e)[np.diff(e) > 0.5])
        k = np.searchsorted(e, g[COL_EFC].to_numpy(float), side="left")
        groupes = pd.Series(np.arange(len(g))).groupby(k).indices
        r_all = np.full(len(e), np.nan)
        de = np.diff(e)
        r_all[1:] = np.where(de > 0.5, -np.diff(s) / np.where(de > 0, de, 1), np.nan)
        for j in range(1, len(e)):
            if not np.isfinite(r_all[j]) or j not in groupes:
                continue
            x = exog_lignes(g.iloc[groupes[j]])
            lag1 = r_all[j - 1] if j >= 1 else np.nan
            lag2 = r_all[j - 2] if j >= 2 else np.nan
            lignes.append([lag1, lag2, s[j - 1], e[j - 1] / 1000.0] + x)
            cibles.append(r_all[j])
            poids.append(de[j - 1])
    X, y, w = np.array(lignes, float), np.array(cibles, float), np.array(poids, float)
    rmin, rmax = np.quantile(y, [0.01, 0.99])
    y = np.clip(y, rmin, rmax)
    X[:, 0:2] = np.clip(X[:, 0:2], rmin, rmax)
    r_pop = float(np.median(y))
    X[:, 0:2] = np.where(np.isfinite(X[:, 0:2]), X[:, 0:2], r_pop)      # retards manquants
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = (X - mu) / sd
    w = np.clip(w, 0, np.quantile(w, 0.95))
    lam = 3.0                                                     # Ridge pondérée, forme fermée
    A = np.c_[np.ones(len(Z)), Z]
    R = lam * np.eye(A.shape[1]); R[0, 0] = 0
    coef = np.linalg.solve(A.T @ (A * w[:, None]) + R, A.T @ (w * y))
    return {"coef": coef, "med": med, "mu": mu, "sd": sd, "rmin": float(rmin), "rmax": float(rmax),
            "r_pop": r_pop, "pas": float(np.median(pas)) if pas else 20.0}


def _vitesse(model, x):
    x = np.where(np.isfinite(x), x, model["med"])
    z = (x - model["mu"]) / model["sd"]
    return float(np.clip(model["coef"][0] + z @ model["coef"][1:], 0.0, model["rmax"]))


def prevoir(model, history_df, target_efc):
    e, s = points_cu(history_df)
    soh0, efc0 = (float(s[-1]), float(e[-1])) if len(e) else (100.0, 0.0)
    r = _retards(e, s, model["rmin"], model["rmax"])
    r = r[np.isfinite(r)]
    lag1 = r[-1] if len(r) >= 1 else model["r_pop"]
    lag2 = r[-2] if len(r) >= 2 else model["r_pop"]
    x_exo = np.array(exog_lignes(history_df.iloc[-FENETRE:]), float)
    de = np.diff(e)
    pas = float(np.median(de[de > 0.5])) if (de > 0.5).any() else model["pas"]
    fin = float(np.max(target_efc))
    pas = max(pas, (fin - efc0) / N_PAS_MAX, 1e-3)
    E, S = [efc0], [soh0]
    while E[-1] < fin:
        v = _vitesse(model, np.r_[lag1, lag2, S[-1], E[-1] / 1000.0, x_exo])
        E.append(E[-1] + pas)
        S.append(S[-1] - v * pas)
        lag1, lag2 = v, lag1
    return np.interp(np.asarray(target_efc, float), E, S)


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(prevoir(model, history_df, target_efc), P)
