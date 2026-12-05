"""Outils partagés par les modèles (le « _ » du nom empêche qu'il soit pris pour un modèle).

Règle d'or : à une origine, un modèle ne voit que les 27 colonnes de l'historique (FEATURES). La cible
soh_pct n'est utilisée qu'à l'entraînement, comme valeur à prédire, jamais comme variable d'entrée.

- points_cu(hist)     : les check-ups connus (EFC, SoH mesuré), un point par check-up.
- etat(hist)          : résumé de la cellule à l'origine (dernier SoH mesuré, pentes, conditions d'usage).
- paires(train_df)    : rejoue le protocole officiel sur les cellules d'entraînement et fabrique des
                        exemples (état à l'origine, EFC cible, vrai SoH cible) pour apprendre.
- table_prediction()  : la même table, pour une seule origine, au moment de prédire.
- monotone()          : impose une prévision qui ne remonte pas avec l'horizon et part du dernier SoH mesuré.
"""
import numpy as np
import pandas as pd

from src.data import (COL_CELL, COL_EFC, COL_EFC_LAST_CU, COL_INDEX, COL_SOH_LAST_CU, COL_TARGET,
                      FEATURES)

EXOG = ["t_mean", "t_max", "soc_mean", "soc_std", "i_rms", "rest_fraction", "duration_hours"]
CUMUL = ["hot_hours_cumulative", "cold_hours_cumulative", "high_soc_hours_cumulative",
         "high_c_rate_hours_cumulative"]
FENETRE = 64          # lignes récentes résumant les conditions d'usage actuelles
STRIDE_CIBLE = 8      # comme le serveur


def _nanmean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def points_cu(hist):
    """Check-ups connus dans l'historique : tableaux (EFC du CU, SoH mesuré), un point par CU."""
    e = hist[COL_EFC_LAST_CU].to_numpy(float)
    s = hist[COL_SOH_LAST_CU].to_numpy(float)
    ok = np.isfinite(e) & np.isfinite(s)
    if not ok.any():
        return np.empty(0), np.empty(0)
    e, s = e[ok], s[ok]
    nouveau = np.r_[True, (np.diff(e) != 0) | (np.diff(s) != 0)]
    e, s = e[nouveau], s[nouveau]
    # un seul point par EFC (le plus récent) et EFC croissant
    _, idx = np.unique(e[::-1], return_index=True)
    idx = np.sort(len(e) - 1 - idx)
    return e[idx], s[idx]


def pente(e, s, derniers=None):
    """Perte de SoH par EFC (positive = dégradation), droite des moindres carrés sur les CU."""
    if derniers:
        e, s = e[-derniers:], s[-derniers:]
    if len(e) < 2 or np.ptp(e) <= 1e-9:
        return np.nan
    return float(-np.polyfit(e, s, 1)[0])


def conditions(df_rows):
    """Conditions d'usage moyennes sur un ensemble de lignes (température, SoC, courant, repos)."""
    d = {c: _nanmean(df_rows[c]) for c in EXOG}
    d["inv_T"] = _nanmean(1.0 / (df_rows["t_mean"].to_numpy(float) + 273.15))
    return d


def etat(hist):
    """Résumé de la cellule à l'origine (dernière ligne de hist). Renvoie un dict."""
    e, s = points_cu(hist)
    last = hist.iloc[-1]
    efc_now = float(last[COL_EFC])
    soh0, efc0 = (float(s[-1]), float(e[-1])) if len(e) else (100.0, 0.0)   # avant tout CU : neuve
    d = {"soh0": soh0, "efc0": efc0, "efc_now": efc_now, "n_cu": len(e),
         "span_cu": float(np.ptp(e)) if len(e) else 0.0,
         "pente_tout": pente(e, s), "pente_3": pente(e, s, 3), "pente_5": pente(e, s, 5),
         "age_par_efc": float(last["age_days"]) / max(efc_now, 1.0),
         "sqrt_age": float(np.sqrt(max(float(last["age_days"]), 0.0))) if np.isfinite(last["age_days"]) else np.nan,
         "cu_e": e, "cu_s": s}
    rec = conditions(hist.iloc[-FENETRE:])
    d.update({f"{k}_recent": v for k, v in rec.items()})
    d.update({f"{k}_cellule": v for k, v in conditions(hist).items()})
    for c in CUMUL:
        v = float(last[c])
        d[f"{c}_par_efc"] = v / max(efc_now, 1.0) if np.isfinite(v) else np.nan
    return d


def _ajoute_horizons(P):
    P["h_cu"] = P["efc_cible"] - P["efc0"]          # EFC depuis le dernier SoH mesuré
    P["h_or"] = P["efc_cible"] - P["efc_now"]       # EFC depuis l'origine
    # temps qui va s'écouler jusqu'à la cible (jours), estimé au rythme jours/EFC de la cellule :
    # vieillissement calendaire à venir (croissance de la SEI, en √temps)
    P["delta_age_cible"] = P["h_or"] * P["age_par_efc"]
    P["sqrt_age_cible"] = np.sqrt((P["sqrt_age"] ** 2 + P["delta_age_cible"]).clip(lower=0))
    return P


def paires(train_df, pas_origine=16, max_cibles=25, seed=0):
    """Exemples d'apprentissage : on rejoue le protocole officiel sur les cellules d'entraînement.

    Une ligne = (état à l'origine, EFC cible, vrai SoH à la cible, cellule, identifiant d'origine).
    pas_origine=16 au lieu de 8 et max_cibles cibles tirées au hasard par origine, pour aller vite.
    """
    rng = np.random.default_rng(seed)
    rows, oid = [], 0
    for cid, g in train_df.sort_values([COL_CELL, COL_INDEX]).groupby(COL_CELL, sort=False):
        g = g.reset_index(drop=True)
        efc = g[COL_EFC].to_numpy(float)
        y = g[COL_TARGET].to_numpy(float)
        X = g[FEATURES]
        for o in range(0, len(g), pas_origine):
            tgt = np.arange(o + STRIDE_CIBLE, len(g), STRIDE_CIBLE)
            tgt = tgt[(efc[tgt] > efc[o]) & np.isfinite(y[tgt])]
            if not tgt.size:
                continue
            if len(tgt) > max_cibles:
                tgt = np.sort(rng.choice(tgt, max_cibles, replace=False))
            st = etat(X.iloc[: o + 1])
            for t in tgt:
                rows.append({**st, "cell_id": cid, "oid": oid, "efc_cible": efc[t], "y": y[t]})
            oid += 1
    return _ajoute_horizons(pd.DataFrame(rows))


def table_prediction(hist, target_efc):
    """Même structure que paires(), pour une origine : une ligne par EFC cible."""
    st = etat(hist)
    target_efc = np.asarray(target_efc, float)
    P = pd.DataFrame([st] * len(target_efc))
    P["efc_cible"] = target_efc
    P["oid"] = 0
    return _ajoute_horizons(P)


def monotone(pred, P):
    """Contrainte physique : le SoH prévu ne remonte pas quand l'EFC cible augmente et ne dépasse pas
    le dernier SoH mesuré (+0,5 point de tolérance pour le bruit de mesure)."""
    pred = np.minimum(np.asarray(pred, float), P["soh0"].to_numpy(float) + 0.5)
    ordre = np.argsort(P["efc_cible"].to_numpy(float), kind="stable")
    out = pred.copy()
    out[ordre] = np.minimum.accumulate(pred[ordre])
    return out


def mae_macro(P, pred):
    """MAE par cellule puis moyenne sur les cellules (la métrique officielle), sur des paires."""
    err = np.abs(np.asarray(pred, float) - P["y"].to_numpy(float))
    return float(pd.Series(err).groupby(P["cell_id"].to_numpy()).mean().mean())


def pente_population(train_df):
    """Pente médiane des cellules d'entraînement, calculée sur leurs check-ups (robuste)."""
    pentes = []
    for _, g in train_df.sort_values([COL_CELL, COL_INDEX]).groupby(COL_CELL, sort=False):
        p = pente(*points_cu(g))
        if np.isfinite(p):
            pentes.append(p)
    return float(np.median(pentes)) if pentes else 0.02
