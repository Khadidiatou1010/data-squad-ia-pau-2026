"""Régression Elastic Net sur la perte de SoH (ΔSoH = SoH_cible − SoH_dernier_CU).

Combine deux pénalités sur les coefficients β :
    min_{β0, β}  1/(2n) ||Δy − β0 − Z·β||_2^2  +  α · [ ρ ||β||_1 + (1 − ρ)/2 ||β||_2^2 ]
- La pénalité L1 (ρ ||β||_1) annule automatiquement les variables redondantes ou bruitées
  (sélection de variables entre pentes récentes, conditions thermiques, courant, SoC et cumulés).
- La pénalité L2 ((1 − ρ)/2 ||β||_2^2) stabilise l'estimation face à la forte colinéarité entre
  les variables d'usage (par ex. t_mean, t_max et hot_hours_cumulative).

Les hyperparamètres (α, ρ) sont sélectionnés par validation croisée groupée par cellule (GroupKFold)
sur les paires (origine, cible) d'entraînement, garantissant l'absence de fuite entre cellules.
Seules les valeurs MESURÉES (soh_last_cu) sont utilisées comme historique, jamais soh_pct.
"""
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold

from src.models._commun import mae_macro, monotone, paires, table_prediction

# grille réduite (12 combinaisons × 3 groupes au lieu de 35 × 5) : sinon des heures sur les vraies données
ALPHAS = [1e-3, 1e-2, 5e-2, 1e-1]
L1_RATIOS = [0.2, 0.5, 0.9]


def _construire_matrice(P):
    """Construit la matrice de variables explicatives et d'interactions physiques avec l'horizon."""
    h_cu = np.clip(P["h_cu"].to_numpy(float), 0.0, None)
    efc0 = np.clip(P["efc0"].to_numpy(float), 0.0, None)
    d_sqrt = np.sqrt(efc0 + h_cu) - np.sqrt(efc0)

    cols_base = [
        "soh0", "efc0", "h_cu", "span_cu", "n_cu",
        "pente_3", "pente_5", "pente_tout",
        "t_mean_recent", "t_max_recent", "soc_mean_recent", "soc_std_recent", "i_rms_recent", "rest_fraction_recent",
        "hot_hours_cumulative_par_efc", "cold_hours_cumulative_par_efc",
        "high_soc_hours_cumulative_par_efc", "high_c_rate_hours_cumulative_par_efc",
    ]
    feats = [h_cu, d_sqrt]
    for c in cols_base:
        if c in P.columns:
            feats.append(P[c].to_numpy(float))

    # Interactions physiques : vitesse × horizon h_cu (la perte est proportionnelle à vitesse × ΔEFC)
    for col_vitesse in ["pente_3", "pente_5", "pente_tout"]:
        if col_vitesse in P.columns:
            v = np.clip(np.nan_to_num(P[col_vitesse].to_numpy(float), nan=0.0), 0.0, None)
            feats.append(v * h_cu)

    for col_stress in ["t_mean_recent", "soc_mean_recent", "i_rms_recent"]:
        if col_stress in P.columns:
            s = np.nan_to_num(P[col_stress].to_numpy(float), nan=0.0)
            feats.append(s * h_cu)

    return np.column_stack(feats)


def fit(train_df, P=None):
    P = paires(train_df) if P is None else P.copy()
    X = _construire_matrice(P)
    y = (P["y"] - P["soh0"]).to_numpy(float)

    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)

    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    Z = (X - mu) / sd

    groups = P["cell_id"].to_numpy() if "cell_id" in P.columns else np.arange(len(P))
    n_splits = min(3, len(np.unique(groups)))

    best_score = np.inf
    best_params = (1e-3, 0.5)

    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for alpha in ALPHAS:
            for l1_ratio in L1_RATIOS:
                preds_oof = np.zeros(len(P), dtype=float)
                for tr_idx, va_idx in gkf.split(Z, y, groups):
                    reg = ElasticNet(
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        max_iter=3000,
                        random_state=42,
                    )
                    reg.fit(Z[tr_idx], y[tr_idx])
                    preds_oof[va_idx] = P["soh0"].to_numpy(float)[va_idx] + np.clip(reg.predict(Z[va_idx]), None, 0.0)
                score = mae_macro(P, preds_oof)
                if score < best_score:
                    best_score = score
                    best_params = (alpha, l1_ratio)

    reg_final = ElasticNet(
        alpha=best_params[0],
        l1_ratio=best_params[1],
        max_iter=5000,
        random_state=42,
    )
    reg_final.fit(Z, y)

    return {
        "reg": reg_final,
        "med": med,
        "mu": mu,
        "sd": sd,
        "alpha": best_params[0],
        "l1_ratio": best_params[1],
    }


def prevoir(model, P):
    X = _construire_matrice(P)
    X = np.where(np.isfinite(X), X, model["med"])
    Z = (X - model["mu"]) / model["sd"]
    delta_pred = np.clip(model["reg"].predict(Z), None, 0.0)
    return P["soh0"].to_numpy(float) + delta_pred


def predict(model, history_df, target_efc):
    P = table_prediction(history_df, target_efc)
    return monotone(prevoir(model, P), P)
