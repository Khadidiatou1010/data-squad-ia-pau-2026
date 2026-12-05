"""Briques LightGBM communes à gbm_delta, hybride (le « _ » : ce n'est pas un modèle à lui seul)."""
import lightgbm as lgb
import numpy as np

from src.models._commun import CUMUL

COND = ["t_mean", "t_max", "soc_mean", "soc_std", "i_rms", "rest_fraction", "duration_hours", "inv_T"]
VARIABLES = (["soh0", "efc0", "efc_now", "n_cu", "span_cu", "pente_tout", "pente_3", "pente_5", "age_par_efc",
              "sqrt_age", "delta_age_cible", "sqrt_age_cible"]
             + [f"{c}_recent" for c in COND] + [f"{c}_cellule" for c in COND]
             + [f"{c}_par_efc" for c in CUMUL] + ["h_cu", "h_or", "base"])

PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=0, deterministic=True, force_col_wise=True)
N_ARBRES = 800


def entrainer(P, cible, monotone_horizon=True):
    """GBM sur les paires P. Poids 1/(nb de paires de la cellule) : chaque cellule compte autant,
    comme dans la MAE_macro. monotone_horizon : la cible ne peut que baisser quand l'horizon grandit."""
    X = P[VARIABLES].to_numpy(float)
    n_par_cellule = P.groupby("cell_id")["cell_id"].transform("size").to_numpy(float)
    params = dict(PARAMS)
    if monotone_horizon:
        # LightGBM refuse la monotonie avec la perte L1 : on prend Huber, quasi L1 au-delà d'1 point
        params.update(objective="huber", alpha=1.0)
        params["monotone_constraints"] = [-1 if v in ("h_cu", "h_or", "delta_age_cible") else 0
                                          for v in VARIABLES]
    ds = lgb.Dataset(X, label=np.asarray(cible, float), weight=1.0 / n_par_cellule,
                     feature_name=VARIABLES, free_raw_data=False)
    return lgb.train(params, ds, num_boost_round=N_ARBRES)


def appliquer(booster, P):
    return booster.predict(P[VARIABLES].to_numpy(float))
