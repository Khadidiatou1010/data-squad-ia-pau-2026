from pathlib import Path
import joblib
import numpy as np
import features as ft


def load_model():
    model = joblib.load(Path(__file__).resolve().parent / "model.joblib")
    # une origine à la fois : lancer 31 fils de calcul à chaque appel coûte plus cher qu'il ne rapporte
    model["est"].set_params(randomforestregressor__n_jobs=1)
    return model


def predict(model, history_df, target_efc):
    x, soh_cu, efc_cu = ft.resume(history_df[ft.COLS].to_numpy(dtype=float))
    cible = np.asarray(target_efc, dtype=float)
    X, _ = ft.matrice(x, soh_cu, efc_cu, cible, model["k"], model["prior"])
    pred = soh_cu + np.minimum(model["est"].predict(X), 0.0)        # une batterie ne rajeunit pas
    ordre = np.argsort(cible, kind="stable")
    pred[ordre] = np.minimum.accumulate(pred[ordre])                # ni ne remonte avec l'horizon
    return np.nan_to_num(pred, nan=soh_cu)
