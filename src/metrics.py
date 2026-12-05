"""Métriques d'évaluation de l'équipe, calculées sur le tableau des paires (origine, cible).

Le tableau vient de evaluate_cells(..., return_pairs=True) ou de experiments.evaluate_pairs().
Colonnes attendues : cell_id, domain_id, horizon, efc_depuis_cu, y_true, y_pred [, y_low, y_high].

- mae_macro : la métrique officielle (MAE par cellule, puis moyenne des cellules).
- Les autres métriques servent l'axe 2 du sujet (« bonnes métriques pour une batterie d'avion ») :
  erreur par corpus, par horizon, selon l'ancienneté du dernier check-up, pire cellule, biais et part
  de prévisions trop optimistes (SoH surestimé : le cas dangereux en aviation), couverture des intervalles.
"""
import numpy as np
import pandas as pd

HORIZON_BINS = [0, 50, 100, 200, 400, 800, 1600, np.inf]
HORIZON_LABELS = ["≤50", "50-100", "100-200", "200-400", "400-800", "800-1600", ">1600"]
CU_BINS = [-np.inf, 10, 25, 50, 100, np.inf]
CU_LABELS = ["≤10", "10-25", "25-50", "50-100", ">100"]


def _err(pairs):
    return (pairs["y_pred"] - pairs["y_true"]).to_numpy()


def mae_par_cellule(pairs: pd.DataFrame) -> pd.Series:
    return (pairs["y_pred"] - pairs["y_true"]).abs().groupby(pairs["cell_id"]).mean()


def mae_macro(pairs: pd.DataFrame) -> float:
    """Métrique officielle, en points de SoH."""
    return float(mae_par_cellule(pairs).mean())


def mae_par_corpus(pairs: pd.DataFrame) -> pd.Series:
    """Comme le rapport officiel : MAE par cellule, puis moyenne des cellules de chaque corpus."""
    per_cell = pairs.assign(e=(pairs["y_pred"] - pairs["y_true"]).abs()).groupby(["domain_id", "cell_id"])["e"].mean()
    return per_cell.groupby(level=0).mean()


def _macro_par_classe(pairs, col, bins, labels):
    cls = pd.cut(pairs[col], bins=bins, labels=labels)
    e = (pairs["y_pred"] - pairs["y_true"]).abs()
    per_cell = e.groupby([cls, pairs["cell_id"]], observed=True).mean()
    out = per_cell.groupby(level=0, observed=True).agg(["mean", "count"])
    out.columns = ["mae_macro", "n_cellules"]
    return out


def mae_par_horizon(pairs: pd.DataFrame) -> pd.DataFrame:
    """L'erreur grandit-elle avec l'horizon ? Où se joue le score ?"""
    return _macro_par_classe(pairs, "horizon", HORIZON_BINS, HORIZON_LABELS)


def mae_par_anciennete_cu(pairs: pd.DataFrame) -> pd.DataFrame:
    """Erreur selon le nombre d'EFC écoulés depuis le dernier check-up à l'origine."""
    return _macro_par_classe(pairs, "efc_depuis_cu", CU_BINS, CU_LABELS)


def pires_cellules(pairs: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    m = mae_par_cellule(pairs).sort_values(ascending=False).head(k)
    dom = pairs.groupby("cell_id")["domain_id"].first()
    return pd.DataFrame({"mae": m, "domain_id": dom.reindex(m.index)})


def biais(pairs: pd.DataFrame) -> dict:
    """Biais moyen (prédit − vrai) et part des prévisions trop optimistes (SoH surestimé)."""
    e = _err(pairs)
    return {
        "biais_moyen": float(np.mean(e)),
        "part_optimiste": float(np.mean(e > 0)),
        "part_optimiste_>1pt": float(np.mean(e > 1.0)),
        "surestimation_moyenne": float(np.mean(np.clip(e, 0, None))),
    }


def couverture(pairs: pd.DataFrame, cible: float = 0.90) -> dict:
    """Part des vraies valeurs dans [y_low, y_high] et largeur moyenne. Vide si pas d'intervalle."""
    if not {"y_low", "y_high"} <= set(pairs.columns):
        return {}
    inside = (pairs["y_true"] >= pairs["y_low"]) & (pairs["y_true"] <= pairs["y_high"])
    return {"couverture": float(inside.mean()), "couverture_cible": cible,
            "largeur_moyenne": float((pairs["y_high"] - pairs["y_low"]).mean())}


def resume(pairs: pd.DataFrame) -> dict:
    """Une ligne de synthèse pour le tableau des résultats."""
    abs_e = np.abs(_err(pairs))
    per_cell = mae_par_cellule(pairs)
    out = {
        "mae_macro": mae_macro(pairs),
        "mae_micro": float(abs_e.mean()),
        "erreur_p90": float(np.quantile(abs_e, 0.9)),
        "mae_pire_cellule": float(per_cell.max()),
        "mae_mediane_cellules": float(per_cell.median()),
        "n_cellules": int(per_cell.size),
        "n_paires": int(len(pairs)),
    }
    out.update(biais(pairs))
    out.update(couverture(pairs))
    for dom, v in mae_par_corpus(pairs).items():
        out[f"mae_{dom}"] = float(v)
    return out
