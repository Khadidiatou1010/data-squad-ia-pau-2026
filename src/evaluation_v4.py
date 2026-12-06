"""Évaluation complète de la forêt V4 (et comparaison à V1 et M3) — rôle A.

Mêmes analyses que notebooks/A_evaluation.ipynb (branche a-evaluation), mais pour notre modèle final, et sans dépendre de
src/metrics.py ni src/experiments.py (pour marcher aussi sur main) :
  - métriques détaillées (MAE macro/micro, P90, pire cellule, biais, part optimiste) ;
  - erreur par horizon, par ancienneté du dernier check-up, par corpus ; pires cellules ;
  - trajectoires prévues sur quelques cellules ;
  - intervalles de prédiction conformes (et leur couverture réelle) ;
  - transfert vers un corpus jamais vu (leave-one-corpus-out) ;
  - fréquence des check-ups (un CU sur k).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import foret_4versions as F
from src.data import (COL_CELL, COL_DOMAIN, COL_EFC_LAST_CU, COL_HAS_CU, COL_INDEX, COL_SOH_LAST_CU,
                      domain_folds)

VERSIONS_EVAL = {k: F.VERSIONS[k] for k in ("V1_actuelle", "V4_V3_plus_M3")}
MODELES = ["V4_V3_plus_M3", "V1_actuelle", "M3_seul"]

HORIZON_BINS = [0, 100, 250, 500, 1000, 2000, np.inf]
HORIZON_LABELS = ["0-100", "100-250", "250-500", "500-1000", "1000-2000", "2000+"]
CU_BINS = [-np.inf, 0, 50, 100, 200, 400, np.inf]
CU_LABELS = ["juste après un CU", "1-50", "50-100", "100-200", "200-400", "400+"]


def paires_validation(df, n_splits=5, pas_origine_test=8, decoupage=None, verbose=True):
    """Paires (origine, cible) de test, avec la prévision de V1, V4 et M3 seul."""
    paires, _ = F.experience(df, n_splits, versions=VERSIONS_EVAL, verbose=verbose,
                             pas_origine_test=pas_origine_test, decoupage=decoupage)
    garde = ["cell_id", "domain_id", "groupe", "origine", "efc_origine", "efc_cible", "efc_depuis_cu",
             "soh_dernier_cu", "y"] + [f"pred_{m}" for m in MODELES]
    p = paires[garde].copy()
    p["horizon"] = p["efc_cible"] - p["efc_origine"]
    return p


# ------------------------------------------------------------------------------ métriques
def _par_cellule(p, m):
    return (p[f"pred_{m}"] - p["y"]).abs().groupby(p["cell_id"]).mean()


def resume(p):
    lignes = {}
    for m in MODELES:
        e = p[f"pred_{m}"] - p["y"]
        pc = _par_cellule(p, m)
        lignes[m] = {"MAE_macro": pc.mean(), "MAE_micro": e.abs().mean(),
                     "MAE_mediane_cellules": pc.median(), "erreur_P90": e.abs().quantile(0.9),
                     "pire_cellule": pc.max(), "biais_moyen": e.mean(), "part_optimiste": (e > 0).mean(),
                     "part_optimiste_>1pt": (e > 1).mean(), "surestimation_moyenne": e.clip(lower=0).mean(),
                     "n_cellules": pc.size, "n_paires": len(p)}
    return pd.DataFrame(lignes)


def mae_macro_par_classe(p, col, bins, labels):
    """MAE_macro par classe : MAE par cellule dans la classe, puis moyenne sur les cellules."""
    cls = pd.cut(p[col], bins=bins, labels=labels)
    out = {}
    for m in MODELES:
        e = (p[f"pred_{m}"] - p["y"]).abs()
        out[m] = e.groupby([cls, p["cell_id"]], observed=True).mean().groupby(level=0, observed=True).mean()
    res = pd.DataFrame(out)
    res["n_cellules"] = p.groupby(cls, observed=True)["cell_id"].nunique()
    res["n_paires"] = p.groupby(cls, observed=True).size()
    return res


def par_horizon(p):
    return mae_macro_par_classe(p, "horizon", HORIZON_BINS, HORIZON_LABELS)


def par_anciennete_cu(p):
    return mae_macro_par_classe(p, "efc_depuis_cu", CU_BINS, CU_LABELS)


def par_corpus(p):
    dom = p.groupby("cell_id")["domain_id"].first()
    res = pd.DataFrame({m: _par_cellule(p, m).groupby(dom).mean() for m in MODELES})
    res["n_cellules"] = dom.value_counts()
    return res


def pires_cellules(p, k=8, m="V4_V3_plus_M3"):
    pc = pd.DataFrame({x: _par_cellule(p, x) for x in MODELES})
    pc["domain_id"] = p.groupby("cell_id")["domain_id"].first()
    pc["n_paires"] = p.groupby("cell_id").size()
    return pc.sort_values(m, ascending=False).head(k)


# ------------------------------------------------------------------------------ intervalles conformes
NIVEAUX = {"50 %": (0.25, 0.75), "80 %": (0.10, 0.90), "90 %": (0.05, 0.95)}


def quantiles_conformes(p, m="V4_V3_plus_M3"):
    """Quantiles de l'erreur (vrai − prévu) par tranche d'horizon, mesurés sur des cellules jamais vues."""
    e = p["y"] - p[f"pred_{m}"]
    t = pd.cut(p["horizon"], HORIZON_BINS, labels=HORIZON_LABELS)
    qs = sorted({q for a, b in NIVEAUX.values() for q in (a, b)})
    tab = e.groupby(t, observed=True).quantile(qs).unstack()
    tab.columns = [f"q{int(round(q * 100)):02d}" for q in qs]
    tab["horizon_milieu"] = [50, 175, 375, 750, 1500, 3000][: len(tab)]
    return tab.reset_index().rename(columns={"horizon": "tranche"})


def couverture_croisee(p, m="V4_V3_plus_M3"):
    """Couverture HONNÊTE : les quantiles sont appris sur les 4 autres groupes de cellules, testés sur le 5e."""
    lignes = []
    for niveau, (a, b) in NIVEAUX.items():
        dedans, largeur = [], []
        for g in sorted(p["groupe"].unique()):
            cal, te = p[p["groupe"] != g], p[p["groupe"] == g]
            q = quantiles_conformes(cal, m)
            x = np.interp(te["horizon"], q["horizon_milieu"], q[f"q{int(a * 100):02d}"])
            y = np.interp(te["horizon"], q["horizon_milieu"], q[f"q{int(b * 100):02d}"])
            lo, hi = te[f"pred_{m}"] + x, te[f"pred_{m}"] + y
            dedans.append(((te["y"] >= lo) & (te["y"] <= hi)).to_numpy())
            largeur.append((hi - lo).to_numpy())
        lignes.append({"niveau": niveau, "couverture_observee": np.concatenate(dedans).mean(),
                       "largeur_moyenne": np.concatenate(largeur).mean()})
    return pd.DataFrame(lignes)


# ------------------------------------------------------------------------------ trajectoires
SEUIL_FIN_DE_VIE = 80.0


def trajectoires(df, p, cellule, origines=3, m="V4_V3_plus_M3", soh_min=85.0):
    """Données pour tracer : vraie courbe de la cellule et prévisions depuis quelques origines.

    Les origines sont choisies AVANT la fin de vie : seulement celles où le dernier check-up connu
    est au-dessus de `soh_min` (85 % par défaut). Prévoir depuis une cellule déjà sous 80 % n'a pas
    de sens pour Daher : la batterie est déjà « morte ». Si une cellule n'a aucune origine au-dessus
    du seuil, on prend ses premières origines.
    """
    g = df[df[COL_CELL] == cellule].sort_values(COL_INDEX)
    pc = p[p["cell_id"] == cellule]
    par_origine = pc.groupby("origine")["soh_dernier_cu"].first()
    os_ = sorted(par_origine[par_origine >= soh_min].index)
    if len(os_) < origines:
        os_ = sorted(par_origine.index)[: max(origines, 1)]
    choix = sorted({os_[int(i)] for i in np.linspace(0, len(os_) - 1, origines + 2)[1:-1]}) if origines > 1 \
        else [os_[len(os_) // 2]]
    return g, {o: pc[pc["origine"] == o].sort_values("efc_cible") for o in choix}


def efc_fin_de_vie(efc, soh, seuil=SEUIL_FIN_DE_VIE):
    """Premier EFC où une courbe passe sous le seuil de fin de vie (interpolation linéaire), sinon None."""
    efc, soh = np.asarray(efc, float), np.asarray(soh, float)
    sous = np.nonzero(soh < seuil)[0]
    if not sous.size:
        return None
    i = sous[0]
    if i == 0:
        return float(efc[0])
    e0, e1, s0, s1 = efc[i - 1], efc[i], soh[i - 1], soh[i]
    return float(e0 + (s0 - seuil) / (s0 - s1) * (e1 - e0)) if s0 != s1 else float(e1)


# ------------------------------------------------------------------------------ transfert et fréquence
def transfert_corpus(df, pas_origine_test=32):
    """Leave-one-corpus-out : entraîne sur 2 corpus, teste sur le 3e (corpus jamais vu)."""
    folds = list(domain_folds(df))
    p = paires_validation(df, pas_origine_test=pas_origine_test, decoupage=folds, verbose=False)
    lignes = []
    for d, g in p.groupby("domain_id"):
        lignes.append({"corpus_teste": d, "n_cellules_test": g["cell_id"].nunique(),
                       **{m: _par_cellule(g, m).mean() for m in MODELES}})
    return pd.DataFrame(lignes)


def raréfier_cu(df, un_sur=2):
    """Simule des check-ups k fois plus rares : ne garde qu'un CU sur k (le 1er est toujours gardé).
    soh_last_cu / EFC_last_cu deviennent ceux du dernier CU conservé ; la cible ne change pas.
    (Même logique que thin_checkups de src/experiments.py, branche a-evaluation.)"""
    if un_sur <= 1:
        return df.copy()
    out = df.sort_values([COL_CELL, COL_INDEX]).copy()
    cle = out[COL_EFC_LAST_CU].fillna(-1.0)
    nouveau = cle.ne(cle.groupby(out[COL_CELL]).shift()).astype(int)
    eid = nouveau.groupby(out[COL_CELL]).cumsum() - 1
    garde = (eid // un_sur) * un_sur
    premier = out.assign(_eid=eid).groupby([COL_CELL, "_eid"])[[COL_SOH_LAST_CU, COL_EFC_LAST_CU]].first()
    idx = pd.MultiIndex.from_arrays([out[COL_CELL], garde])
    out[COL_SOH_LAST_CU] = premier[COL_SOH_LAST_CU].reindex(idx).to_numpy()
    out[COL_EFC_LAST_CU] = premier[COL_EFC_LAST_CU].reindex(idx).to_numpy()
    out[COL_HAS_CU] = out[COL_EFC_LAST_CU].notna()
    return out


def frequence_cu(df, un_sur=(1, 2, 3, 4), pas_origine_test=32, verbose=True):
    lignes = []
    for k in un_sur:
        p = paires_validation(raréfier_cu(df, k), pas_origine_test=pas_origine_test, verbose=False)
        lignes.append({"un_cu_sur": k, "efc_depuis_cu_median": p["efc_depuis_cu"].median(),
                       **{m: _par_cellule(p, m).mean() for m in MODELES}})
        if verbose:
            print(lignes[-1])
    return pd.DataFrame(lignes)
