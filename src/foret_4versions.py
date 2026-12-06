"""Forêt aléatoire en 4 versions — expérience « feature engineering » de Data Squad (rôle A).

Question : est-ce que les variables physiques de B (et la prévision du modèle M3 de B) améliorent
la forêt aléatoire soumise le samedi à 20h ?

    V1  « actuelle »        : les 37 variables de la forêt soumise (features.py de C)
    V2  « B seules »        : le bloc « état de la cellule » de V1 + les 16 variables physiques de B
                              (les 24 variables de conditions brutes de V1 sont retirées)
    V3  « actuelle + B »    : V1 + les 16 variables de B
    V4  « V3 + M3 »         : V3 + la prévision du modèle M3 (Kalman de B) donnée comme variable

Même protocole pour les 4 : validation croisée par cellule entière (GroupKFold, 5 groupes),
MAE_macro officielle (origine toutes les 8 lignes, cibles toutes les 8 lignes), mêmes réglages de forêt
que la soumission (60 arbres, max_features 0,5, max_samples 0,25, min_samples_leaf 20).

Ce module ne dépend que de src/data.py (présent sur main) et du dossier notebooks/modeles_physiques :
il marche donc sur main comme sur a-evaluation.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
B_DIR = ROOT / "notebooks" / "modeles_physiques"
if str(B_DIR) not in sys.path:
    sys.path.insert(0, str(B_DIR))          # le dossier a un tiret : on l'importe par son chemin

import model_kalman_lograte as m3            # noqa: E402  (modèle M3 de B)
from physics_features import (OPERANDO_FEATURE_NAMES, extract_causal_state_from_arrays,  # noqa: E402
                              extract_cell_arrays)

from src.data import COL_CELL, COL_DOMAIN, COL_EFC, COL_INDEX, COL_TARGET, cell_folds  # noqa: E402

# ----------------------------------------------------------------------------------------------
# 1. Variables de la forêt soumise (copie fidèle de features.py / src/models/_features_rf.py)
# ----------------------------------------------------------------------------------------------
COLS = ["EFC", "age_days", "soh_last_cu", "EFC_last_cu", "t_mean", "t_max", "soc_mean", "soc_std",
        "i_rms", "rest_fraction", "v_mean", "v_std", "max_rest_hours", "duration_hours",
        "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
        "high_c_rate_hours_cumulative"]
_IDX = {c: i for i, c in enumerate(COLS)}
_MOY = COLS[4:14]
NOMS_ETAT = ["EFC", "age", "efc_par_jour", "soh_cu", "efc_depuis_cu", "nb_cu", "etendue_cu",
             "pente_totale", "pente_recente"]
NOMS_COND = ([m + "_recent" for m in _MOY] + [m + "_vie" for m in _MOY]
             + [c + "_par_efc" for c in COLS[14:]])
NOMS_V1_BASE = NOMS_ETAT + NOMS_COND                      # 9 + 24 = 33 (+ h et perte = 35)
NOMS_HORIZON = ["h", "perte_pente_retrecie"]

# 16 variables physiques de B : les 17 de B moins l'« intercept » (constante = 1, inutile pour un arbre)
NOMS_B = [f"B_{n}" for n in OPERANDO_FEATURE_NAMES[1:]]
NOM_M3 = "M3_baisse_prevue"

K_RETRECI = 800.0
PAS_ORIGINE, PAS_CIBLE, MAX_CIBLES = 16, 8, 30          # paires d'entraînement (comme la soumission)
ORIGIN_STRIDE = TARGET_STRIDE = 8                        # protocole officiel

VERSIONS = {
    "V1_actuelle": NOMS_V1_BASE + NOMS_HORIZON,
    "V2_B_seules": NOMS_ETAT + NOMS_B + NOMS_HORIZON,
    "V3_actuelle_plus_B": NOMS_V1_BASE + NOMS_B + NOMS_HORIZON,
    "V4_V3_plus_M3": NOMS_V1_BASE + NOMS_B + NOMS_HORIZON + [NOM_M3],
}


def resume_v1(a):
    """a : tableau (lignes, COLS) jusqu'à l'origine. Renvoie (33 variables, SoH du dernier CU, EFC du dernier CU)."""
    last = a[-1]
    efc, age = last[_IDX["EFC"]], last[_IDX["age_days"]]
    s, e = a[:, _IDX["soh_last_cu"]], a[:, _IDX["EFC_last_cu"]]
    ok = ~(np.isnan(s) | np.isnan(e))
    s, e = s[ok], e[ok]
    if len(s):
        e_u, pos = np.unique(e, return_index=True)
        s_u = s[pos]
        soh_cu, efc_cu = s_u[-1], e_u[-1]
    else:
        e_u, s_u = np.array([]), np.array([])
        soh_cu, efc_cu = 100.0, 0.0

    def pente(k):
        if len(e_u) < 2:
            return np.nan, 0.0
        i = max(0, len(e_u) - k)
        etendue = e_u[-1] - e_u[i]
        return ((s_u[i] - s_u[-1]) / etendue if etendue > 5 else np.nan), etendue

    totale, etendue = pente(10 ** 9)
    recente, _ = pente(4)
    bloc = a[:, 4:14]
    base = [efc, age, efc / max(age, 0.1), soh_cu, efc - efc_cu, len(e_u), etendue, totale, recente]
    x = np.concatenate([base, bloc[-50:].mean(0), bloc.mean(0), last[14:] / max(efc, 1.0)])
    return x.astype(float), float(soh_cu), float(efc_cu)


def pente_population(df):
    pentes = []
    for _, g in df.groupby(COL_CELL, sort=False):
        e, s = g["EFC_last_cu"].to_numpy(float), g["soh_last_cu"].to_numpy(float)
        ok = np.isfinite(e) & np.isfinite(s)
        e_u, pos = np.unique(e[ok], return_index=True)
        if len(e_u) >= 2 and e_u[-1] - e_u[0] > 5:
            pentes.append(-np.polyfit(e_u, s[ok][pos], 1)[0])
    return float(np.median(pentes)) if pentes else 0.03


def horizon_et_perte(x, efc_cu, efc_cible, prior):
    """h = EFC cible − EFC actuel ; perte = baisse prévue par la pente « rétrécie » (κ = 800)."""
    totale = x[NOMS_V1_BASE.index("pente_totale")]
    etendue = x[NOMS_V1_BASE.index("etendue_cu")]
    if np.isnan(totale):
        taux = prior
    else:
        w = etendue / (etendue + K_RETRECI)
        taux = w * max(totale, 0.0) + (1 - w) * prior
    h = efc_cible - x[0]
    perte = -taux * (efc_cible - efc_cu)
    return h, perte


# ----------------------------------------------------------------------------------------------
# 2. Une ligne par (origine, cible) avec TOUTES les variables ; chaque version choisit ses colonnes
# ----------------------------------------------------------------------------------------------
def lignes_origine(a, arr, o, efc_cible, prior):
    """Toutes les variables pour l'origine o (index de ligne) et les EFC cibles. Causal : lignes ≤ o."""
    x, soh_cu, efc_cu = resume_v1(a[: o + 1])
    zb = extract_causal_state_from_arrays(arr, o + 1)["z_operando"][1:]
    h, perte = horizon_et_perte(x, efc_cu, np.asarray(efc_cible, float), prior)
    n = len(h)
    bloc = np.column_stack([np.tile(x, (n, 1)), np.tile(zb, (n, 1)), h, perte])
    return bloc, soh_cu


NOMS_TOUS = NOMS_V1_BASE + NOMS_B + NOMS_HORIZON


def table_paires(df, cellules, prior, pas_origine, pas_cible, max_cibles=None, seed=0):
    """Rejoue le protocole sur des cellules. Renvoie un DataFrame : variables + y + infos de paire.

    Garde aussi ce qu'il faut pour calculer la prévision M3 ensuite (cellule, index d'origine, EFC cible).
    """
    rng = np.random.default_rng(seed)
    blocs, meta = [], []
    for cid in cellules:
        g = df[df[COL_CELL] == cid].sort_values(COL_INDEX).reset_index(drop=True)
        a = g[COLS].to_numpy(float)
        arr = extract_cell_arrays(g)
        efc = g[COL_EFC].to_numpy(float)
        y = g[COL_TARGET].to_numpy(float)
        dom = g[COL_DOMAIN].iloc[0]
        for o in range(0, len(g), pas_origine):
            t = np.arange(o + pas_cible, len(g), pas_cible)
            t = t[(efc[t] > efc[o]) & np.isfinite(y[t])]
            if not t.size:
                continue
            if max_cibles and len(t) > max_cibles:
                t = np.sort(rng.choice(t, max_cibles, replace=False))
            bloc, soh_cu = lignes_origine(a, arr, o, efc[t], prior)
            blocs.append(bloc)
            meta.append(pd.DataFrame({"cell_id": cid, "domain_id": dom, "origine": o,
                                      "efc_origine": efc[o], "efc_cible": efc[t],
                                      "soh_dernier_cu": soh_cu, "y": y[t]}))
    P = pd.DataFrame(np.vstack(blocs), columns=NOMS_TOUS)
    return pd.concat([pd.concat(meta, ignore_index=True), P], axis=1)


def ajoute_m3(P, df, modele_m3):
    """Ajoute la variable M3 = SoH prévu par M3 − SoH du dernier CU (une baisse, donc ≤ 0 en général)."""
    out = np.empty(len(P))
    for cid, idx in P.groupby("cell_id").groups.items():
        g = df[df[COL_CELL] == cid].sort_values(COL_INDEX).reset_index(drop=True)
        arr = extract_cell_arrays(g)
        sub = P.loc[idx]
        for o, idx_o in sub.groupby("origine").groups.items():
            cibles = P.loc[idx_o, "efc_cible"].to_numpy(float)
            pred, _, _ = m3.predict_from_arrays(modele_m3, arr, int(o) + 1, cibles)
            out[P.index.get_indexer(idx_o)] = pred
    P = P.copy()
    P["M3_soh_prevu"] = out
    P[NOM_M3] = out - P["soh_dernier_cu"].to_numpy(float)
    return P


# ----------------------------------------------------------------------------------------------
# 3. La forêt (mêmes réglages que la soumission) et sa prédiction contrainte
# ----------------------------------------------------------------------------------------------
def nouvelle_foret(seed=2026):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestRegressor(n_estimators=60, max_features=0.5, max_samples=0.25, min_samples_leaf=20,
                              n_jobs=-1, random_state=seed))


def prevoir(foret, P, colonnes):
    """SoH prévu = SoH du dernier CU + baisse prévue (≤ 0), puis non croissant avec l'horizon."""
    pred = P["soh_dernier_cu"].to_numpy(float) + np.minimum(foret.predict(P[colonnes].to_numpy(float)), 0.0)
    pred = np.nan_to_num(pred, nan=0.0)
    # contrainte de monotonie : à une origine donnée, le SoH ne remonte pas quand l'EFC cible augmente
    ordre = np.lexsort((P["efc_cible"].to_numpy(), P["origine"].to_numpy(), P["cell_id"].to_numpy()))
    s = pd.Series(pred[ordre])
    cle = (P["cell_id"].astype(str) + "_" + P["origine"].astype(str)).to_numpy()[ordre]
    out = np.empty_like(pred)
    out[ordre] = s.groupby(cle).cummin().to_numpy()
    return out


def mae_macro(P, pred):
    err = np.abs(np.asarray(pred) - P["y"].to_numpy(float))
    return float(pd.Series(err).groupby(P["cell_id"].to_numpy()).mean().mean())


# ----------------------------------------------------------------------------------------------
# 4. L'expérience complète
# ----------------------------------------------------------------------------------------------
def m3_croise(df, cellules_train, P_train, n_interne=3, verbose=True):
    """Variable M3 sur les paires d'ENTRAÎNEMENT, sans fuite : pour chaque cellule, la prévision M3
    vient d'un M3 ajusté sur d'AUTRES cellules (« cross-fitting », 3 groupes internes).
    Sinon la forêt apprendrait sur un M3 trop bon (il a vu la cellule) et lui ferait trop confiance."""
    cellules_train = np.asarray(cellules_train)
    morceaux = []
    for k, (tr, te) in enumerate(cell_folds(df[df[COL_CELL].isin(cellules_train)], n_interne)):
        mod = m3.fit(df[df[COL_CELL].isin(tr)])
        morceaux.append(ajoute_m3(P_train[P_train["cell_id"].isin(te)], df, mod))
        if verbose:
            print(f"      M3 interne {k + 1}/{n_interne} fait")
    return pd.concat(morceaux).loc[P_train.index]


def experience(df, n_splits=5, versions=VERSIONS, verbose=True, part_train=1.0, graine=0,
               pas_origine_test=ORIGIN_STRIDE, decoupage=None):
    """Renvoie (paires_test, scores) : une ligne par paire de test avec la prévision de chaque version.

    part_train < 1 : on n'entraîne que sur une part des cellules d'entraînement (courbe d'apprentissage) ;
    les cellules de test ne changent pas. pas_origine_test > 8 : moins d'origines de test, pour aller vite.
    """
    resultats = []
    groupes = list(decoupage) if decoupage is not None else list(cell_folds(df, n_splits))
    n_splits = len(groupes)
    for k, (tr, te) in enumerate(groupes):
        t0 = time.time()
        if part_train < 1.0:
            rng = np.random.default_rng(1000 * graine + k)
            tr = rng.choice(tr, size=max(3, int(round(part_train * len(tr)))), replace=False)
        d_tr = df[df[COL_CELL].isin(tr)]
        prior = pente_population(d_tr)
        P_tr = table_paires(df, tr, prior, PAS_ORIGINE, PAS_CIBLE, MAX_CIBLES, seed=k)
        P_te = table_paires(df, te, prior, pas_origine_test, TARGET_STRIDE)    # protocole officiel
        if verbose:
            print(f"Groupe {k + 1}/{n_splits} : {len(tr)} cellules d'entraînement ({len(P_tr)} paires), "
                  f"{len(te)} cellules de test ({len(P_te)} paires)")
        if any(NOM_M3 in c for c in versions.values()):
            P_tr = m3_croise(df, tr, P_tr, verbose=verbose)
            P_te = ajoute_m3(P_te, df, m3.fit(d_tr))
            P_te["pred_M3_seul"] = P_te["M3_soh_prevu"]
        y_tr = (P_tr["y"] - P_tr["soh_dernier_cu"]).to_numpy(float)                  # cible = baisse de SoH
        for nom, cols in versions.items():
            foret = nouvelle_foret().fit(P_tr[cols].to_numpy(float), y_tr)
            P_te[f"pred_{nom}"] = prevoir(foret, P_te, cols)
        P_te["groupe"] = k
        resultats.append(P_te)
        if verbose:
            s = {n: round(mae_macro(P_te, P_te[f"pred_{n}"]), 3) for n in versions}
            print(f"   MAE_macro du groupe : {s}  ({time.time() - t0:.0f} s)")
    paires = pd.concat(resultats, ignore_index=True)
    return paires, tableau_scores(paires)


def courbe_apprentissage(df, parts=(0.1, 0.25, 0.5, 1.0), graines=(0, 1), n_splits=5,
                         pas_origine_test=32, verbose=True):
    """MAE_macro de chaque version selon la part de cellules d'entraînement (question centrale de Daher).

    Mêmes 5 groupes de cellules de test pour toutes les parts ; pour les parts < 100 %, plusieurs tirages
    (graines) de cellules d'entraînement, dont on garde la moyenne et l'écart-type. Pour aller vite, une
    origine de test toutes les 32 lignes au lieu de 8 (comme src/courbes_rapides.py) : les niveaux
    absolus bougent un peu, mais la comparaison entre parts et entre versions reste juste.
    """
    lignes = []
    for part in parts:
        for g in (graines if part < 1.0 else graines[:1]):
            t0 = time.time()
            _, sc = experience(df, n_splits, verbose=False, part_train=part, graine=g,
                               pas_origine_test=pas_origine_test)
            for _, r in sc.iterrows():
                lignes.append({"part_train": part, "graine": g, "version": r["version"],
                               "MAE_macro": r["MAE_macro"]})
            if verbose:
                print(f"part {part:.0%}, tirage {g} : "
                      + ", ".join(f"{r.version} {r.MAE_macro:.2f}" for r in sc.itertuples())
                      + f"  ({time.time() - t0:.0f} s)")
    return pd.DataFrame(lignes)


def tableau_scores(paires):
    lignes = []
    for col in [c for c in paires.columns if c.startswith("pred_")]:
        nom = col[5:]
        err = paires[col] - paires["y"]
        par_cell = err.abs().groupby(paires["cell_id"]).mean()
        dom = paires.groupby("cell_id")["domain_id"].first()
        lignes.append({
            "version": nom,
            "MAE_macro": par_cell.mean(),
            "MAE_micro": err.abs().mean(),
            "erreur_P90": err.abs().quantile(0.9),
            "pire_cellule": par_cell.max(),
            "biais_moyen": err.mean(),
            "part_optimiste_>1pt": (err > 1).mean(),
            **{f"MAE_{d[-6:]}": par_cell[dom == d].mean() for d in sorted(dom.unique())},
        })
    return pd.DataFrame(lignes).sort_values("MAE_macro").reset_index(drop=True)


def importances(df, version="V4_V3_plus_M3", seed=0):
    """Forêt entraînée sur TOUTES les cellules : importance des variables (réduction d'impureté)."""
    prior = pente_population(df)
    P = table_paires(df, df[COL_CELL].unique(), prior, PAS_ORIGINE, PAS_CIBLE, MAX_CIBLES, seed=seed)
    cols = VERSIONS[version]
    if NOM_M3 in cols:
        P = m3_croise(df, df[COL_CELL].unique(), P, verbose=False)
    foret = nouvelle_foret().fit(P[cols].to_numpy(float), (P["y"] - P["soh_dernier_cu"]).to_numpy(float))
    imp = foret[-1].feature_importances_
    return pd.Series(imp, index=cols).sort_values(ascending=False)


# ----------------------------------------------------------------------------------------------
# 5. Interface commune fit / predict (pour src/evaluate.py, l'interface Streamlit et la soumission)
# ----------------------------------------------------------------------------------------------
def fit(train_df, version="V3_actuelle_plus_B"):
    """Entraîne une version sur toutes les cellules de train_df. Renvoie un dict « modèle »."""
    cellules = train_df[COL_CELL].unique()
    prior = pente_population(train_df)
    P = table_paires(train_df, cellules, prior, PAS_ORIGINE, PAS_CIBLE, MAX_CIBLES)
    cols = VERSIONS[version]
    modele = {"version": version, "colonnes": cols, "prior": prior, "m3": None}
    if NOM_M3 in cols:
        P = m3_croise(train_df, cellules, P, verbose=False)
        modele["m3"] = m3.fit(train_df)
    modele["foret"] = nouvelle_foret().fit(P[cols].to_numpy(float),
                                           (P["y"] - P["soh_dernier_cu"]).to_numpy(float))
    modele["foret"].set_params(randomforestregressor__n_jobs=1)
    return modele


def predict(modele, history_df, target_efc):
    """SoH prévu aux EFC cibles à partir de l'historique (27 colonnes officielles, jusqu'à l'origine)."""
    h = history_df.reset_index(drop=True)
    cibles = np.asarray(target_efc, float)
    a = h[COLS].to_numpy(float)
    arr = extract_cell_arrays(h)
    bloc, soh_cu = lignes_origine(a, arr, len(h) - 1, cibles, modele["prior"])
    P = pd.DataFrame(bloc, columns=NOMS_TOUS)
    if modele["m3"] is not None:
        pred_m3, _, _ = m3.predict_from_arrays(modele["m3"], arr, len(h), cibles)
        P[NOM_M3] = pred_m3 - soh_cu
    pred = soh_cu + np.minimum(modele["foret"].predict(P[modele["colonnes"]].to_numpy(float)), 0.0)
    ordre = np.argsort(cibles, kind="stable")
    pred[ordre] = np.minimum.accumulate(pred[ordre])
    return np.nan_to_num(pred, nan=soh_cu)
