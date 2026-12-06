"""Forêt V4 de Data Squad — variables et prédiction, version AUTONOME pour la soumission.

Copie des fonctions de src/foret_4versions.py (sans dépendre de src/) :
variables de la forêt de C + 16 variables physiques de B + prévision du modèle M3 de B.
"""
import numpy as np

from physics_features import OPERANDO_FEATURE_NAMES, extract_causal_state_from_arrays, extract_cell_arrays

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


def lignes_origine(a, arr, o, efc_cible, prior):
    """Toutes les variables pour l'origine o (index de ligne) et les EFC cibles. Causal : lignes ≤ o."""
    x, soh_cu, efc_cu = resume_v1(a[: o + 1])
    zb = extract_causal_state_from_arrays(arr, o + 1)["z_operando"][1:]
    h, perte = horizon_et_perte(x, efc_cu, np.asarray(efc_cible, float), prior)
    n = len(h)
    bloc = np.column_stack([np.tile(x, (n, 1)), np.tile(zb, (n, 1)), h, perte])
    return bloc, soh_cu


NOMS_TOUS = NOMS_V1_BASE + NOMS_B + NOMS_HORIZON


