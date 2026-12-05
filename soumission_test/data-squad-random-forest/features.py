"""Variables causales : uniquement les lignes connues jusqu'à l'origine."""
import numpy as np

COLS = ["EFC", "age_days", "soh_last_cu", "EFC_last_cu", "t_mean", "t_max", "soc_mean", "soc_std",
        "i_rms", "rest_fraction", "v_mean", "v_std", "max_rest_hours", "duration_hours",
        "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
        "high_c_rate_hours_cumulative"]
IDX = {c: i for i, c in enumerate(COLS)}
MOY = COLS[4:14]
NOMS = (["EFC", "age", "efc_par_jour", "soh_cu", "efc_depuis_cu", "nb_cu", "etendue_cu",
         "pente_totale", "pente_recente"] + [m + "_recent" for m in MOY] + [m + "_vie" for m in MOY]
        + [c + "_par_efc" for c in COLS[14:]])


def resume(a):
    """a : tableau (lignes, COLS) dans l'ordre chronologique. Renvoie le résumé à la dernière ligne."""
    last = a[-1]
    efc, age = last[IDX["EFC"]], last[IDX["age_days"]]
    s, e = a[:, IDX["soh_last_cu"]], a[:, IDX["EFC_last_cu"]]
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

    totale, etendue = pente(10**9)
    recente, _ = pente(4)
    bloc = a[:, 4:14]
    base = [efc, age, efc / max(age, 0.1), soh_cu, efc - efc_cu, len(e_u), etendue, totale, recente]
    x = np.concatenate([base, bloc[-50:].mean(0), bloc.mean(0), last[14:] / max(efc, 1.0)])
    return x.astype(np.float32), float(soh_cu), float(efc_cu)


def taux_retreci(totale, etendue, k, a_priori):
    own = np.where(np.isnan(totale), a_priori, np.clip(totale, 0, None))
    poids = np.where(np.isnan(totale), 0.0, etendue / (etendue + k))
    return poids * own + (1 - poids) * a_priori


def matrice(x, soh_cu, efc_cu, efc_cible, k, a_priori):
    """Une ligne par cible. Renvoie les variables et la prévision par pente rétrécie."""
    x = np.atleast_2d(x)
    taux = taux_retreci(x[:, NOMS.index("pente_totale")], x[:, NOMS.index("etendue_cu")], k, a_priori)
    dist = efc_cible - efc_cu
    h = efc_cible - x[:, 0]
    perte = -taux * dist
    X = np.column_stack([np.broadcast_to(x, (len(h), x.shape[1])), h, perte])
    return X.astype(np.float32), soh_cu + perte
