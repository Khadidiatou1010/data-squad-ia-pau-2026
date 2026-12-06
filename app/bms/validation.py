"""Contrôle qualité des données post-vol avant intégration au BMS.

Trois niveaux : « erreur » (fichier refusé et mis en quarantaine), « avertissement » (accepté
mais signalé), « alerte opérationnelle » (accepté, mais une action de maintenance est suggérée).
"""
import io

import numpy as np
import pandas as pd

from .data import FEATURES

# Plages physiquement plausibles (cellule NMC/C+SiO 30 Ah) : au-delà, capteur ou export suspect
RANGES = {
    "v_mean": (2.5, 4.3), "t_mean": (-40, 80), "t_min": (-40, 80), "t_max": (-40, 85),
    "soc_mean": (0, 1), "soc_std": (0, 1), "soc_delta": (-1, 1), "rest_fraction": (0, 1),
    "delta_EFC": (0, 5), "duration_hours": (0, 24 * 60), "i_rms": (0, 150), "soh_last_cu": (0, 110),
}
MONOTONE = ["EFC", "age_days", "high_soc_hours_cumulative", "hot_hours_cumulative",
            "cold_hours_cumulative", "high_c_rate_hours_cumulative"]


def read_upload(name: str, data: bytes) -> pd.DataFrame:
    if name.lower().endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    sep = ";" if data[:2000].count(b";") > data[:2000].count(b",") else ","
    return pd.read_csv(io.BytesIO(data), sep=sep, decimal="," if sep == ";" else ".")


def validate(new: pd.DataFrame, previous: pd.DataFrame | None, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Renvoie (rapport, lignes nettoyées ou None si refus)."""
    issues = []

    def add(level, check, msg, n=None):
        issues.append({"niveau": level, "contrôle": check, "détail": msg, "lignes": n})

    missing = [c for c in FEATURES if c not in new.columns]
    if missing:
        add("erreur", "Schéma", f"Colonnes manquantes : {', '.join(missing)}")
        return pd.DataFrame(issues), None
    extra = [c for c in new.columns if c not in FEATURES]
    if "soh_pct" in extra:
        add("avertissement", "Schéma", "Colonne soh_pct ignorée : la cible n'est jamais une entrée.")
    elif extra:
        add("avertissement", "Schéma", f"Colonnes ignorées : {', '.join(extra[:8])}")
    df = new[FEATURES].copy()
    if len(df) == 0:
        add("erreur", "Contenu", "Fichier vide.")
        return pd.DataFrame(issues), None

    df["has_cu"] = df["has_cu"].astype(str).str.lower().isin(["true", "1", "1.0", "vrai", "yes"])
    for c in FEATURES:
        if c != "has_cu":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    nan_cols = [c for c in FEATURES if c not in ("soh_last_cu", "EFC_last_cu", "has_cu") and df[c].isna().any()]
    if nan_cols:
        add("erreur", "Valeurs manquantes", f"Valeurs vides ou non numériques : {', '.join(nan_cols)}",
            int(df[nan_cols].isna().any(axis=1).sum()))
    inf = np.isinf(df.drop(columns="has_cu").to_numpy(float)).any(axis=1)
    if inf.any():
        add("erreur", "Valeurs infinies", "Valeurs infinies détectées", int(inf.sum()))

    for c, (lo, hi) in RANGES.items():
        bad = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        if bad.any():
            add("erreur", "Plage physique", f"{c} hors de [{lo}, {hi}]", int(bad.sum()))

    for c in MONOTONE:
        d = df[c].diff().dropna()
        if (d < -1e-6).any():
            add("erreur", "Chronologie", f"{c} décroît à l'intérieur du fichier (cumul attendu)", int((d < -1e-6).sum()))
    if previous is not None and len(previous):
        for c in MONOTONE:
            if df[c].iloc[0] + 1e-6 < float(previous[c].iloc[-1]):
                add("erreur", "Continuité", f"{c} repart en arrière par rapport au dernier vol enregistré")
        if float(previous["EFC"].iloc[-1]) >= float(df["EFC"].iloc[-1]):
            add("erreur", "Doublon", "Ces résumés semblent déjà enregistrés (EFC non nouveaux)")

    cu_incoh = df["has_cu"] & df["soh_last_cu"].isna()
    if cu_incoh.any():
        add("avertissement", "Check-up", "has_cu vrai mais soh_last_cu vide", int(cu_incoh.sum()))
    if df["soh_last_cu"].isna().all() and (previous is None or previous["soh_last_cu"].isna().all()):
        add("avertissement", "Check-up", "Aucun check-up de capacité : le SoH de départ sera supposé à 100 %.")
    future_cu = df["EFC_last_cu"] > df["EFC"] + 1
    if future_cu.any():
        add("avertissement", "Check-up", "EFC du dernier CU postérieur à l'EFC du résumé (arrondi ?)", int(future_cu.sum()))

    # Alertes opérationnelles (données valides mais situation à risque)
    hot = df["t_max"] > settings["t_max_alert"]
    if hot.any():
        add("alerte", "Surchauffe", f"t_max > {settings['t_max_alert']:.0f} °C : inspection thermique de la baie batterie",
            int(hot.sum()))
    cold_charge = (df["t_min"] < settings["t_min_charge_alert"]) & (df["charge_Ah"] > 0.5)
    if cold_charge.any():
        add("alerte", "Charge à froid", f"Charge avec t_min < {settings['t_min_charge_alert']:.0f} °C : risque de dépôt de lithium",
            int(cold_charge.sum()))
    high_soc_rest = (df["soc_mean"] > 0.9) & (df["rest_fraction"] > 0.5)
    if high_soc_rest.any():
        add("alerte", "Stockage à SoC élevé", "Repos prolongé à SoC > 90 % : accélère la croissance de la SEI",
            int(high_soc_rest.sum()))

    report = pd.DataFrame(issues, columns=["niveau", "contrôle", "détail", "lignes"])
    if (report["niveau"] == "erreur").any():
        return report, None
    if report.empty:
        report = pd.DataFrame([{"niveau": "ok", "contrôle": "Tous les contrôles", "détail": "Aucune anomalie", "lignes": None}])
    return report, df


def template() -> pd.DataFrame:
    """Gabarit d'import : les 27 colonnes officielles, une ligne d'exemple."""
    ex = {"EFC": 412.0, "age_days": 96.5, "v_mean": 3.74, "v_std": 0.29, "i_mean": -0.01, "i_std": 1.6,
          "i_rms": 1.6, "t_mean": 24.8, "t_min": 23.1, "t_max": 27.3, "t_delta": 4.2, "soc_mean": 0.55,
          "soc_std": 0.12, "soc_delta": -0.02, "rest_fraction": 0.07, "charge_Ah": 30.1, "discharge_Ah": 29.9,
          "max_rest_hours": 0.5, "duration_hours": 6.4, "delta_EFC": 1.0, "high_soc_hours_cumulative": 310.0,
          "hot_hours_cumulative": 0.0, "cold_hours_cumulative": 0.0, "high_c_rate_hours_cumulative": 12.0,
          "has_cu": True, "soh_last_cu": 91.2, "EFC_last_cu": 380.0}
    return pd.DataFrame([ex])[FEATURES]
