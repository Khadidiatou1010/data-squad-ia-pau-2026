"""Impact climatique d'une cellule sur sa vie (ordre de grandeur, hypothèses modifiables).

Empreinte par kWh restitué = (fabrication + électricité de recharge) / énergie restituée sur la vie.
Une cellule qui s'use plus vite restitue moins d'énergie avant 80 % : son empreinte par kWh monte,
et il faut en fabriquer plus. Une batterie (assemblage de N cellules) multiplie ces chiffres par N.

Sources des valeurs par défaut (modifiables dans l'interface) :
- fabrication de cellules Li-ion : 41 à 89 kg CO2e/kWh en 2020 selon la région (Xu et al., 2022,
  Resources, Conservation & Recycling 187, 106606) ; jusqu'à ~200 kg CO2e/kWh pour certaines
  évaluations NMC complètes (Jayadevan et al., 2026, Front. Environ. Sci.).
- électricité : 19,6 g CO2e/kWh produit en France en 2025, 178 en moyenne européenne
  (RTE, Bilan électrique 2025).
"""
import numpy as np
import pandas as pd

DEFAULTS = {
    "cell_ah": 30.0,          # capacité nominale d'une cellule (Ah)
    "v_nom": 3.6,             # tension nominale (V) — hypothèse NMC
    "cells_per_battery": 8,   # hypothèse : batterie 28 V (8 cellules en série) pour un réseau de bord
    "ef_fab": 75.0,           # kg CO2e par kWh de capacité fabriquée
    "grid_g": 19.6,           # g CO2e par kWh d'électricité (France 2025)
    "eta": 0.95,              # rendement charge/décharge (hypothèse)
}


def cell_kwh(p: dict) -> float:
    return p["cell_ah"] * p["v_nom"] / 1000.0


def delivered_kwh(h: pd.DataFrame, p: dict) -> float:
    """Énergie déjà restituée par la cellule (décharge mesurée × tension moyenne)."""
    return float((h["discharge_Ah"].clip(lower=0) * h["v_mean"]).sum() / 1000.0)


def lifecycle(efc_now: float, rul_efc: float, soh_start: float, eol: float, p: dict,
              max_efc: float = 10000) -> dict:
    efc_life = efc_now + (rul_efc if np.isfinite(rul_efc) else max_efc)
    efc_life = min(efc_life, max_efc)
    e_nom = cell_kwh(p)
    e_life = e_nom * efc_life * ((soh_start + eol) / 2 / 100)          # SoH moyen sur la vie
    co2_fab = e_nom * p["ef_fab"]                                        # kg
    co2_elec = e_life / p["eta"] * p["grid_g"] / 1000                    # kg
    return {"efc_life": efc_life, "e_nom": e_nom, "e_life": e_life, "co2_fab": co2_fab,
            "co2_elec": co2_elec, "co2_total": co2_fab + co2_elec,
            "g_per_kwh": (co2_fab + co2_elec) / e_life * 1000 if e_life > 0 else np.nan,
            "capped": not np.isfinite(rul_efc)}


def avoided_by_extension(co2_fab: float, extension: float) -> float:
    """CO2 de fabrication évité par cellule si sa durée de vie s'allonge de `extension` (0.2 = +20 %)."""
    return co2_fab * (1 - 1 / (1 + extension))
