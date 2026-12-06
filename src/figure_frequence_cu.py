"""Figure : espacer les check-ups — Physics Forest face au GRU de référence de Daher.

Lancer depuis la racine du dépôt :  python src/figure_frequence_cu.py
Entrées (déjà calculées, protocole allégé : une origine sur 32, mêmes cellules de test pour les deux) :
  - results/evaluation_v4_frequence_cu.csv            (Physics Forest = colonne V4_V3_plus_M3)
  - results/gru_reference_apprentissage_frequence.csv (GRU de Daher, lignes analyse == "frequence_cu")
Sortie : figures/frequence_cu_physics_forest_vs_gru.png
Chaque modèle est comparé à lui-même : on ne garde qu'un check-up sur k dans l'historique
fourni au modèle et on mesure l'erreur sur les mêmes points futurs.
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.style import setup, COULEURS_MODELES  # noqa: E402

PF = "#0F9D8A"
GRU = COULEURS_MODELES["gru_simple"]


def charger():
    pf = pd.read_csv(RACINE / "results" / "evaluation_v4_frequence_cu.csv")
    pf = pf[["un_cu_sur", "V4_V3_plus_M3", "efc_depuis_cu_median"]].rename(columns={"V4_V3_plus_M3": "Physics Forest"})
    gru = pd.read_csv(RACINE / "results" / "gru_reference_apprentissage_frequence.csv")
    gru = gru[gru["analyse"] == "frequence_cu"][["un_cu_sur", "GRU"]].rename(columns={"GRU": "GRU de Daher"})
    t = pf.merge(gru, on="un_cu_sur").sort_values("un_cu_sur").reset_index(drop=True)
    for m in ["Physics Forest", "GRU de Daher"]:
        t[m + " (%)"] = 100 * (t[m] / t.loc[t["un_cu_sur"] == 1, m].iloc[0] - 1)
    return t


def tracer(t):
    setup()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    k = t["un_cu_sur"].astype(int)
    etiquettes = [f"1 sur {int(v)}" if v > 1 else "tous" for v in k]

    for m, c in [("Physics Forest", PF), ("GRU de Daher", GRU)]:
        a1.plot(k, t[m], "o-", color=c, lw=2.5, label=m)
        a2.plot(k, t[m + " (%)"], "o-", color=c, lw=2.5, label=m)
        for x, y in zip(k, t[m + " (%)"]):
            if x > 1:
                a2.annotate(f"+{y:.0f} %", (x, y), textcoords="offset points", xytext=(0, 8),
                            ha="center", color=c, fontsize=10, fontweight="bold")
    a1.set_title("Erreur selon l'espacement des check-ups")
    a1.set_ylabel("MAE_macro (points de SoH)")
    a1.set_ylim(0, None)
    a2.set_title("Dégradation par rapport à « tous les check-ups »")
    a2.set_ylabel("Hausse de l'erreur (%)")
    a2.set_ylim(-1, 25)
    for a in (a1, a2):
        a.set_xticks(k, etiquettes)
        a.set_xlabel("Check-ups gardés dans l'historique")
        a.legend(frameon=False)
    fig.suptitle("Espacer les check-ups coûte 2 à 3 fois moins de précision à Physics Forest qu'au GRU",
                 fontsize=13, fontweight="bold")
    fig.text(0.5, -0.02, "Validation par cellule (5 groupes), mêmes cellules de test pour les deux modèles, "
             "une origine sur 32. Écart médian depuis le dernier check-up : "
             f"{t['efc_depuis_cu_median'].iloc[0]:.0f} EFC (tous) → {t['efc_depuis_cu_median'].iloc[-1]:.0f} EFC (1 sur 4).",
             ha="center", fontsize=8.5, color="#555")
    fig.tight_layout()
    sortie = RACINE / "figures" / "frequence_cu_physics_forest_vs_gru.png"
    sortie.parent.mkdir(exist_ok=True)
    fig.savefig(sortie, bbox_inches="tight")
    return sortie


if __name__ == "__main__":
    t = charger()
    print(t.round(2).to_string(index=False))
    print("Figure :", tracer(t))
