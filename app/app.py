"""Interface experts (axe 5) — squelette Streamlit.

Lancer : streamlit run app/app.py
L'expert choisit des conditions d'utilisation et voit la trajectoire de SoH prévue,
avec son incertitude et la probabilité de passer sous 80 %.
À brancher sur la fonction de prévision de B (trajectoire + intervalle).
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Fiabilité batterie — Daher", layout="wide")
st.title("Prévision de l'état de santé d'une cellule")

with st.sidebar:
    st.header("Conditions d'utilisation")
    temp = st.slider("Température (°C)", -10, 50, 25)
    soc_min, soc_max = st.slider("Fenêtre de SoC (%)", 0, 100, (10, 90))
    efc_max = st.slider("Horizon (EFC)", 100, 2000, 800, step=50)
    seuil = st.number_input("Seuil de fin de vie (%)", value=80.0)


def prevision_demo(temp, soc_min, soc_max, efc):
    """Remplaçant provisoire : à remplacer par le modèle de B."""
    taux = 0.01 * (1 + 0.04 * abs(temp - 25)) * (1 + (soc_max - soc_min) / 100)
    moy = 100 - taux * efc
    ecart = 0.5 + 0.004 * efc
    return moy, moy - 1.64 * ecart, moy + 1.64 * ecart


efc = np.linspace(0, efc_max, 200)
moy, bas, haut = prevision_demo(temp, soc_min, soc_max, efc)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(efc, moy, label="SoH prévu")
ax.fill_between(efc, bas, haut, alpha=0.2, label="Intervalle à 90 %")
ax.axhline(seuil, ls="--", c="k", lw=1, label=f"Fin de vie ({seuil:.0f} %)")
ax.set_xlabel("EFC")
ax.set_ylabel("SoH (%)")
ax.legend()
st.pyplot(fig)

sous_seuil = efc[bas < seuil]
col1, col2 = st.columns(2)
col1.metric("SoH prévu à l'horizon", f"{moy[-1]:.1f} %")
col2.metric("Premier EFC à risque (borne basse)",
            f"{sous_seuil[0]:.0f}" if len(sous_seuil) else "aucun dans l'horizon")
st.caption("Données de démonstration : modèle provisoire, à remplacer par le modèle de l'équipe.")
