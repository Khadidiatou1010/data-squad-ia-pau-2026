"""Style commun des figures (voir le skill figures-et-pitch)."""
import matplotlib.pyplot as plt

COULEURS_MODELES = {
    "mean_rate": "#9e9e9e",       # référence : toujours en gris
    "gru_simple": "#616161",
    "shrunk_rate": "#1f77b4",
    "semi_empirical": "#2ca02c",
    "gbm_delta": "#ff7f0e",
    "hybride": "#d62728",
}
COULEURS_CONDITIONS = {}  # à remplir par D après l'exploration (une couleur par condition)
SEUIL_FIN_DE_VIE = 80.0


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True,
        "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 11,
    })


def seuil(ax):
    ax.axhline(SEUIL_FIN_DE_VIE, ls="--", c="k", lw=1, label="Fin de vie (80 %)")
