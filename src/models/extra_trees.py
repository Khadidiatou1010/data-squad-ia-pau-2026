"""Extra Trees (Extremely Randomized Trees) sur la baisse de SoH à venir.

Comme la forêt aléatoire, mais encore plus de hasard : à chaque nœud, le seuil de coupure de chaque
variable candidate est tiré au hasard au lieu d'être optimisé, et chaque arbre voit toutes les
données (pas de bootstrap). Résultat : des arbres plus différents les uns des autres, une moyenne
souvent plus lisse, et un entraînement plus rapide qu'une forêt aléatoire.
Détails communs (cible ΔSoH, variables, poids par cellule) : voir _foret.py.
"""
from sklearn.ensemble import ExtraTreesRegressor

from src.models._foret import fit_foret, predict_foret


def fit(train_df, P=None):
    return fit_foret(ExtraTreesRegressor, train_df, P)


def predict(model, history_df, target_efc):
    return predict_foret(model, history_df, target_efc)
