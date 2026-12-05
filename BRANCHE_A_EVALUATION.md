# Branche `a-evaluation` — évaluation des modèles (poste A)

Cette branche contient tout l'outillage d'évaluation de l'équipe : les métriques, les expériences demandées par Daher et le notebook qui produit le tableau des résultats. **Tous les chiffres annoncés dans la documentation et les slides doivent en sortir.**

## Ce que la branche ajoute

| Fichier | Rôle |
| --- | --- |
| `src/metrics.py` | **Nouveau.** Les métriques, calculées sur le tableau des paires (origine, cible) : MAE_macro officielle, MAE par corpus, par horizon, selon l'ancienneté du dernier check-up, pires cellules, erreur au 90e centile, biais et part des prévisions trop optimistes (SoH surestimé, le cas dangereux en aviation), couverture des intervalles si le modèle en fournit. |
| `src/experiments.py` | **Nouveau.** Les expériences : `run_model` (validation par cellule + transfert par corpus, enregistrés dans le tableau), `learning_curve` (effet de la quantité de données), `cu_frequency` et `thin_checkups` (effet de check-ups moins fréquents), `run_official` (passage par `officiel/evaluate_submissions.py`), et les figures. |
| `src/evaluate.py` | **Étendu, sans rien casser.** `evaluate_cells` peut maintenant renvoyer le détail des paires (`return_pairs=True`) et les bornes d'intervalle (`interval_fn`). Les fonctions existantes (`cross_validate`, `transfer_validate`, `learning_curve`) marchent comme avant. |
| `notebooks/A_evaluation.ipynb` | **Nouveau.** Le notebook à exécuter (*Run All*) : chaque bloc de code est précédé de ce qu'il fait et de ce qu'il affiche. |

Sorties produites (non versionnées tant qu'on n'a pas les chiffres définitifs) : `results/tableau_resultats.csv`, `results/courbe_apprentissage_<modele>.csv`, `results/frequence_cu_<modele>.csv`, figures dans `figures/evaluation/`.

## Comment l'utiliser

1. Placer `train.parquet` dans `data/` (et, si vous les avez, les exemples Daher dans `data/submissions/mean_rate` et `data/submissions/gru_simple`, avec leurs poids entraînés).
2. Ouvrir `notebooks/A_evaluation.ipynb` avec le kernel `.venv` et lancer *Run All*.
3. Quand B, C ou D fusionnent un modèle dans `main` (`src/models/<nom>.py` avec `fit` et `predict`, et éventuellement `predict_interval`), faire `git merge main` dans cette branche : le notebook le détecte tout seul (`xp.list_models()`), il suffit de relancer.

En une ligne, depuis Python :

```python
from src.data import load_train
from src import experiments as xp, metrics
df = load_train()
p_cell, p_corpus = xp.run_model("mean_rate", df)   # remplit results/tableau_resultats.csv
metrics.resume(p_cell)                              # toutes les métriques
```

## Contrat pour les autres postes

Un modèle est évaluable s'il vit dans `src/models/<nom>.py` et expose :

- `fit(train_df) -> modele`
- `predict(modele, history_df, target_efc) -> np.ndarray` : un SoH en % par EFC cible, valeurs finies, objet copiable avec `deepcopy`, sans jamais utiliser `soh_pct` ;
- facultatif : `predict_interval(modele, history_df, target_efc) -> (borne_basse, borne_haute)` à 90 %, pour la couverture et l'interface.

## Vérifications faites

Sur des données factices au format officiel : le notebook s'exécute de bout en bout ; `evaluate_cells` donne le même score que le script officiel (vérifié sur `main`) ; `thin_checkups` garde bien un check-up sur k (l'ancienneté médiane du dernier check-up double avec k = 2) sans toucher à la cible. **Rien n'a encore tourné sur le vrai `train.parquet`.**

## Fusion

Pull request `a-evaluation` → `main` au point d'étape de samedi 13h, après exécution du notebook sur les vraies données.
