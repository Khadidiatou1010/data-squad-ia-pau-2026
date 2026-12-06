# Notebooks — ordre de lecture

| # | Notebook | Ce qu'il fait |
| --- | --- | --- |
| 01 | `01_apercu_rapide_des_donnees.ipynb` | Charge `train.parquet` et en donne un premier aperçu (types, statistiques). |
| 02 | `02_exploration_des_donnees_et_protocole.ipynb` | Exploration complète : cellules et corpus, check-ups, vitesses de dégradation, conditions d'essai, simulation du protocole d'évaluation. Figures dans `figures/exploration/`. |
| 03 | `03_modeles_ml_references_et_comparaison.ipynb` | Références (SoH constant, taux moyen, GRU de Daher) puis comparaison des modèles de machine learning (forêts, boosting…), tests statistiques et analyse des erreurs. |
| 04 | `04_variables_physiques_et_validation.ipynb` | Construction des variables physiques (Arrhenius, C-rate, polarisation `dz_log`…) et validation de leur lien avec la vitesse d'usure. |
| 05 | `05_modeles_physiques_M1_M2_M3_kalman.ipynb` | Trois modèles statistiques explicables, dont M3, le filtre de Kalman sur la vitesse d'usure. |
| 06 | `06_physics_forest_4_versions.ipynb` | Feature engineering : la forêt en 4 versions ; la Physics Forest (forêt + variables physiques + prévision M3) gagne. Courbes d'apprentissage. |
| 07 | `07_physics_forest_evaluation_complete.ipynb` | Évaluation complète de la Physics Forest : horizon, check-ups, corpus, trajectoires, intervalles de prédiction, transfert, fréquence des check-ups. |

`modeles_physiques/` contient le code utilisé par les notebooks 04 à 07 et par la soumission : `physics_features.py` (variables), `model_eb_power.py` (M1), `model_mechanistic_additive.py` (M2), `model_kalman_lograte.py` (M3), `evaluation.py`, `run_experiments.py`, ainsi que leurs figures, résultats et l'article de méthode (`methodology_paper.pdf`).

Tous les notebooks trouvent seuls la racine du dépôt : on peut les ouvrir depuis `notebooks/` ou depuis la racine. Les données vont dans `data/train.parquet` (jamais versionnées).
