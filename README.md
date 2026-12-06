# Data Squad — Data Challenge IA Pau 2026 (défi Daher)

Prévoir la trajectoire de l'état de santé (SoH) de cellules lithium-ion NMC/C+SiO à partir de leur historique, pour que Daher puisse **réduire le nombre et la durée de ses essais de vieillissement**.

Équipe : Khadidiatou Coulibaly, Sarah Laure Fogoun Jofak, Hamid, Brian.

## Résultats clés

| Modèle | Erreur MAE_macro (points de SoH) | Où |
| --- | --- | --- |
| Soumission 1 (forêt aléatoire) | **2,64** | serveur officiel, 70 cellules inédites |
| **Physics Forest** (forêt + variables physiques + prévision M3, « V4 » dans le code) | **2,98** | 26 cellules de validation officielles |
| GRU de Daher (référence) | 4,37 | mêmes 26 cellules |
| Taux moyen de Daher (référence) | 21,5 | mêmes 26 cellules |

- Validation croisée par cellule (5 groupes) : Physics Forest **3,01**, forêt seule 3,27, M3 seul 5,18.
- Face au GRU de Daher, la Physics Forest entraînée sur **25 %** des cellules fait mieux que le GRU entraîné sur **100 %**, et elle reste meilleure avec **un check-up sur quatre**.
- Entraîner puis faire tourner la Physics Forest coûte **moins de 1 Wh** (mesure CodeCarbon).

## Structure du dépôt

```
data-squad-ia-pau-2026/
├── notebooks/                      à lire dans l'ordre
│   ├── 01_chargement_description.ipynb    chargement et description des données
│   ├── 02_exploration_donnees.ipynb       exploration des données
│   ├── 03_modeles_machine_learning.ipynb  modèles de machine learning
│   ├── B-statistics/                      variables physiques et modèles M1, M2, M3
│   ├── 04_physics_forest_4_versions.ipynb feature engineering : la Physics Forest et ses 4 versions
│   └── 05_physics_forest_evaluation.ipynb évaluation complète de la Physics Forest
├── src/
│   ├── data.py                     chargement, colonnes officielles, découpage par cellule
│   ├── evaluate.py                 boucle d'évaluation identique au script officiel
│   ├── foret_4versions.py          variables, forêt V1 à V4, validation, courbes d'apprentissage
│   ├── evaluation_v4.py            horizon, check-ups, corpus, intervalles, transfert
│   ├── style.py                    style commun des figures
│   └── models/                     modèles au format fit / predict
├── ma_soumission/                  soumission Physics Forest autonome (model.joblib inclus)
├── results/                        tous les chiffres annoncés (CSV, JSON)
├── figures/                        figures d'exploration
├── officiel/                       documentation et scripts fournis par Daher
├── app/                            interface Streamlit
├── docs/                           liens de préparation, vidéo explicative
└── data/                           données Daher (jamais versionnées)
```

`notebooks/B-statistics/` garde son nom : `src/foret_4versions.py` importe `physics_features.py` et `model_kalman_lograte.py` depuis ce dossier.

## Reproduire

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
# copier train.parquet dans data/
jupyter notebook notebooks/
```

Les notebooks 04 et 05 relisent par défaut les résultats déjà calculés dans `results/` (`MODE = "charger"`). Pour tout recalculer : `MODE = "complet"` (notebook 04) ou `MODE = "calculer"` (notebook 05). Le notebook 05 lit aussi `data/evaluation_v4_paires.parquet`, à régénérer s'il est absent.

## Soumission

`ma_soumission/` (Physics Forest) contient `submission.py`, `requirements.txt`, le modèle entraîné sur les 131 cellules (`model.joblib`) et le code autonome dont il a besoin (`foret_v4.py`, `physics_features.py`, `model_eb_power.py`, `model_kalman_lograte.py`).

- Réentraîner : `python ma_soumission/entrainer.py` (option `--exclure cellules.txt` pour un test honnête).
- Tester : `python officiel/evaluate_submissions.py --data-dir <dossier de validation> --submissions <dossier parent>`.
- Envoyer un lien (pas de pièce jointe) à paul.gay@univ-pau.fr, objet « Soumission DC DAHER- Data Squad ».

## Règles de travail

1. **Validation par cellule entière** : jamais une même cellule en entraînement et en test.
2. **Métrique officielle** : MAE_macro, reproduite à l'identique par `src/evaluate.py`.
3. **Jamais la cible interpolée en entrée**, et jamais de données dans git.
4. **Tout chiffre annoncé vient de `results/`** ou d'un script reproductible.

Documents de préparation : [`docs/LIENS.md`](docs/LIENS.md).
