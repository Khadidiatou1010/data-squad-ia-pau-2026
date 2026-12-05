# Data Challenge IA Pau 2026 — défi Daher

> **Branche `a-evaluation`** : outillage d'évaluation du poste A (métriques, expériences, notebook `A_evaluation`). Voir [BRANCHE_A_EVALUATION.md](BRANCHE_A_EVALUATION.md).

Prévoir la trajectoire de l'état de santé (SoH) de cellules lithium-ion NMC/C+SiO à partir de leur historique, en minimisant la quantité de données d'entraînement.

## Démarrage rapide

```bash
git clone <url-du-depot>
cd data-squad-ia-pau-2026
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
# Copier les fichiers fournis par Daher dans data/ (jamais versionnés) :
#   data/train.parquet, data/DOCUMENTATION_ETUDIANTS.md, data/submissions/
```

## Structure

| Dossier | Contenu | Responsable |
| --- | --- | --- |
| `data/` | Données Daher (ignorées par git) | D |
| `src/data.py` | Chargement, découpage par cellule, colonnes | D |
| `src/evaluate.py` | Validation par cellule autour de la métrique officielle | A |
| `src/style.py` | Couleurs et style communs des figures | A |
| `src/models/` | Un fichier par modèle (`shrunk_rate.py`, `semi_empirical.py`, `gbm_delta.py`, ...) | B, C |
| `notebooks/` | Un notebook par personne et par sujet : `D_exploration.ipynb`, `B_semi_empirique.ipynb`... | Tous |
| `results/` | Un CSV par expérience, produit par `src/evaluate.py` | Tous |
| `figures/` | Figures finales (PNG 200 dpi) | Tous |
| `ma_soumission/` | Dossier à soumettre : `submission.py`, `requirements.txt`, `weights.pkl` | C |
| `app/` | Interface Streamlit pour les experts | D |
| `officiel/` | Fichiers Daher : documentation v2, scripts d'évaluation officiels, schema.json, entraînement des deux références | A |
| `.claude/skills/` | Skills d'équipe pour nos assistants IA | Tous |
| `docs/LIENS.md` | **Liens vers les documents de préparation (modèles, répartition) : à lire en premier** | Tous |

## Rôles

- **A — Capitaine : évaluation & récit** : script officiel, validation, tableau des résultats, courbes d'apprentissage, slides, `documentation.pdf`, soutenance.
- **B — Modèles physiques & statistiques** : pente rétrécie, modèle semi-empirique (calendaire + cyclage), hybride, intervalles.
- **C — ML & soumission** : gradient boosting sur l'écart de SoH, comparaison au GRU, SHAP, **soumissions**.
- **D — Données, physique & interface** : exploration, variables dérivées, interface Streamlit, axe « essais vs avion ».

## Règles de travail

1. **Validation par cellule** : jamais d'origines d'une même cellule dans l'entraînement et le test. Tous les scores passent par `src/evaluate.py`.
2. **Métrique officielle** : MAE_macro. `src/evaluate.py` reproduit exactement `officiel/evaluate_future_soh.py` (vérifié : même score). Pour un test grandeur nature, `export_validation_set()` puis `python officiel/evaluate_submissions.py --data-dir data/val --submissions <dossier>`.
3. **Une branche par personne** (`a-eval`, `b-physique`, `c-ml`, `d-interface`), fusion dans `main` après un point d'étape.
4. **Jamais de données dans git.** Pas de `train.parquet`, pas de gros fichiers de poids hors `ma_soumission/`.
5. **Soumissions officielles : deux créneaux seulement, samedi 20h et dimanche 9h**, un modèle par créneau. Envoyer le lien du dépôt à paul.gay@univ-pau.fr, objet « Soumission DC DAHER- Data Squad ». Avant chaque créneau, tester `ma_soumission/` avec le script officiel sur nos cellules de validation.
6. **Gel du code samedi à 22h.** Ensuite, uniquement figures, slides et documentation.

## Calendrier (d'après la documentation officielle v2)

| Quand | Objectif |
| --- | --- |
| Ven après-midi | Exploration, scores de référence (`mean_rate`, `gru_simple`) avec notre évaluateur, premiers modèles |
| Ven soir | Modèles 1 à 3 ; `ma_soumission/` testé avec le script officiel |
| **Sam 20h** | **Créneau de soumission n°1** (meilleur modèle du moment) |
| Sam soir | Hybride, intervalles, courbes d'apprentissage, transfert entre corpus, interface ; gel du code à 22h |
| **Dim 9h** | **Créneau de soumission n°2** (modèle final) |
| **Dim 12h** | **Remise du code final** |
| **Dim 15h** | **Soutenance orale** |
