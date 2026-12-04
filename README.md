# Data Challenge IA Pau 2026 — défi Daher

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
| `.claude/skills/` | Skills d'équipe pour nos assistants IA | Tous |
| `docs/LIENS.md` | **Liens vers les documents de préparation (modèles, répartition) : à lire en premier** | Tous |

## Rôles

- **A — Capitaine : évaluation & récit** : script officiel, validation, tableau des résultats, courbes d'apprentissage, slides, `documentation.pdf`, soutenance.
- **B — Modèles physiques & statistiques** : pente rétrécie, modèle semi-empirique (calendaire + cyclage), hybride, intervalles.
- **C — ML & soumission** : gradient boosting sur l'écart de SoH, comparaison au GRU, SHAP, **soumissions**.
- **D — Données, physique & interface** : exploration, variables dérivées, interface Streamlit, axe « essais vs avion ».

## Règles de travail

1. **Validation par cellule** : jamais d'origines d'une même cellule dans l'entraînement et le test. Tous les scores passent par `src/evaluate.py`.
2. **Métrique officielle** : MAE_macro, avec le script fourni par Daher (à brancher dans `src/evaluate.py`).
3. **Une branche par personne** (`a-eval`, `b-physique`, `c-ml`, `d-interface`), fusion dans `main` après un point d'étape.
4. **Jamais de données dans git.** Pas de `train.parquet`, pas de gros fichiers de poids hors `ma_soumission/`.
5. **Soumettre tôt** : `mean_rate` dès vendredi pour tester la chaîne, puis chaque nouveau meilleur modèle.
6. **Gel du code samedi à 22h.** Ensuite, uniquement figures, slides et documentation.

## Calendrier

| Quand | Objectif |
| --- | --- |
| Ven après-midi | Scores de référence (`mean_rate`, `gru_simple`), exploration, première soumission |
| Ven soir | Modèles 1 à 3, première vraie soumission |
| Sam | Hybride, intervalles, courbes d'apprentissage, transfert entre corpus, interface ; mentors à 16h ; gel à 22h |
| Dim matin | Répétitions ; dépôt avant 12h ; soutenance 12h–14h |
