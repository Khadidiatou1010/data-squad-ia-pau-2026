# Prévoir le vieillissement des batteries pour l'aviation électrique

**Data Challenge IA Pau 2026 · défi Daher · équipe Data Squad**
Sarah-Laure Fogwoung · Khadidiatou Coulibaly · Brayan · Hamid

Au fil de son utilisation, une batterie lithium-ion perd une partie de sa capacité. Pour l'aviation électrique, il faut savoir **à l'avance** quand une cellule atteindra la fin de vie (SoH < 80 %). Les essais de vieillissement qui permettent de l'apprendre sont longs et coûteux.

Ce dépôt contient notre réponse : un modèle qui prévoit la trajectoire de l'état de santé (SoH) d'une cellule à partir de son historique, **avec une fourchette d'incertitude**, et qui reste précis avec **moins de cellules d'essai et moins de check-ups**.

## Résultats

Validation croisée **par cellule entière** (5 plis, 131 cellules). Métrique officielle : **MAE_macro**, l'erreur absolue moyenne sur le SoH calculée par cellule puis moyennée, en points de SoH (plus bas = mieux).

| Modèle | MAE_macro | Prévisions trop optimistes de plus d'1 point |
|---|---|---|
| **V4 : forêt aléatoire + variables physiques + prévision du modèle M3** | **3,01** | 15 % |
| V1 : forêt aléatoire de base (soumission 1) | 3,27 | 16 % |
| M3 seul (filtre de Kalman, modèle physique) | 5,18 | 29 % |

Sur les **26 cellules de validation officielles** (script de l'organisateur), V4 obtient **2,98**, contre 4,37 pour la référence GRU et 21,5 pour la référence « taux moyen » fournies par l'organisateur.

Ce que l'évaluation complète apporte (notebook `D-Evaluation_Modele_Final`) :

- **Moins de check-ups** : avec un check-up sur trois, V4 (3,47) est aussi précise que la forêt de base avec tous les check-ups (3,49).
- **Moins de cellules d'essai** : à précision égale, environ 1,5 fois moins de cellules que la forêt de base (estimation grossière).
- **Une fourchette fiable** : intervalles de prédiction conformes, couverture observée de 0,89 pour un intervalle visé à 90 %. L'intervalle est asymétrique : le risque principal est une dégradation plus rapide que prévue.
- **Un modèle prudent** : biais moyen de −0,5 point (légèrement pessimiste, le bon côté pour l'aviation).
- **Sobriété** : l'entraînement de V4 prend environ 50 s et consomme environ 0,2 Wh (mesure CodeCarbon dans `results/`).

**Limites.** Les cellules froides qui s'effondrent brutalement (dépôt de lithium, « cassure » de la courbe) sont mal anticipées. Sur un corpus d'essais jamais vu, l'erreur monte à environ 5–6 points : quelques cellules du nouveau type d'essai restent nécessaires.

## Approche

1. **Exploration** des données : cellules, check-ups, trajectoires, vitesses de dégradation, conditions d'essai.
2. **Modèles de référence et machine learning** : SoH constant, pente rétrécie, modèles linéaires, arbres, réseau de neurones. La forêt aléatoire arrive en tête.
3. **Modèles physiques et statistiques** : trois modèles explicables (loi de puissance bayésienne empirique, modèle mécaniste additif, filtre de Kalman sur le taux de dégradation) et 17 variables inspirées de la physique des batteries (Arrhenius, dépôt de lithium au froid, C-rate, polarisation).
4. **Modèle hybride V4** : la forêt apprend à corriger le modèle physique M3. Elle prédit la baisse de SoH depuis le dernier check-up, avec des contraintes physiques (pas de rajeunissement).
5. **Évaluation complète** : horizon, ancienneté du check-up, corpus, cellules difficiles, intervalles, courbes d'apprentissage, fréquence des check-ups, transfert entre corpus.

## Contenu du dépôt

| Chemin | Contenu |
|---|---|
| `notebooks/A1-Exploration_donnees.ipynb` | Exploration des données |
| `notebooks/A2-Modeles_Machine_Learning.ipynb` | Comparaison des modèles de machine learning |
| `notebooks/B-Physics_Model/` | Modèles physiques et statistiques (notebooks, code, résultats) |
| `notebooks/C_foret_hybride_4versions.ipynb` | Forêt en 4 versions : variables physiques et modèle M3 |
| `notebooks/D-Evaluation_Modele_Final.ipynb` | Évaluation complète du modèle final V4 |
| `src/` | Code partagé : chargement et plis (`data.py`), évaluation (`evaluate.py`), forêt (`foret_4versions.py`), évaluation V4 (`evaluation_v4.py`), style des figures |
| `ma_soumission/` | Dossier soumis : `submission.py`, modèle entraîné `model.joblib`, code des variables et de M3, `entrainer.py` |
| `results/` | Résultats des expériences (CSV), intervalles conformes, mesures d'énergie |
| `documentation/` | Énoncé du challenge, article de méthode, code fourni par l'organisateur |
| `data/` | Données (non versionnées, voir ci-dessous) |

## Reproduire

```bash
git clone <url-du-depot>
cd data-squad-ia-pau-2026
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

**Données.** Les données (`train.parquet`) sont fournies par Daher et **ne sont pas redistribuées** : placez `train.parquet` dans `data/`. Elles proviennent d'un corpus public de vieillissement de cellules NMC/C-SiO (*Nature*, 2024), post-traité par l'organisateur. La description des colonnes est dans `documentation/DOCUMENTATION_ETUDIANTS_Challenge.md`.

**Notebooks.** À lancer depuis le dépôt dans l'ordre : exploration, machine learning, modèles physiques, forêt en 4 versions, évaluation. Les notebooks `C_…` et `D_…` ont un réglage `MODE` : `"charger"` (par défaut) relit les résultats déjà calculés dans `results/` en quelques secondes ; `"complet"` ou `"calculer"` refait tous les calculs (de 10 à 25 minutes selon l'étape).

**Entraîner le modèle final** (toutes les cellules) :

```bash
python ma_soumission/entrainer.py
```

**Tester la soumission** avec le script officiel (`documentation/Codes fournis par l'organisateur/evaluate_submissions.py`) sur des cellules de validation : le statut attendu est « ok ». Un test honnête exige un modèle entraîné **sans** ces cellules (option `--exclure` de `entrainer.py`).

## Méthode d'évaluation

- **Validation par cellule entière** : une cellule est soit en entraînement, soit en test, jamais les deux, sinon le score serait trop beau.
- **Protocole du serveur** : une origine de prévision toutes les 8 lignes, des cibles toutes les 8 lignes ensuite.
- **Pas de fuite d'information** : les variables n'utilisent que les lignes connues jusqu'à l'origine, et la prévision de M3 donnée à la forêt est calculée par validation croisée (*cross-fitting*).

## Outils

Nous avons utilisé un assistant d'IA (Claude) pour discuter de la méthode, relire le code et les textes. Les choix méthodologiques, les résultats et les textes ont été relus et validés par l'équipe. Le code et les résultats sont reproductibles à partir de ce dépôt.

