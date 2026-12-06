# Interface BMS Cellules (fiche D, axe 5)

Suivi de l'état de santé des **cellules** (une batterie est un assemblage de cellules ; sa cellule la plus
faible fixe sa fin de vie). À chaque retour de vol, les résumés du BMS embarqué sont contrôlés et intégrés,
la prévision du SoH est mise à jour, la cause de la dégradation est expliquée et l'impact climatique chiffré.

## Lancer

```bash
pip install -r requirements.txt
streamlit run app/app.py                       # depuis la racine du dépôt
python -m pytest tests/ -q                     # 16 tests (sans navigateur), environ 15 s
python scripts/check_pages.py                  # vérification de toutes les pages sur les vraies données (agrégats seulement)
python scripts/record_demo.py                  # vidéo de secours docs/demo_interface.mp4 (pip install playwright)
```

Sans `data/train.parquet`, l'interface tourne sur des **données synthétiques** (bandeau jaune).

## Pages

| Page | Pour qui | Ce qu'elle fait |
|---|---|---|
| Parc de cellules | ingénieur fiabilité | statut de chaque cellule, carte des risques, priorités, vue batterie (cellule la plus faible), export |
| Retour de vol : import | technicien piste | atterrissage simulé, import CSV/Parquet contrôlé, boîte de dépôt automatique, gabarit |
| Fiche cellule & prévision | expert Daher | **demande Daher** : cellule + origine → SoH prévu à chaque horizon, vérité, erreur, intervalle 90 %, RUL |
| Diagnostic de dégradation | expert batterie | exposition aux 7 causes, facteurs sur la vitesse d'usure, causes → modes → mécanismes → effets, calendaire vs cyclage, recommandations |
| Impact climatique | direction / RSE | g CO₂e par kWh restitué, lien usure ↔ empreinte, CO₂ évité en allongeant la vie |
| Modèles, audit & sécurité | administrateur | registre des modèles (version = SHA-256), scores `results/`, règles de statut, journal chaîné |

## Pour l'oral

- Barre latérale : **🎬 Préparer la démo** choisit une cellule « sous surveillance » à cause nette et compose la
  batterie BAT-DEMO (8 cellules du même corpus) ; **🎤 Mode présentation** agrandit les polices et masque les détails techniques.
- Fiche cellule : **📄 Préparer le rapport** produit un rapport de maintenance HTML autonome (graphique intégré,
  imprimable, empreinte SHA-256 inscrite au journal).
- Retour de vol : une cellule ou **une batterie entière** (toutes ses cellules ; la batterie prend l'état de la plus faible).
- Diagnostic : carte température × SoC de la vitesse d'usure du parc, calculée sur les données présentes.
- Prévision : zone grisée « extrapolation peu fiable » quand la prévision remonte (le SoH d'une cellule ne remonte pas).
- Script de démo minute par minute : `docs/demo_interface.md`.

## Modèles

**Modèle final figé (recommandé)** : `ma_soumission/` contient `submission.py` (`load_model`, `predict`),
`features.py` et `model.joblib`. L'interface l'importe tel quel, sans réentraînement :
- le `.joblib` est ouvert par un désérialiseur restreint (classes scikit-learn, numpy… uniquement) ;
- la version affichée est l'empreinte SHA-256 des fichiers ; un administrateur peut l'approuver ;
- il a vu toutes les cellules du train : sur ces cellules, l'erreur affichée est **optimiste** (avertissement à l'écran) ;
- bande à 90 % honnête si `ma_soumission/calibration.csv` existe : `python scripts/calibration_oof.py <modele_src>`
  la calcule hors-échantillon avec la version réentraînable du même modèle (`src/models/<nom>.py`).
- `.gitignore` exclut `*.joblib` : ajouter la ligne `!ma_soumission/model.joblib` pour le versionner.
- scikit-learn doit être à la même version que lors de la sauvegarde (`requirements.txt` : 1.9.1).

**Modèles réentraînables** : tout `src/models/<nom>.py` avec `fit(train_df)` et `predict(modele, history_df, target_efc)`
(ex. `mean_rate`). Une cellule du train est prédite par un modèle entraîné **sans elle** (5 plis) : erreur honnête.

## Sécurité

- Comptes : `python scripts/create_user.py jdupont technicien "J. Dupont"`, puis coller le bloc dans
  `.streamlit/secrets.toml` (ignoré par git). Sans ce fichier : mode démo, rôle choisi dans la barre latérale.
- Journal d'audit chaîné : `data/bms_registry/audit_log.jsonl` (vérification dans la page Système).
- Boîte de dépôt : `data/bms_registry/inbox/<CELLULE>__<nom>.csv`, traitée par `python scripts/ingest_inbox.py`.

## Où est l'état

Tout sous `data/bms_registry/` (registre, réglages, journal, cache des modèles, quarantaine). Pour repartir de zéro :
supprimer ce dossier.
