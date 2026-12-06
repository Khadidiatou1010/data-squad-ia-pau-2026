# Interface BMS (app/) — consignes pour Claude

Je suis le poste D (données, physique, interface) de la Data Squad, défi Daher. Réponds et commente en français.

## Ce que tu ne peux pas deviner
- Les données `data/train.parquet` sont **confidentielles** : ne lis jamais le fichier, n'affiche jamais de lignes
  brutes (pas de `df.head()`, pas de `print(df)`). Seulement des agrégats (nombre de lignes, moyennes, formes).
- Je ne modifie que `app/`, `scripts/`, `tests/`, `docs/demo_interface.md`, `.streamlit/config.toml`.
  Interdit : `src/data.py`, `src/evaluate.py` (poste A), `src/models/*` et `ma_soumission/*` (postes B et C),
  sauf `ma_soumission/calibration.csv` produit par `scripts/calibration_oof.py`.
- L'unité suivie est la **cellule** (une batterie = un assemblage de cellules). Ne jamais écrire « batterie »
  pour une cellule dans l'interface.
- Modèle final de l'équipe : `ma_soumission/` (`submission.py` avec `load_model()` et `predict(modele, history_df,
  target_efc)`, `features.py`, `model.joblib`). Il est FIGÉ : ne jamais le réentraîner ni modifier ces fichiers.
  Il est chargé par `bms/models.py` avec le désérialiseur restreint de `bms/safe_load.py` : ne pas contourner.
  Il a vu toutes les cellules du train : l'erreur affichée sur ces cellules est optimiste, l'interface le dit.
- Modèles réentraînables (`src/models/<nom>.py`, ex. mean_rate) : une cellule du train est prédite par un modèle
  entraîné sans elle (5 plis). Ne pas casser ça. `history_df` ne contient que les 27 colonnes de
  `officiel/schema.json`, jamais `soh_pct` (interpolation PCHIP qui utilise le futur).
- Textes de l'interface en français, unités sur les axes, seuil de fin de vie 80 % en pointillé, `mean_rate` en gris,
  statuts toujours icône + libellé (jamais la couleur seule).

## Vérifier avant de dire « fini »
```bash
python -m pytest tests/ -q          # 16 tests, doivent passer (environ 15 s)
python scripts/check_pages.py       # toutes les pages, agrégats seulement
streamlit run app/app.py            # puis regarder la page modifiée
```
Montre-moi la sortie des tests. Si tu changes une page, dis-moi quoi regarder à l'écran.
