---
name: protocole-evaluation-batterie
description: À utiliser pour entraîner, évaluer ou comparer un modèle de prévision du SoH (Data Challenge IA Pau, défi Daher) : validation par cellule, MAE_macro officielle, contrôles anti-fuite.
---

# Protocole d'évaluation — défi batterie Daher

Tout score annoncé à l'équipe doit sortir de `src/evaluate.py`. Réponds et commente le code en français.

## La tâche

Depuis une origine, on reçoit l'historique d'une cellule (`history_df`) et une liste d'EFC futurs (`target_efc`) ; on renvoie un SoH en % pour chaque EFC. Les origines sont prises toutes les 8 lignes (`ORIGIN_STRIDE = 8`). Le SoH n'est mesuré qu'aux check-ups (CU) : le SoH à l'origine doit être estimé.

## Règles non négociables

1. **Validation par cellule** : `cell_folds()` de `src/data.py` (GroupKFold sur l'identifiant de cellule). Jamais d'origines d'une même cellule à la fois dans l'entraînement et le test.
2. **Métrique officielle MAE_macro** : MAE par cellule puis moyenne. Si le script officiel de Daher diffère de `src/evaluate.py`, c'est le script officiel qui fait foi : le brancher dans `evaluate.py`.
3. **Interface commune** : chaque modèle expose `fit(train_df) -> modele` et `predict(modele, history_df, target_efc) -> np.ndarray`, dans `src/models/<nom>.py`, puis passe par `cross_validate()`.
4. **Hyperparamètres** réglés uniquement par validation imbriquée par cellule, à l'intérieur des cellules d'entraînement.
5. **Courbe d'apprentissage obligatoire** pour chaque modèle retenu : `learning_curve()` avec 10 %, 25 %, 50 %, 100 % des cellules.
6. **Transfert** : entraîner sur le corpus 1, tester sur les corpus 2 et 3 (avec et sans quelques cellules du corpus cible).

## Contrôles anti-fuite avant d'annoncer un score

- [ ] `predict` n'utilise que `history_df` (aucune ligne après l'origine, aucune colonne cible future).
- [ ] Les cellules de test sont absentes de l'entraînement.
- [ ] Les standardisations sont ajustées sur l'entraînement seulement (`Pipeline`).
- [ ] Le score bat `mean_rate` ; s'il est spectaculairement meilleur que tout le reste, chercher une fuite d'abord.

## En plus de MAE_macro (pour l'oral, axe 2)

MAE par condition de test (température, fenêtre de SoC), pire cellule, part de prévisions trop optimistes (SoH surestimé, dangereux en aviation), couverture des intervalles à 90 %.
