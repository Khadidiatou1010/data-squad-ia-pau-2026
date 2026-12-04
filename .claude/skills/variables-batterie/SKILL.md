---
name: variables-batterie
description: À utiliser pour explorer train.parquet (défi Daher) ou construire des variables de vieillissement de batterie (EFC, âge, température, fenêtre de SoC, pente récente) avec leur explication physique.
---

# Variables physiques — défi batterie Daher

Chaque variable doit avoir une explication physique d'une phrase ; sinon on ne la garde pas. Réponds et commente le code en français.

## Contexte physique

- Cellules NMC/C+SiO de 30 Ah ; 131 cellules d'entraînement en 3 corpus ; environ 1 ligne par EFC ; 27 variables.
- **EFC** = (Ah chargés + Ah déchargés) / (2 × capacité de référence) : usage cumulé → vieillissement **par cyclage**.
- **Âge en jours** : la croissance de la SEI continue au repos et dépend du SoC → vieillissement **calendaire** (souvent proportionnel à √temps, accéléré par la chaleur et un SoC élevé).
- **Dépôt de lithium** : en charge à basse température → vieillissement accéléré, parfois une cassure de la courbe.
- Les conditions varient surtout par la **température** et la **fenêtre de SoC**.

## Les 27 colonnes reçues par predict() (officiel/schema.json)

`EFC`, `age_days`, `v_mean`, `v_std`, `i_mean`, `i_std`, `i_rms`, `t_mean`, `t_min`, `t_max`, `t_delta`, `soc_mean`, `soc_std`, `soc_delta` (SoC en fraction : 0,8 = 80 %), `rest_fraction`, `charge_Ah`, `discharge_Ah`, `max_rest_hours`, `duration_hours`, `delta_EFC`, `high_soc_hours_cumulative`, `hot_hours_cumulative`, `cold_hours_cumulative`, `high_c_rate_hours_cumulative`, `has_cu`, `soh_last_cu`, `EFC_last_cu`.
Métadonnées d'entraînement seulement : `cell_id`, `domain_id` (corpus, pour la validation de transfert), `point_index` (ordre), `soh_pct` (cible PCHIP).
`soh_last_cu` et `EFC_last_cu` sont manquants avant le premier CU : toujours prévoir ce cas.
**Ne jamais utiliser `soh_pct` comme variable d'entrée** : l'interpolation PCHIP utilise les CU futurs.
Les colonnes `*_hours_cumulative` sont des doses de stress cumulées (SoC élevé, chaud, froid, fort courant) : candidates idéales pour le modèle semi-empirique.

## Vérifications avant tout calcul

Noms et unités des colonnes (d'après `DOCUMENTATION_ETUDIANTS.md`), convention de signe du courant, nombre de cellules par corpus et par condition, nombre de check-ups par cellule, valeurs aberrantes. Corriger les constantes de `src/data.py`.

## Variables recommandées (toutes calculées sans information future)

| Variable | Calcul | Explication physique |
| --- | --- | --- |
| `efc_since_cu` | EFC − EFC au dernier CU | Usure accumulée depuis la dernière mesure fiable du SoH |
| `sqrt_age` | √(âge en jours) | Forme typique du vieillissement calendaire (SEI) |
| `delta_age_cible` | âge estimé à l'EFC cible − âge à l'origine | Temps qui va s'écouler, donc vieillissement calendaire à venir |
| `temp_moy`, `temp_charge_moy` | Moyenne glissante de la température, globale et pendant la charge | Chaleur → SEI ; froid en charge → dépôt de lithium |
| `soc_min`, `soc_max`, `soc_fenetre` | Bornes de la fenêtre de SoC (ou de tension) sur les derniers EFC | Un SoC élevé accélère la SEI ; une fenêtre large augmente l'usure par cycle |
| `pente_recente` | Pente du SoH sur les derniers CU (cellule en cours uniquement) | Vitesse de dégradation actuelle |
| `n_cu` | Nombre de check-ups déjà observés | Fiabilité de la pente estimée (sert au rétrécissement) |
| `corpus` | Identifiant du corpus | Type d'essai ; base du transfert d'apprentissage |

## Règles

1. Une variable à l'origine n'utilise que les lignes jusqu'à l'origine, de la même cellule.
2. Sauvegarder le jeu final dans `data/features.parquet` et documenter chaque variable dans `notebooks/` (nom, unité, calcul, explication).
3. Premier graphique : SoH en fonction des EFC, une courbe par cellule, couleur selon la condition ; repérer les cassures.
