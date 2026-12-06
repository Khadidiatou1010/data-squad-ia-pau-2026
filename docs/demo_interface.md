# Démo de l'interface BMS Cellules (3 minutes)

Fil rouge : un avion atterrit, les données de chaque cellule de sa batterie arrivent, l'outil dit si la
batterie peut repartir, pourquoi ses cellules s'usent et ce que cela coûte en CO₂.

## Avant de monter sur scène (10 minutes avant)

1. `streamlit run app/app.py` (le premier calcul du parc prend quelques secondes, ensuite tout est en cache).
2. Barre latérale : rôle « Ingénieur fiabilité », puis **🎬 Préparer la démo** : la cellule de démonstration
   (sous surveillance, cause nette) est sélectionnée et la batterie BAT-DEMO est composée.
3. Activer **🎤 Mode présentation** (polices plus grandes, détails techniques masqués).
4. Ouvrir `docs/demo_interface.mp4` dans un autre onglet (vidéo de secours, `python scripts/record_demo.py`).

## Déroulé

| Temps | Page | Clics | Phrase |
|---|---|---|---|
| 0:00 | Parc de cellules | montrer la carte des risques, puis la vue batterie BAT-DEMO | « Nous suivons chaque cellule : une batterie est un assemblage de cellules, et la plus faible fixe sa fin de vie. Le statut est conservateur : il décide sur la borne basse de l'intervalle à 90 %. » |
| 0:30 | Retour de vol : import | « une batterie (toutes ses cellules) » → BAT-DEMO → Intégrer | « À l'atterrissage, les données passent un contrôle qualité, chaque cellule est mise à jour, la batterie prend l'état de sa cellule la plus faible, et tout est tracé. » |
| 1:00 | Fiche cellule & prévision | déplacer le curseur d'origine, montrer bande, vérité, erreur ; comparer à mean_rate | « C'est la demande de Daher : à partir de n'importe quelle origine, le SoH prévu à chaque horizon. Notre modèle final a vu ces cellules : l'erreur affichée est optimiste, notre score honnête est celui de la validation croisée. » |
| 1:45 | Fiche cellule | Préparer le rapport → Télécharger | « Le technicien repart avec un rapport signé, dont l'empreinte est inscrite au journal. » |
| 2:00 | Diagnostic de dégradation | carte température × SoC, flux causes → effets | « Les données montrent où le parc s'use le plus vite ; pour cette cellule, la cause principale est… et voici la recommandation. Nos données mesurent la capacité, pas la résistance. » |
| 2:35 | Impact climatique | nuage usure / empreinte, curseur d'allongement | « Une cellule qui s'use deux fois plus vite coûte presque deux fois plus de CO₂ par kWh : bien la gérer, c'est décarboner. » |
| 2:50 | Modèles, audit & sécurité | onglet Modèles (version approuvée), onglet Journal (intègre) | « Le modèle est chargé en mode restreint, sa version est approuvée, chaque décision est tracée. » |

## Questions probables et réponses courtes

- **Pourquoi la cellule et pas la batterie ?** Les données sont mesurées par cellule ; la batterie se déduit de sa cellule la plus faible (vue batterie).
- **L'erreur affichée est-elle fiable ?** Pour le modèle figé, non sur les cellules du train (il les a vues) : on cite la validation croisée. mean_rate, lui, est réentraîné sans la cellule affichée.
- **Que veut dire « extrapolation peu fiable » ?** Au-delà de cet horizon, la prévision remonte, ce qu'une cellule ne fait pas : le modèle sort de ce qu'il a appris.
- **Le diagnostic prouve-t-il la cause ?** Non : association statistique sur le parc, éclairée par le schéma physique de Birkl et al. (2017).
