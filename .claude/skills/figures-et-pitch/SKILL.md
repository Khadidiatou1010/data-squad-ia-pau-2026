---
name: figures-et-pitch
description: À utiliser pour faire une figure, un tableau de résultats, la documentation.pdf ou les slides du Data Challenge IA Pau (défi Daher) : style commun, figures obligatoires, structure du pitch.
---

# Figures et pitch — défi batterie Daher

Textes des figures et des slides en français. Utiliser `src/style.py` (`setup()`, `COULEURS_MODELES`, `COULEURS_CONDITIONS`, `seuil(ax)`).

## Style

- Une couleur fixe par modèle et par condition ; `mean_rate` toujours en gris.
- Axes titrés avec unité : « EFC », « SoH (%) », « MAE_macro (points de SoH) », « Part des cellules d'entraînement (%) ».
- Seuil de 80 % en pointillé ; incertitude en bande semi-transparente.
- Titre = le message en une phrase. Export PNG 200 dpi dans `figures/`.

## Figures obligatoires

1. SoH en fonction des EFC, une courbe par cellule, couleur par condition.
2. Tableau des modèles : MAE_macro (validation par cellule), MAE sur le corpus de transfert, temps d'entraînement ; meilleur en gras.
3. **Courbe d'apprentissage** : MAE_macro en fonction de la part de cellules d'entraînement (10, 25, 50, 100 %), une ligne par modèle, GRU inclus.
4. Une prévision depuis une origine sur une cellule test : historique, check-ups, trajectoire prévue avec bande, vraie trajectoire.
5. Effet des conditions : vitesse de dégradation selon la température et la fenêtre de SoC (lien avec la SEI et le dépôt de lithium).
6. Capture de l'interface Streamlit.

## Structure du pitch

1. Le problème de Daher : prévoir le SoH avec moins d'essais.
2. Les données et la physique (figure 1 et 5).
3. Le protocole : validation par cellule, MAE_macro officielle.
4. Les modèles (figure 2).
5. Le cœur : moins de données (figure 3) et transfert entre corpus.
6. Une prévision concrète avec incertitude (figure 4).
7. Démo de l'interface (axe 5).
8. Limites, essais vs avion réel (axe 4), recommandation à Daher.

## Règles

Aucun chiffre sans fichier de `results/` derrière ; 3 ou 4 références au maximum ; une phrase sur la vérification des réponses de l'IA ; une idée par slide, 3 puces au plus. `documentation.pdf` reprend la même structure en 4 à 6 pages.
