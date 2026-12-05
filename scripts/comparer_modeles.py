"""Compare les modèles de src/models/ avec le protocole officiel, sur ta machine.

Depuis la racine du dépôt (là où il y a src/ et data/) :
    .venv\\Scripts\\python scripts\\comparer_modeles.py                  (Windows)
    .venv/bin/python scripts/comparer_modeles.py                       (Mac / Linux)
Options :
    --modeles taux_global arx hybride     ne lancer que ceux-là
    --rapide                              2 groupes de cellules au lieu de 5 (environ 2,5 fois plus vite)
    --transfert                           ajoute la validation « un corpus laissé de côté »
Résultat : affiché à l'écran et enregistré dans results/tableau_resultats.csv (le même tableau que
le notebook A_evaluation).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import experiments as xp  # noqa: E402
from src import metrics  # noqa: E402
from src.data import load_train  # noqa: E402

ORDRE = ["mean_rate", "taux_global", "pente_retrecie", "semi_empirique", "arx", "gbm_delta", "hybride",
         "ensemble"]

ap = argparse.ArgumentParser()
ap.add_argument("--modeles", nargs="*", default=None)
ap.add_argument("--rapide", action="store_true")
ap.add_argument("--transfert", action="store_true")
args = ap.parse_args()

df = load_train()
dispo = xp.list_models()
modeles = args.modeles or [m for m in ORDRE if m in dispo]
n_splits = 2 if args.rapide else 5
print(f"{df['cell_id'].nunique()} cellules · {len(df)} lignes · modèles : {modeles}\n")

lignes = []
for nom in modeles:
    t0 = time.time()
    p = xp.evaluate_pairs(nom, df, "cellules", n_splits=n_splits)
    xp.record(nom, "cv_cellules" if n_splits == 5 else "cv_cellules_rapide", p)
    r = {"modele": nom, "protocole": f"par cellule ({n_splits} groupes)", **metrics.resume(p)}
    lignes.append(r)
    print(f"{nom:16s} MAE_macro = {r['mae_macro']:.3f}  biais = {r['biais_moyen']:+.2f}  "
          f"({time.time() - t0:.0f} s)")
    if args.transfert:
        t0 = time.time()
        p = xp.evaluate_pairs(nom, df, "corpus")
        xp.record(nom, "transfert_corpus", p)
        r = {"modele": nom, "protocole": "transfert corpus", **metrics.resume(p)}
        lignes.append(r)
        print(f"{'':16s} transfert : MAE_macro = {r['mae_macro']:.3f}  ({time.time() - t0:.0f} s)")

tab = pd.DataFrame(lignes).sort_values(["protocole", "mae_macro"])
cols = [c for c in ["modele", "protocole", "mae_macro", "erreur_p90", "mae_pire_cellule", "biais_moyen",
                    "part_optimiste"] if c in tab]
print("\n" + tab[cols].round(3).to_string(index=False))
