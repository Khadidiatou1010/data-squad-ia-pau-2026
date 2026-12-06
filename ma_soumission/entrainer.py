"""Entraîne la forêt V4 sur train.parquet et écrit model.joblib (à lancer depuis la racine du dépôt).

    python ma_soumission/entrainer.py                         # toutes les cellules (soumission)
    python ma_soumission/entrainer.py --exclure cellules.txt  # sans certaines cellules (test honnête)
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
sys.path.insert(0, str(RACINE))
from src import foret_4versions as F      # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(RACINE / "data" / "train.parquet"))
p.add_argument("--exclure", default=None, help="fichier texte : une cellule à exclure par ligne")
p.add_argument("--sortie", default=str(ICI / "model.joblib"))
a = p.parse_args()

df = pd.read_parquet(a.data).sort_values(["cell_id", "point_index"]).reset_index(drop=True)
if a.exclure:
    ex = set(Path(a.exclure).read_text().split())
    df = df[~df["cell_id"].isin(ex)]
print(f"Entraînement V4 sur {df['cell_id'].nunique()} cellules…")
m = F.fit(df, "V4_V3_plus_M3")
joblib.dump({k: m[k] for k in ("foret", "m3", "prior", "colonnes")}, a.sortie, compress=3)
print("Écrit :", a.sortie)
