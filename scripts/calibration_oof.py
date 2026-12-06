"""Écrit <dossier>/calibration.csv : quantiles 5 % / 95 % des erreurs HORS-ÉCHANTILLON par horizon.

Le modèle final figé (ma_soumission/model.joblib) a vu toutes les cellules : on ne peut pas mesurer son
incertitude sur le train. On la mesure sur la version réentraînable du même modèle (src/models/<nom>.py,
avec fit/predict), en validation croisée par cellule, et on livre le résultat avec le modèle figé.
L'interface utilise alors une bande à 90 % honnête.

Usage (racine du dépôt) :
    python scripts/calibration_oof.py <nom_dans_src_models> [dossier=ma_soumission] [nb_cellules=60]
Format écrit : bin_max, q05, q95, mae, n (bin_max = borne haute de la tranche d'horizon en EFC).
Les équipes qui ont déjà leurs résidus hors-échantillon peuvent écrire ce fichier elles-mêmes.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import pandas as pd  # noqa: E402

from bms import data as D  # noqa: E402
from bms import models as M  # noqa: E402

if len(sys.argv) < 2:
    sys.exit(__doc__)
name = sys.argv[1]
out_dir = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "ma_soumission")
n_cells = int(sys.argv[3]) if len(sys.argv) > 3 else 60

models = M.available()
if name not in models or models[name]["kind"] != "entrainable":
    sys.exit(f"{name} n'est pas un modèle réentraînable de src/models/ (disponibles : "
             f"{[k for k, v in models.items() if v['kind'] == 'entrainable']})")
df, demo = D.load_fleet_data(None)
if demo:
    print("ATTENTION : data/train.parquet absent, calibration sur données synthétiques (inutilisable).")
key = f"{df['cell_id'].nunique()}-{len(df)}"
cal = M.calibration(name, models[name]["version"], df, key, max_cells=n_cells)
cal["bin_max"] = M.HORIZON_BINS[1:]
out = cal[["bin_max", "q05", "q95", "mae", "n"]]
out_dir.mkdir(exist_ok=True)
out.to_csv(out_dir / "calibration.csv", index=False)
print(out.to_string(index=False))
print(f"-> {out_dir / 'calibration.csv'} (modèle source : {name}, {n_cells} cellules hors-échantillon)")
