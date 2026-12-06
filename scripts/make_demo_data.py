"""Écrit data/demo_train.parquet : données SYNTHÉTIQUES au schéma officiel (aucune donnée Daher).

Utile pour tester l'interface sur une machine sans les vraies données. L'interface n'en a pas besoin :
sans data/train.parquet, elle génère ces données en mémoire.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from bms.demo_data import make_demo_train  # noqa: E402

out = ROOT / "data" / "demo_train.parquet"
out.parent.mkdir(exist_ok=True)
df = make_demo_train()
df.to_parquet(out, index=False)
print(f"{out} : {len(df)} lignes, {df['cell_id'].nunique()} cellules (synthétiques)")
