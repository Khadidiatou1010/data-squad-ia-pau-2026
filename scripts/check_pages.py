"""Vérification complète de l'interface, sans navigateur : chaque page s'exécute-t-elle, et en combien de temps ?

Usage (racine du dépôt) :   python scripts/check_pages.py
N'affiche que des agrégats (nombre de cellules, de modèles, statuts, durées), jamais de lignes de données.
Code de sortie 0 si tout est bon, 1 sinon.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [("Parc de cellules", None), ("Retour de vol", "views/saisie.py"), ("Fiche cellule", "views/prevision.py"),
         ("Diagnostic", "views/diagnostic.py"), ("Impact climatique", "views/climat.py"),
         ("Modèles, audit & sécurité", "views/admin.py")]


def main() -> int:
    ok = True
    print(f"Données : {'data/train.parquet' if (ROOT / 'data' / 'train.parquet').exists() else 'SYNTHÉTIQUES (train.parquet absent)'}")
    if (ROOT / "data" / "train.parquet").exists():
        d = pd.read_parquet(ROOT / "data" / "train.parquet", columns=["cell_id", "domain_id"])
        print(f"  {d['cell_id'].nunique()} cellules, {d['domain_id'].nunique()} corpus, {len(d)} lignes")

    from bms import models as M
    t = time.time()
    models = M.all_models()
    print(f"\nModèles ({time.time() - t:.1f} s) :")
    for n, i in models.items():
        etat = "chargé" if i["module"] else f"ERREUR : {i['error']}"
        extra = f" · avertissements : {i['warnings']}" if i.get("warnings") else ""
        print(f"  - {n:<20} {('figé' if i['kind'] == 'fige' else 'réentraîné par pli'):<20} {i['version']}  {etat}{extra}")
        ok &= i["module"] is not None or n != "ma_soumission"
    if "ma_soumission" not in models:
        print("  ATTENTION : ma_soumission/ introuvable (submission.py, features.py, model.joblib)")

    print("\nPages :")
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=1800)
    for name, path in PAGES:
        t = time.time()
        if path:
            at.switch_page(path)
        at.run()
        dt = time.time() - t
        exc = [e.message if hasattr(e, "message") else str(e) for e in at.exception]
        errs = [e.value for e in at.error]
        status = "OK " if not exc else "ÉCHEC"
        ok &= not exc
        print(f"  {status} {name:<28} {dt:6.1f} s" + (f"  exception : {exc[0][:300]}" if exc else "")
              + (f"  erreurs affichées : {len(errs)}" if errs else ""))
        if path is None and not exc:
            tabs = [d.value for d in at.dataframe if "Statut" in d.value.columns and "Cellule" in d.value.columns]
            if tabs:
                print("      statuts : " + ", ".join(f"{k} = {v}" for k, v in tabs[0]["Statut"].value_counts().items()))
    print("\nRÉSULTAT :", "tout fonctionne" if ok else "au moins un problème (voir ci-dessus)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
