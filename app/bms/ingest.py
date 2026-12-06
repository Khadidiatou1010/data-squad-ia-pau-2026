"""Chaîne d'intégration d'un fichier post-vol (utilisée par l'interface et par scripts/ingest_inbox.py).

contrôle qualité -> refus + quarantaine, ou enregistrement -> journal d'audit (empreinte SHA-256 du fichier).
"""
import re
import shutil
from datetime import datetime

from . import config as C
from . import data as D
from . import security as S
from . import validation as V

CELL_ID = re.compile(r"^[A-Z0-9][A-Z0-9_-]{2,23}$")


def already_ingested(sha: str) -> bool:
    return any(e.get("sha256") == sha and e.get("action") == "import_fichier" for e in S.read_audit())


def ingest_bytes(state: dict, cid: str, filename: str, data: bytes, settings: dict, group: str = "",
                 commit: bool = True):
    """Renvoie (rapport, accepté, message). N'écrit rien si commit=False (prévisualisation)."""
    sha = S.file_sha256(data)
    if not CELL_ID.match(cid):
        return None, False, "Identifiant de cellule invalide (majuscules, chiffres, - ou _, 3 à 24 caractères)."
    if cid in state["cursor"]:
        return None, False, "Cette cellule appartient au jeu de référence : l'import par fichier concerne les cellules hors train."
    if already_ingested(sha):
        return None, False, "Ce fichier exact a déjà été intégré (même empreinte SHA-256) : import refusé."
    try:
        new = V.read_upload(filename, data)
    except Exception as e:
        return None, False, f"Lecture impossible : {type(e).__name__}: {e}"
    prev = D.history(None, state, cid) if D.is_external(state, cid) else None
    report, clean = V.validate(new, prev, settings)
    if not commit:
        return report, clean is not None, "prévisualisation"
    if clean is None:
        C.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        q = C.QUARANTINE_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{cid}_{filename}"
        q.write_bytes(data)
        S.audit("import_refuse", cell=cid, details=f"{filename} : {', '.join(report.loc[report['niveau'] == 'erreur', 'contrôle'])}",
                sha256=sha)
        return report, False, f"Fichier refusé et placé en quarantaine ({q.name})."
    D.append_external(state, cid, clean, group)
    D.save_state(state)
    alerts = report.loc[report["niveau"] == "alerte", "contrôle"].tolist()
    S.audit("import_fichier", cell=cid, details=f"{filename} : {len(clean)} résumés" + (f" ; alertes : {', '.join(alerts)}" if alerts else ""),
            sha256=sha)
    return report, True, f"{len(clean)} résumés intégrés pour {cid}."


def process_inbox(state: dict, settings: dict) -> list[dict]:
    """Traite data/bms_registry/inbox/<CELLULE>__<nom>.csv|parquet ; déplace les fichiers traités."""
    C.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    done = C.INBOX_DIR / "traites"
    done.mkdir(exist_ok=True)
    out = []
    for p in sorted(C.INBOX_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".csv", ".parquet"):
            continue
        cid = p.name.split("__")[0].upper()
        report, ok, msg = ingest_bytes(state, cid, p.name, p.read_bytes(), settings)
        if ok:
            shutil.move(str(p), done / p.name)
        else:
            C.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), C.QUARANTINE_DIR / f"inbox_{datetime.now():%Y%m%d-%H%M%S}_{p.name}")
        out.append({"fichier": p.name, "cellule": cid, "accepté": ok, "message": msg})
    return out
