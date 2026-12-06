"""Sécurité : authentification par rôles, expiration de session, journal d'audit chaîné.

Comptes : .streamlit/secrets.toml (déjà ignoré par git), créés avec scripts/create_user.py :

    [auth]
    enabled = true
    [auth.users.jdupont]
    name = "J. Dupont"
    role = "technicien"          # lecteur | technicien | ingenieur | admin
    salt = "..."                 # hex
    hash = "..."                 # PBKDF2-HMAC-SHA256, 200 000 itérations

Sans ce fichier : mode démonstration (pas de mot de passe, rôle choisi dans la barre latérale).
Journal d'audit : data/bms_registry/audit_log.jsonl ; chaque ligne contient l'empreinte SHA-256
de la précédente : toute modification a posteriori casse la chaîne et se voit à la vérification.
"""
import hashlib
import hmac
import json
import time

import streamlit as st

from . import config as C
from .data import now_iso

ITERATIONS = 200_000
MAX_FAILS, LOCK_SECONDS = 5, 60


def hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), ITERATIONS).hex()


def _auth_conf() -> dict | None:
    try:
        conf = st.secrets.get("auth", None)
    except Exception:                                   # pas de secrets.toml
        return None
    if not conf or not conf.get("enabled", False):
        return None
    return conf


def auth_enabled() -> bool:
    return _auth_conf() is not None


def current_user() -> dict | None:
    return st.session_state.get("user")


def logout(reason: str = ""):
    u = current_user()
    if u:
        audit("deconnexion", details=reason or "manuelle")
    st.session_state.pop("user", None)


def require_login(settings: dict) -> dict:
    """Affiche l'écran de connexion si besoin ; renvoie l'utilisateur connecté."""
    conf = _auth_conf()
    if conf is None:                                    # mode démonstration
        role = st.session_state.get("demo_role", "ingenieur")
        st.session_state["user"] = {"login": "demo", "name": "Démonstration", "role": role, "demo": True}
        return st.session_state["user"]

    u = current_user()
    timeout = settings.get("session_timeout_min", 30) * 60
    if u and time.time() - st.session_state.get("last_seen", 0) > timeout:
        logout("expiration de session")
        st.warning("Session expirée après inactivité : reconnectez-vous.")
        u = None
    if u:
        st.session_state["last_seen"] = time.time()
        return u

    _login_form(conf)
    st.stop()


def _login_form(conf):
    left, mid, right = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("<div class='login-card'><h2>🔋 BMS Cellules</h2><p>Accès réservé au personnel habilité.</p></div>",
                    unsafe_allow_html=True)
        locked_until = st.session_state.get("locked_until", 0)
        with st.form("login"):
            login = st.text_input("Identifiant")
            pwd = st.text_input("Mot de passe", type="password")
            ok = st.form_submit_button("Se connecter", width="stretch", type="primary")
        if ok:
            if time.time() < locked_until:
                st.error("Trop d'essais : réessayez dans une minute.")
                return
            users = conf.get("users", {})
            rec = users.get(login)
            good = bool(rec) and hmac.compare_digest(hash_password(pwd, rec["salt"]), rec["hash"])
            if good:
                st.session_state["user"] = {"login": login, "name": rec.get("name", login),
                                            "role": rec.get("role", "lecteur"), "demo": False}
                st.session_state["last_seen"] = time.time()
                st.session_state["fails"] = 0
                audit("connexion")
                st.rerun()
            else:
                st.session_state["fails"] = st.session_state.get("fails", 0) + 1
                audit("echec_connexion", details=f"identifiant={login!r}", user_override=login or "?")
                if st.session_state["fails"] >= MAX_FAILS:
                    st.session_state["locked_until"] = time.time() + LOCK_SECONDS
                st.error("Identifiant ou mot de passe incorrect.")


def can(permission: str) -> bool:
    u = current_user() or {}
    return bool(C.ROLES.get(u.get("role", "lecteur"), {}).get(permission, False))


# ----------------------------------------------------------------------------------
# Journal d'audit chaîné
# ----------------------------------------------------------------------------------
def _last_hash() -> str:
    if not C.AUDIT_FILE.exists():
        return "0" * 64
    last = ""
    with open(C.AUDIT_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    return json.loads(last)["hash"] if last else "0" * 64


def audit(action: str, cell: str = "", details: str = "", user_override: str | None = None, **extra):
    u = current_user() or {}
    entry = {"ts": now_iso(), "user": user_override or u.get("login", "?"), "role": u.get("role", "?"),
             "action": action, "cell": cell, "details": details, **extra, "prev": _last_hash()}
    entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    C.AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(C.AUDIT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_audit() -> list[dict]:
    if not C.AUDIT_FILE.exists():
        return []
    with open(C.AUDIT_FILE, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def verify_audit() -> tuple[bool, int, str]:
    """(intègre ?, nb d'entrées, message)."""
    prev = "0" * 64
    entries = read_audit()
    for i, e in enumerate(entries):
        h = e.get("hash")
        body = {k: v for k, v in e.items() if k != "hash"}
        if body.get("prev") != prev:
            return False, len(entries), f"Chaîne rompue à l'entrée {i + 1} (lien vers la précédente invalide)."
        if hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != h:
            return False, len(entries), f"Entrée {i + 1} modifiée après écriture."
        prev = h
    return True, len(entries), "Journal intègre : aucune entrée modifiée, insérée ou retirée en cours de chaîne."


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
