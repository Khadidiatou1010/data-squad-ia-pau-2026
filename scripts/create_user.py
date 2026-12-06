"""Crée un compte pour l'interface BMS et affiche le bloc à coller dans .streamlit/secrets.toml.

Usage : python scripts/create_user.py <identifiant> <lecteur|technicien|ingenieur|admin> ["Nom affiché"]
Le mot de passe est demandé sans écho et n'est jamais écrit en clair.
"""
import getpass
import hashlib
import secrets
import sys

ROLES = ("lecteur", "technicien", "ingenieur", "admin")

if len(sys.argv) < 3 or sys.argv[2] not in ROLES:
    sys.exit(__doc__)
login, role = sys.argv[1], sys.argv[2]
name = sys.argv[3] if len(sys.argv) > 3 else login
pwd = getpass.getpass("Mot de passe (12 caractères minimum) : ")
if len(pwd) < 12 or pwd != getpass.getpass("Confirmation : "):
    sys.exit("Mot de passe trop court ou confirmation différente.")
salt = secrets.token_hex(16)
digest = hashlib.pbkdf2_hmac("sha256", pwd.encode(), bytes.fromhex(salt), 200_000).hex()
print(f"""
# --- à ajouter dans .streamlit/secrets.toml (fichier ignoré par git) ---
[auth]
enabled = true

[auth.users.{login}]
name = "{name}"
role = "{role}"
salt = "{salt}"
hash = "{digest}"
""")
