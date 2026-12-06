"""Test de fumée de l'interface : chaque page s'exécute sans exception (données réelles ou synthétiques).

Lancer : python -m pytest tests/test_interface.py -q
"""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["views/flotte.py", "views/saisie.py", "views/prevision.py", "views/diagnostic.py",
         "views/climat.py", "views/admin.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file("../app/app.py", default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    at.switch_page(page)
    at.run()
    assert not at.exception, f"{page}: {at.exception}"


def test_login_required_then_role_applied():
    """Avec des comptes dans les secrets : écran de connexion, refus du mauvais mot de passe, accès ensuite."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from bms.security import hash_password
    salt = "ab" * 16
    at = AppTest.from_file("../app/app.py", default_timeout=600)
    at.secrets["auth"] = {"enabled": True, "users": {"lecteur1": {
        "name": "Lecteur Test", "role": "lecteur", "salt": salt, "hash": hash_password("mot-de-passe-solide", salt)}}}
    at.run()
    assert not at.exception
    assert not any("Parc de cellules" in m.value for m in at.markdown if "bms-hero" in m.value)   # rien d'affiché
    at.text_input[0].input("lecteur1")
    at.text_input[1].input("faux")
    at.button[0].click()
    at.run()
    assert at.error and "user" not in at.session_state
    at.text_input[0].input("lecteur1")
    at.text_input[1].input("mot-de-passe-solide")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert at.session_state["user"]["role"] == "lecteur"
    at.switch_page("views/saisie.py")
    at.run()
    assert any("lecteur" in w.value for w in at.warning)                  # import interdit à ce rôle
