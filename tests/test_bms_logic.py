"""Tests de la logique BMS (sans navigateur) : import, contrôle qualité, quarantaine, audit, inbox.

Lancer : python -m pytest tests/test_bms_logic.py -q
Utilise un dossier de registre temporaire : ne touche pas au registre réel.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import streamlit as st  # noqa: E402
from bms import config as C  # noqa: E402
from bms import data as D  # noqa: E402
from bms import ingest as I  # noqa: E402
from bms import models as M  # noqa: E402
from bms import security as S  # noqa: E402
from bms.demo_data import FEATURES, make_demo_train  # noqa: E402


@pytest.fixture()
def env(tmp_path, monkeypatch):
    reg = tmp_path / "reg"
    for name, val in {"REGISTRY_DIR": reg, "EXTERNAL_DIR": reg / "external", "INBOX_DIR": reg / "inbox",
                      "QUARANTINE_DIR": reg / "quarantine", "STATE_FILE": reg / "state.json",
                      "SETTINGS_FILE": reg / "settings.json", "AUDIT_FILE": reg / "audit_log.jsonl"}.items():
        monkeypatch.setattr(C, name, val)
    st.session_state["user"] = {"login": "test", "role": "admin", "name": "Test"}
    df = make_demo_train(n_cells=(6, 2, 2)).copy()
    doms = sorted(df["domain_id"].unique())
    df["corpus"] = df["domain_id"].map({d: f"Corpus {chr(65 + k)}" for k, d in enumerate(doms)})
    state = D.init_state(df)
    return df, state, D.load_settings()


def _csv(df_rows):
    return df_rows[FEATURES].to_csv(index=False).encode()


def test_import_valid_then_duplicate(env):
    df, state, settings = env
    cell = df[df["cell_id"] == df["cell_id"].iloc[0]]
    data = _csv(cell.iloc[:50])
    report, ok, msg = I.ingest_bytes(state, "BAT-EXT-01", "vol1.csv", data, settings)
    assert ok, (msg, report)
    assert len(D.history(df, state, "BAT-EXT-01")) == 50
    # même fichier : refusé (empreinte déjà vue)
    _, ok2, msg2 = I.ingest_bytes(state, "BAT-EXT-01", "vol1.csv", data, settings)
    assert not ok2 and "déjà" in msg2
    # suite de la série : acceptée ; retour en arrière : refusé
    assert I.ingest_bytes(state, "BAT-EXT-01", "vol2.csv", _csv(cell.iloc[50:80]), settings)[1]
    assert not I.ingest_bytes(state, "BAT-EXT-01", "vol3.csv", _csv(cell.iloc[10:20]), settings)[1]
    assert S.verify_audit()[0]


def test_invalid_file_goes_to_quarantine(env):
    df, state, settings = env
    bad = df.iloc[:20].copy()
    bad.loc[bad.index[3], "v_mean"] = 9.9           # tension impossible
    report, ok, msg = I.ingest_bytes(state, "BAT-EXT-02", "bad.csv", _csv(bad), settings)
    assert not ok and "quarantaine" in msg
    assert any(C.QUARANTINE_DIR.iterdir())
    missing = I.ingest_bytes(state, "BAT-EXT-03", "x.csv", b"EFC,age_days\n1,2\n", settings)
    assert not missing[1] and (missing[0]["niveau"] == "erreur").any()


def test_audit_tamper_detected(env):
    S.audit("a"); S.audit("b"); S.audit("c")
    assert S.verify_audit()[0]
    lines = C.AUDIT_FILE.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace('"b"', '"B"')
    C.AUDIT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not S.verify_audit()[0]


def test_forecast_is_out_of_fold(env):
    df, state, settings = env
    cell = df["cell_id"].iloc[0]
    fmap = M.folds(df, "k")
    assert cell in fmap
    h = D.history(df, state, cell)
    fc = M.forecast("mean_rate", df, state, cell, len(h) - 1, D.full_series(df, state, cell), settings)
    g = fc["grid"]
    assert np.isfinite(g["pred"]).all() and (g["low"] <= g["pred"] + 1e-9).all() and (g["high"] >= g["pred"] - 1e-9).all()
    assert M.status(fc, settings) in C.STATUS


def test_inbox(env):
    df, state, settings = env
    C.INBOX_DIR.mkdir(parents=True)
    cell = df[df["cell_id"] == df["cell_id"].iloc[1]]
    (C.INBOX_DIR / "BAT-INBOX-1__vol.csv").write_bytes(_csv(cell.iloc[:30]))
    (C.INBOX_DIR / "bat-inbox-2__vide.csv").write_bytes(b"")
    out = I.process_inbox(state, settings)
    assert [r["accepté"] for r in out] == [True, False]


# ------------------------------------------------------------------------------------------------
# Modèle figé (dossier de soumission + .joblib)
# ------------------------------------------------------------------------------------------------
class _Piege:
    """Objet dont la désérialisation lancerait une commande système."""
    def __reduce__(self):
        import os
        return (os.system, ("echo PIEGE",))


def test_safe_loader_refuses_malicious_joblib(tmp_path):
    import joblib
    from bms.safe_load import ForbiddenClass, safe_joblib
    f = tmp_path / "piege.joblib"
    joblib.dump({"est": _Piege()}, f)
    with pytest.raises(ForbiddenClass):
        with safe_joblib():
            joblib.load(f)


def _make_package(d):
    """Petit paquet au format de ma_soumission : submission.py + features.py + model.joblib."""
    import joblib
    from sklearn.dummy import DummyRegressor
    d.mkdir()
    (d / "features.py").write_text("COLS = ['EFC', 'soh_last_cu']\n")
    (d / "submission.py").write_text(
        "from pathlib import Path\nimport joblib\nimport numpy as np\nimport features as ft\n"
        "def load_model():\n    return joblib.load(Path(__file__).resolve().parent / 'model.joblib')\n"
        "def predict(model, history_df, target_efc):\n"
        "    last = history_df[ft.COLS].iloc[-1]\n"
        "    soh = 100.0 if np.isnan(last['soh_last_cu']) else float(last['soh_last_cu'])\n"
        "    t = np.asarray(target_efc, float)\n"
        "    return soh - model['rate'] * (t - last['EFC']) + model['est'].predict(np.zeros((len(t), 1)))\n")
    joblib.dump({"rate": 0.02, "est": DummyRegressor(constant=0.0, strategy="constant").fit([[0]], [0])},
                d / "model.joblib")


def test_frozen_package_is_loaded_and_used(env, tmp_path, monkeypatch):
    df, state, settings = env
    pkg = tmp_path / "paquet_test"
    _make_package(pkg)
    monkeypatch.setenv("BMS_MODEL_DIRS", str(pkg))
    monkeypatch.setattr(C, "PACKAGE_DIRS", [])
    M.discover.clear()
    models = M.available()
    assert models["paquet_test"]["kind"] == "fige"
    assert "sklearn.dummy.DummyRegressor" in models["paquet_test"]["classes"]
    cell = df["cell_id"].iloc[0]
    h = D.history(df, state, cell)
    fc = M.forecast("paquet_test", df, state, cell, len(h) - 1, D.full_series(df, state, cell), settings)
    assert np.isfinite(fc["grid"]["pred"]).all()
    assert fc["kind"] == "fige" and not fc["interval_honest"]          # pas de calibration.csv
    # avec calibration.csv livré : bande déclarée honnête
    pd_ = __import__("pandas")
    pd_.DataFrame({"bin_max": M.HORIZON_BINS[1:], "q05": -1.0, "q95": 1.0}).to_csv(pkg / "calibration.csv", index=False)
    M.discover.clear()
    fc2 = M.forecast("paquet_test", df, state, cell, len(h) - 1, D.full_series(df, state, cell), settings)
    assert fc2["interval_honest"]
    M.discover.clear()


def test_team_model_if_present(env):
    """Si ma_soumission/model.joblib est là : il se charge en mode sûr et prédit des valeurs finies."""
    if not (ROOT / "ma_soumission" / "model.joblib").exists():
        pytest.skip("ma_soumission/model.joblib absent")
    df, state, settings = env
    M.discover.clear()
    info = M.all_models().get("ma_soumission")
    assert info is not None and info["error"] is None, info and info["error"]
    cell = df["cell_id"].iloc[0]
    h = D.history(df, state, cell)
    fc = M.forecast("ma_soumission", df, state, cell, len(h) - 1, D.full_series(df, state, cell), settings)
    assert np.isfinite(fc["grid"]["pred"]).all() and 0 < fc["soh_now"] <= 110


def test_report_and_demo_preparation(env):
    from bms import demo as DM
    from bms import diagnostics as G
    from bms import report as R
    df, state, settings = env
    cell = df["cell_id"].iloc[0]
    h = D.history(df, state, cell)
    fc = M.forecast("mean_rate", df, state, cell, len(h) - 1, D.full_series(df, state, cell), settings)
    assert "reliable_until" in fc
    page, digest = R.build(cid=cell, corpus="Corpus A", group="", fc=fc, status_label="Apte", settings=settings,
                           hist=h, top_causes=[{"cause": "Haute température", "facteur": 1.2, "score": 80, "advice": "x"}],
                           calendar=G.calendar_vs_cycling(h), climate=None, user={"login": "t", "role": "admin"},
                           model_label="mean_rate", generated_at=D.now_iso())
    assert page.startswith("<!DOCTYPE html>") and "<svg" in page and digest in page
    fleet = __import__("pandas").DataFrame([
        {"cell": c, "status": "watch" if k % 2 else "ok", "Corpus": "Corpus A", "SoH estimé (%)": 90 - k}
        for k, c in enumerate(D.cell_ids(state))])
    demo_cell, why = DM.pick_demo_cell(df, state, fleet)
    members = DM.build_demo_battery(df, state, fleet, demo_cell)
    assert demo_cell in members and len(members) <= DM.DEMO_SIZE
    assert all(state["group"][c] == DM.DEMO_BATTERY for c in members)
