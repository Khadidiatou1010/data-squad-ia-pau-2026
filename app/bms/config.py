"""Constantes de l'interface BMS (chemins, seuils, couleurs).

Tout ce qui est réglable par un administrateur est sauvegardé dans
data/bms_registry/settings.json (jamais versionné) ; ces valeurs sont les défauts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # racine du dépôt
DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.parquet"
REGISTRY_DIR = DATA_DIR / "bms_registry"            # état du BMS (ignoré par git, comme tout data/)
EXTERNAL_DIR = REGISTRY_DIR / "external"            # historiques des cellules importées
INBOX_DIR = REGISTRY_DIR / "inbox"                  # boîte de dépôt automatique
QUARANTINE_DIR = REGISTRY_DIR / "quarantine"        # fichiers refusés
STATE_FILE = REGISTRY_DIR / "state.json"
SETTINGS_FILE = REGISTRY_DIR / "settings.json"
AUDIT_FILE = REGISTRY_DIR / "audit_log.jsonl"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "src" / "models"
# Modèles figés : dossiers de soumission (submission.py + model.joblib…), cherchés dans cet ordre,
# plus submissions/*/ et la variable d'environnement BMS_MODEL_DIRS (chemins séparés par « : » ou « ; »)
PACKAGE_DIRS = ["ma_soumission", "modele_final"]

# --- Protocole officiel ----------------------------------------------------------
STRIDE = 8                      # cibles à +8, +16, ... lignes (comme evaluate_future_soh.py)
EOL_THRESHOLD = 80.0            # fin de vie (%)
NOMINAL_AH = 30.0               # capacité nominale d'une cellule (Ah)
EXTRAPOLATION_EFC = 2500        # horizon maximal pour chercher la fin de vie (EFC)
N_FOLDS = 5                     # modèles hors-échantillon : une cellule n'est jamais prédite
                                # par un modèle qui l'a vue à l'entraînement

# --- Règles de statut (défauts, modifiables par un admin) --------------------------
DEFAULT_SETTINGS = {
    "default_model": "ma_soumission",
    "approved_models": {"ma_soumission": "027d163253"},  # Physics Forest (model.joblib du dépôt) approuvée par l'équipe
    "soh_watch": 85.0,          # en dessous : surveillance
    "soh_eol": 80.0,            # en dessous : retrait
    "rul_watch_efc": 200.0,     # RUL prudente (borne basse) en dessous : surveillance
    "rul_maint_efc": 60.0,      # RUL prudente en dessous : maintenance planifiée
    "t_max_alert": 55.0,        # °C : alerte surchauffe à l'import
    "t_min_charge_alert": 5.0,  # °C : alerte charge à froid (risque de dépôt de lithium)
    "session_timeout_min": 30,
    "rows_per_landing": 8,      # résumés (~EFC) ajoutés par atterrissage simulé
}

# --- Statuts : couleur + icône + libellé (jamais la couleur seule) -----------------
STATUS = {
    "ok":    {"label": "Apte au vol",            "icon": "✅", "color": "#0aac23", "rank": 0},
    "watch": {"label": "Sous surveillance",      "icon": "🟡", "color": "#fbb315", "rank": 1},
    "maint": {"label": "Maintenance à planifier", "icon": "🛠️", "color": "#f18a59", "rank": 2},
    "eol":   {"label": "Retrait / remplacement", "icon": "⛔", "color": "#dc3c3d", "rank": 3},
    "nodata": {"label": "Données insuffisantes", "icon": "⚪", "color": "#9c9c9c", "rank": -1},
}

# --- Couleurs (palette validée du skill dataviz ; mean_rate toujours en gris) -------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = {"mean_rate": "#7a7a7a", "gru_simple": "#4d4d4d"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
NAVY = "#0b2545"
ACCENT = "#257de0"

ROLES = {
    "lecteur":    {"label": "Lecteur",            "ingest": False, "admin": False},
    "technicien": {"label": "Technicien piste",   "ingest": True,  "admin": False},
    "ingenieur":  {"label": "Ingénieur fiabilité", "ingest": True,  "admin": False},
    "admin":      {"label": "Administrateur",     "ingest": True,  "admin": True},
}
