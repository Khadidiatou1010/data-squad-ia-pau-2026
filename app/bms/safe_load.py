"""Chargement sécurisé des modèles figés (.joblib / pickle).

Un fichier pickle peut exécuter n'importe quel code à l'ouverture. Pendant load_model(), on remplace
le désérialiseur de joblib par une version qui n'accepte que les classes de bibliothèques de calcul
connues (scikit-learn, numpy, scipy, lightgbm, xgboost, catboost, joblib). Un modèle piégé ou corrompu
est refusé avec le nom de la classe interdite, au lieu d'être exécuté.
"""
import contextlib
import warnings

from joblib import numpy_pickle as _NP

ALLOWED_PREFIXES = ("sklearn.", "numpy", "scipy.", "joblib.", "lightgbm.", "xgboost.", "catboost.", "collections",
                    "copyreg", "_codecs", "datetime", "pandas.")
SAFE_BUILTINS = {"dict", "list", "tuple", "set", "frozenset", "slice", "float", "int", "complex", "bytearray",
                 "range", "object", "bool", "str", "bytes"}


class ForbiddenClass(Exception):
    pass


class SafeUnpickler(_NP.NumpyUnpickler):
    seen: set = set()

    def find_class(self, module, name):
        full = f"{module}.{name}"
        if (module == "builtins" and name in SAFE_BUILTINS) or module.startswith(ALLOWED_PREFIXES):
            SafeUnpickler.seen.add(full)
            return super().find_class(module, name)
        raise ForbiddenClass(f"classe interdite dans le fichier du modèle : {full}")


@contextlib.contextmanager
def safe_joblib():
    """Pendant le bloc, joblib.load n'accepte que les classes autorisées. Collecte les avertissements."""
    original = _NP.NumpyUnpickler
    _NP.NumpyUnpickler = SafeUnpickler
    SafeUnpickler.seen = set()
    caught = []
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            yield caught
            caught.extend(str(x.message) for x in w)
    finally:
        _NP.NumpyUnpickler = original


def single_thread(obj, depth: int = 0):
    """Met n_jobs=1 dans les estimateurs : mêmes prédictions, beaucoup plus rapide pour des petits lots."""
    if depth > 4 or obj is None:
        return
    if hasattr(obj, "n_jobs"):
        try:
            obj.n_jobs = 1
        except Exception:
            pass
    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            single_thread(step, depth + 1)
    if isinstance(obj, dict):
        for v in obj.values():
            single_thread(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            single_thread(v, depth + 1)
