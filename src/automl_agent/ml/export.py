"""Save the winning model and what is needed to use it again.

The run folder is the export folder. A model file in joblib format can run code when
it is loaded, so we only load a model that this app saved itself: its SHA-256 is
written in winner.json when it is saved and checked before every load.
"""

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import pandas as pd

from automl_agent.ml.pipeline import Recipe, column_kind

MODEL_FILE = "model.joblib"
WINNER_FILE = "winner.json"
COLUMNS_FILE = "columns.json"
VERSIONS_FILE = "versions.json"
PACKAGES = [
    "agentic-automl",
    "pandas",
    "numpy",
    "scikit-learn",
    "imbalanced-learn",
    "xgboost",
    "lightgbm",
    "catboost",
    "optuna",
    "shap",
    "joblib",
]


class ModelFileError(RuntimeError):
    """The saved model is missing or was changed after it was saved."""


def save_model(run_dir: Path, model) -> str:
    """Write the fitted pipeline and return its SHA-256."""
    path = Path(run_dir) / MODEL_FILE
    joblib.dump(model, path)
    return _sha256(path)


def load_model(run_dir: str | Path):
    """Load the run's model, after checking that it is the file this app saved."""
    run_dir = Path(run_dir)
    path, winner = run_dir / MODEL_FILE, run_dir / WINNER_FILE
    if not path.is_file() or not winner.is_file():
        raise ModelFileError(f"The folder {run_dir} has no saved model. Run 'automl run' first.")
    expected = json.loads(winner.read_text(encoding="utf-8"))["model_sha256"]
    if _sha256(path) != expected:
        raise ModelFileError(
            "The model file was changed after it was saved. It is not loaded, because a "
            "changed model file could run harmful code."
        )
    return joblib.load(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_columns(
    run_dir: Path, train: pd.DataFrame, recipe: Recipe, profile_kinds: dict[str, str], target: str
) -> None:
    """The columns the model needs in new data, and the kind each one must have."""
    kinds = {c: column_kind(train[c], profile_kinds.get(c)) for c in recipe.input_columns}
    data = {"target": target, "input_columns": recipe.input_columns, "kinds": kinds}
    (Path(run_dir) / COLUMNS_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_versions(run_dir: Path) -> None:
    """Python and package versions, so the run can be repeated later."""
    found = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "not installed"
    (Path(run_dir) / VERSIONS_FILE).write_text(json.dumps(found, indent=2), encoding="utf-8")
