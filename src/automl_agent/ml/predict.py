"""Predictions with a saved run: for the final test and for new files.

New data is cleaned with the saved cleaning plan in "predict" mode, which never removes
a row: the user gets one prediction per row, in the original order. Predictions use the
original labels, such as "Yes" and "No".
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.data.cleaner import clean
from automl_agent.data.loader import load_csv
from automl_agent.ml.export import COLUMNS_FILE, WINNER_FILE, load_model
from automl_agent.ml.pipeline import column_kind
from automl_agent.ml.target import TargetMapping, to_labels
from automl_agent.ml.threshold import decide
from automl_agent.schemas import CleaningPlan, ProblemType


class PredictError(ValueError):
    """The new data does not fit the model. The message says why."""


@dataclass
class Predictions:
    table: pd.DataFrame  # the original rows and columns, then the predictions
    column: str  # the name of the prediction column ("prediction" unless already used)


def predict_codes(
    model, X: pd.DataFrame, problem_type: ProblemType, threshold: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (codes or numbers, chances per class or None).

    Binary: class 1 when its chance reaches the saved threshold. Multiclass: the most
    likely class. Regression: the predicted number.
    """
    if problem_type == "regression":
        return np.asarray(model.predict(X), dtype=float), None
    chances = np.asarray(model.predict_proba(X))
    if problem_type == "binary":
        return decide(chances[:, 1], threshold), chances
    return chances.argmax(axis=1), chances


def read_json(run_dir: Path, name: str) -> dict:
    return json.loads((Path(run_dir) / name).read_text(encoding="utf-8"))


def predict_file(
    run_dir: str | Path, path: str | Path, *, max_mb: float, max_rows: int
) -> Predictions:
    """Predict every row of a new CSV file. Returns the original rows plus predictions."""
    run_dir = Path(run_dir)
    model = load_model(run_dir)  # checks the SHA-256 first
    columns = read_json(run_dir, COLUMNS_FILE)
    mapping = TargetMapping.model_validate(read_json(run_dir, "target_mapping.json"))
    threshold = read_json(run_dir, WINNER_FILE)["threshold"]
    plan = CleaningPlan.model_validate(read_json(run_dir, "cleaning_plan.json"))

    raw = load_csv(path, max_mb=max_mb, max_rows=max_rows).data
    cleaned = clean_new_rows(raw, plan, columns)
    needed = columns["input_columns"]
    values, chances = predict_codes(model, cleaned[needed], mapping.problem_type, threshold)
    return add_predictions(raw, values, chances, mapping)


def clean_new_rows(raw: pd.DataFrame, plan: CleaningPlan, columns: dict) -> pd.DataFrame:
    """Clean new rows like the training rows. Never removes a row. `columns`: columns.json."""
    needed = columns["input_columns"]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise PredictError(
            f"The new file is missing {len(missing)} column(s) that the model needs: "
            f"{', '.join(missing)}. Add them (empty values are allowed) and try again."
        )
    # Cleaning steps for columns the new file does not have (IDs, the target) are skipped.
    plan = plan.model_copy(update={"steps": [s for s in plan.steps if s.column in raw.columns]})
    cleaned = clean(raw, plan, mode="predict", target=columns["target"]).data
    if len(cleaned) != len(raw):  # predict mode never removes rows; this is a safety check
        raise PredictError("Cleaning changed the number of rows. No predictions were made.")
    _check_kinds(cleaned, columns["kinds"])
    return cleaned


def _check_kinds(data: pd.DataFrame, kinds: dict[str, str]) -> None:
    """A column that held numbers (or dates) in training must hold them in new data too."""
    problems = []
    for column, expected in kinds.items():
        found = column_kind(data[column], None)
        if expected in {"number", "date"} and found != expected and data[column].notna().any():
            problems.append(f"'{column}' should contain {expected}s")
    if problems:
        raise PredictError("Some columns have the wrong kind of values: " + "; ".join(problems))


def add_predictions(
    raw: pd.DataFrame, values: np.ndarray, chances: np.ndarray | None, mapping: TargetMapping
) -> Predictions:
    """The original rows and columns, then 'prediction' and one chance column per class."""
    out = raw.copy()
    name = _free_name(out, "prediction")
    if mapping.problem_type == "regression":
        out[name] = values
        return Predictions(out, name)
    out[name] = to_labels(values, mapping)
    for code, cls in enumerate(mapping.classes):
        out[_free_name(out, f"probability_{cls}")] = np.round(chances[:, code], 6)
    return Predictions(out, name)


def _free_name(frame: pd.DataFrame, name: str) -> str:
    """'prediction', or '_prediction' if the file already has such a column."""
    while name in frame.columns:
        name = "_" + name
    return name
