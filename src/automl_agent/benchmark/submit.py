"""Kaggle submission files. They are prepared only: you upload them by hand.

This runs AFTER the benchmark scores exist, so nothing here can change a result:
1. Take the saved settings of one finished run (seed 1 by default): its column recipe,
   pipeline plan, winning model and settings, and threshold. Nothing is chosen again.
2. Clean ALL labelled rows with the run's saved cleaning plan and fit once on them.
   The locked test file is not read: the rows come from the original CSV.
3. Clean Kaggle's test file in predict mode (no row is removed), predict, and write
   it in the competition's format.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.results import latest, read_results
from automl_agent.data.cleaner import clean
from automl_agent.data.loader import load_csv
from automl_agent.ml.export import COLUMNS_FILE, WINNER_FILE
from automl_agent.ml.pipeline import Recipe
from automl_agent.ml.predict import clean_new_rows, predict_codes, read_json
from automl_agent.ml.target import TargetMapping, to_codes, to_labels
from automl_agent.ml.trainer import fit_pipeline
from automl_agent.schemas import CleaningPlan, PipelinePlan

SUBMISSIONS = Path("artifacts/benchmark/submissions")


class SubmissionError(ValueError):
    """No submission can be made. The message says why."""


def run_folder(dataset: Dataset, seed: int, results_file: Path) -> Path:
    row = latest(read_results(results_file), dataset.name, seed, "ours")
    if row is None or row["status"] != "ok":
        raise SubmissionError(f"{dataset.name}: no finished run of our tool with seed {seed}.")
    return Path(row["run_dir"])


def make_submission(
    dataset: Dataset, run_dir: Path, *, max_mb: float, max_rows: int, out_dir: Path = SUBMISSIONS
) -> Path:
    if dataset.submission is None or dataset.kaggle_test_csv is None:
        raise SubmissionError(f"{dataset.name} is not a Kaggle competition.")
    if not dataset.kaggle_test_csv.is_file():
        raise SubmissionError(f"Kaggle's test file is missing: {dataset.kaggle_test_csv}")
    model, saved = fit_on_all_rows(dataset.csv, run_dir, max_mb=max_mb, max_rows=max_rows)
    raw = load_csv(dataset.kaggle_test_csv, max_mb=max_mb, max_rows=max_rows).data
    frame = predict_for_kaggle(model, saved, raw, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{dataset.name}_ours.csv"
    frame.to_csv(path, index=False)
    return path


def fit_on_all_rows(csv: Path, run_dir: Path, *, max_mb: float, max_rows: int):
    """The run's winning settings, fitted once on every labelled row of the CSV."""
    saved = {
        "winner": read_json(run_dir, WINNER_FILE),
        "columns": read_json(run_dir, COLUMNS_FILE),
        "recipe": Recipe.model_validate(read_json(run_dir, "training/results.json")["recipe"]),
        "plan": PipelinePlan.model_validate(read_json(run_dir, "pipeline_plan.json")),
        "mapping": TargetMapping.model_validate(read_json(run_dir, "target_mapping.json")),
        "cleaning": CleaningPlan.model_validate(read_json(run_dir, "cleaning_plan.json")),
    }
    target = saved["columns"]["target"]
    raw = load_csv(csv, max_mb=max_mb, max_rows=max_rows).data
    labelled = clean(raw, saved["cleaning"], mode="train", target=target).data
    y = to_codes(labelled[target], saved["mapping"])
    X = labelled[saved["recipe"].input_columns]
    winner = saved["winner"]
    model = fit_pipeline(
        winner["model"],
        winner["params"],
        X,
        y,
        saved["recipe"],
        saved["plan"],
        saved["mapping"].problem_type,
        winner["seed"],
    )
    return model, saved


def predict_for_kaggle(model, saved: dict, raw: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
    """One row per row of Kaggle's test file, in the same order, in the asked format."""
    form = dataset.submission
    if form.id_column not in raw.columns:
        raise SubmissionError(f"Kaggle's test file has no column '{form.id_column}'.")
    cleaned = clean_new_rows(raw, saved["cleaning"], saved["columns"])
    mapping = saved["mapping"]
    needed = saved["columns"]["input_columns"]
    values, chances = predict_codes(
        model, cleaned[needed], mapping.problem_type, saved["winner"]["threshold"]
    )
    frame = pd.DataFrame({form.id_column: raw[form.id_column].to_numpy()})
    if form.kind == "label":
        frame[form.column] = to_labels(values, mapping)
    elif form.kind == "number":
        if dataset.metric == "rmsle":
            values = np.clip(values, 0, None)  # RMSLE cannot score negative predictions
        frame[form.column] = values
    else:
        for code, name in enumerate(mapping.classes):
            frame[name] = chances[:, code]
    return frame
