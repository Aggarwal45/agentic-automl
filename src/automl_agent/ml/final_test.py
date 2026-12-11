"""The final test: the only module that opens the locked test set (through the evaluator).

Order (section 4, rule 1):
1. The winner, its settings and its threshold must already be saved. This module reads
   them from disk, so the tested model is exactly the file the user downloads, and
   nothing chosen here can depend on the test rows.
2. Open the test set once.
3. Predict and save the predictions at once, before anything else can fail. Every
   later step (scores, charts, SHAP, the report) works from this saved file, so the
   report can be built again without opening the test set a second time.
"""

from pathlib import Path

import pandas as pd

from automl_agent.data.splitter import load_train
from automl_agent.ml import evaluator
from automl_agent.ml.export import COLUMNS_FILE, MODEL_FILE, WINNER_FILE, load_model
from automl_agent.ml.predict import predict_codes, read_json
from automl_agent.ml.target import TargetMapping, to_codes, to_labels

PREDICTIONS_FILE = "test/predictions.parquet"
SENSITIVE_PREFIX = "sensitive:"
DRY_RUN_ROWS = 5


class FinalTestError(RuntimeError):
    """The final test cannot run, or cannot be repeated."""


def run_final_test(run_dir: str | Path, sensitive: list[str]) -> pd.DataFrame:
    """Open the test set once, predict it with the saved model, save the predictions."""
    run_dir = Path(run_dir)
    if not (run_dir / WINNER_FILE).is_file() or not (run_dir / MODEL_FILE).is_file():
        raise FinalTestError(
            "The winner, its settings and its threshold must be saved before the test set "
            "is opened."
        )
    model = load_model(run_dir)
    winner = read_json(run_dir, WINNER_FILE)
    columns = read_json(run_dir, COLUMNS_FILE)
    mapping = TargetMapping.model_validate(read_json(run_dir, "target_mapping.json"))
    needed, target = columns["input_columns"], columns["target"]
    _dry_run(model, run_dir, needed, mapping, winner["threshold"])

    test = evaluator.open_test_set(run_dir)  # the one and only time
    values, chances = predict_codes(model, test[needed], mapping.problem_type, winner["threshold"])
    frame = _prediction_frame(test, target, values, chances, mapping)
    for column in sensitive:
        frame[SENSITIVE_PREFIX + column] = test[column]
    path = run_dir / PREDICTIONS_FILE
    path.parent.mkdir(exist_ok=True)
    frame.to_parquet(path)
    return frame


def _dry_run(model, run_dir: Path, needed: list[str], mapping, threshold: float) -> None:
    """Predict a few TRAINING rows first, so a broken model fails before the test is used."""
    train = load_train(run_dir).head(DRY_RUN_ROWS)
    predict_codes(model, train[needed], mapping.problem_type, threshold)


def _prediction_frame(test, target, values, chances, mapping: TargetMapping) -> pd.DataFrame:
    frame = pd.DataFrame(index=test.index)
    frame.index.name = "row"
    if mapping.problem_type == "regression":
        frame["actual"] = test[target].astype("float64")
        frame["predicted"] = values
        return frame
    frame["actual"] = to_labels(to_codes(test[target], mapping), mapping)
    frame["actual_code"] = to_codes(test[target], mapping)
    frame["predicted"] = to_labels(values, mapping)
    frame["predicted_code"] = values
    for code in range(len(mapping.classes)):
        frame[f"p{code}"] = chances[:, code]
    return frame


def open_for_other_tool(
    run_dir: str | Path, saved_model: str | Path, target: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Phase 5: the test rows of a benchmark split for another tool (AutoGluon).

    The other tool's model must already be saved, so nothing it chose can depend on the
    test rows. Opens the test set once and returns the features and the target apart:
    only the features may be given to the other tool.
    """
    if not Path(saved_model).exists():
        raise FinalTestError("The other tool's model must be saved before the test set is opened.")
    test = evaluator.open_test_set(run_dir)  # the one and only time for this split
    return test.drop(columns=[target]), test[target]
