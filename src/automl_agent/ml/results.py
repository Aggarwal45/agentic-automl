"""Numbers for the report, computed from saved predictions only.

Nothing here opens the test set: the test numbers come from test/predictions.parquet,
written once by ml/final_test.py. So they can be computed again at any time.
Scores are "higher is better" inside the code; "shown" values are the normal ones.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from automl_agent.data.splitter import label
from automl_agent.ml.metrics import NAMES, NEEDS_PROBABILITIES, score, shown
from automl_agent.ml.target import TargetMapping
from automl_agent.ml.threshold import decide
from automl_agent.schemas import ProblemType

N_BOOTSTRAP = 1000
EXTRA_METRICS = {
    "binary": ["roc_auc", "accuracy", "f1"],
    "multiclass": ["f1_macro", "accuracy", "log_loss"],
    "regression": ["rmse", "mae", "r2"],
}
LARGEST_ERRORS = 10
SMALL_GROUP = 30  # fewer test rows than this: too small to judge
MAX_GROUP_VALUES = 10  # a number column with more values is cut into 4 groups
MISSING = "(missing)"


# ---------- one metric ----------


def metric_value(
    metric: str, y: np.ndarray, values: np.ndarray, chances: np.ndarray | None, n_classes: int
) -> float:
    """Higher is better. values: decided class codes, or numbers for regression."""
    if metric in NEEDS_PROBABILITIES:
        return score(metric, y, chances, n_classes)
    return score(metric, y, values, n_classes)


def prediction_arrays(pred: pd.DataFrame, problem_type: ProblemType):
    """(y, values, chances) from a saved predictions frame."""
    if problem_type == "regression":
        return pred["actual"].to_numpy(float), pred["predicted"].to_numpy(float), None
    chances = pred[[c for c in pred.columns if c[:1] == "p" and c[1:].isdigit()]].to_numpy()
    return pred["actual_code"].to_numpy(int), pred["predicted_code"].to_numpy(int), chances


def scores_by_fold(
    oof: pd.DataFrame,
    y: pd.Series,
    folds,
    metric: str,
    problem_type: ProblemType,
    threshold: float,
    n_classes: int,
) -> list[float]:
    """The metric on each fold's validation rows, from out-of-fold predictions."""
    found = []
    for fold in folds:
        rows = [r for r in fold.valid if r in oof.index]
        values, chances = decide_outputs(oof.loc[rows], problem_type, threshold)
        found.append(metric_value(metric, y.loc[rows].to_numpy(), values, chances, n_classes))
    return found


def decide_outputs(output: pd.DataFrame, problem_type: ProblemType, threshold: float):
    """Out-of-fold frame (chances per class code, or 'prediction') -> (values, chances)."""
    if problem_type == "regression":
        return output["prediction"].to_numpy(float), None
    chances = output.to_numpy(float)
    if problem_type == "binary":
        return decide(chances[:, 1], threshold), chances
    return chances.argmax(axis=1), chances


# ---------- the test scores ----------


def scores_on_test(
    pred: pd.DataFrame,
    metric: str,
    problem_type: ProblemType,
    mapping: TargetMapping,
    dummy: dict,
    seed: int,
) -> dict:
    """Main metric with a 95% range, extra metrics, the simple guess, and details."""
    n_classes = len(mapping.classes)
    y, values, chances = prediction_arrays(pred, problem_type)
    main = metric_value(metric, y, values, chances, n_classes)
    low, high, skipped = bootstrap(metric, y, values, chances, n_classes, seed)
    extras = [m for m in EXTRA_METRICS[problem_type] if m != metric][:3]
    found = {
        "metric": metric,
        "metric_name": NAMES[metric],
        "rows": int(len(pred)),
        "score": main,
        "shown": shown(metric, main),
        "interval": [low, high],
        "bootstrap_samples": N_BOOTSTRAP,
        "bootstrap_skipped": skipped,
        "extra": {m: shown(m, metric_value(m, y, values, chances, n_classes)) for m in extras},
        "dummy_shown": shown(metric, _dummy_score(metric, y, dummy, n_classes, problem_type)),
    }
    if problem_type == "regression":
        found.update(_regression_details(pred))
    else:
        found.update(_class_details(y, values, mapping))
    return found


def bootstrap(
    metric: str,
    y: np.ndarray,
    values: np.ndarray,
    chances: np.ndarray | None,
    n_classes: int,
    seed: int,
    n: int = N_BOOTSTRAP,
) -> tuple[float, float, int]:
    """A 95% range (shown values): score n random resamples of the test rows.

    A resample with only one class cannot be scored with ROC AUC: it is skipped and counted.
    """
    rng = np.random.default_rng(seed)
    found, skipped = [], 0
    for _ in range(n):
        rows = rng.integers(0, len(y), len(y))
        if chances is not None and len(np.unique(y[rows])) < 2:
            skipped += 1
            continue
        part = None if chances is None else chances[rows]
        found.append(shown(metric, metric_value(metric, y[rows], values[rows], part, n_classes)))
    low, high = np.percentile(found, [2.5, 97.5])
    return float(low), float(high), skipped


def _dummy_score(metric, y, dummy: dict, n_classes: int, problem_type: ProblemType) -> float:
    """The simple guess, fitted on the training rows: class shares, or the average."""
    if problem_type == "regression":
        return metric_value(metric, y, np.full(len(y), dummy["mean"]), None, n_classes)
    chances = np.tile(np.asarray(dummy["class_shares"]), (len(y), 1))
    values = np.full(len(y), int(np.argmax(dummy["class_shares"])))
    return metric_value(metric, y, values, chances, n_classes)


def _class_details(y: np.ndarray, values: np.ndarray, mapping: TargetMapping) -> dict:
    codes = list(range(len(mapping.classes)))
    matrix = confusion_matrix(y, values, labels=codes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, values, labels=codes, average=None, zero_division=0
    )
    per_class = [
        {
            "class": cls,
            "rows": int(support[i]),
            "predicted": int(matrix[:, i].sum()),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }
        for i, cls in enumerate(mapping.classes)
    ]
    return {"confusion": matrix.tolist(), "classes": mapping.classes, "per_class": per_class}


def _regression_details(pred: pd.DataFrame) -> dict:
    error = pred["predicted"] - pred["actual"]
    largest = error.abs().sort_values(ascending=False).head(LARGEST_ERRORS).index
    return {
        "median_abs_error": float(error.abs().median()),
        "largest_errors": [
            {
                "row": int(row),
                "actual": float(pred.loc[row, "actual"]),
                "predicted": float(pred.loc[row, "predicted"]),
                "error": float(error.loc[row]),
            }
            for row in largest
        ],
    }


# ---------- does the model only memorize? ----------


def overfit_check(train: float, cv: float, cv_std: float, test: float, metric: str) -> dict:
    """Training, CV and test scores side by side (higher is better), with plain sentences."""
    gap = train - cv
    memorizes = gap > max(0.05 * abs(cv), 2 * cv_std)
    agrees = abs(test - cv) <= 2 * cv_std + 1e-9
    sentences = []
    if memorizes:
        sentences.append(
            "The score on the training rows is much higher than the CV score: the model "
            "partly memorizes the rows it learned from. The CV and test scores are the "
            "honest ones."
        )
    else:
        sentences.append(
            "The score on the training rows is close to the CV score: the model does not "
            "simply memorize the rows it learned from."
        )
    if agrees:
        sentences.append("The test score agrees with the CV score, so the CV score was reliable.")
    elif test < cv:
        sentences.append(
            "The test score is lower than the CV score suggested. New data may be a bit "
            "harder than the training data; expect the test score, not the CV score."
        )
    else:
        sentences.append(
            "The test score is higher than the CV score suggested. This is probably luck in "
            "which rows ended up in the test set; expect something closer to the CV score."
        )
    return {
        "train": shown(metric, train),
        "cv": shown(metric, cv),
        "cv_spread": cv_std,
        "test": shown(metric, test),
        "memorizes": bool(memorizes),
        "test_agrees": bool(agrees),
        "sentences": sentences,
    }


# ---------- fairness check ----------


def fairness(
    pred: pd.DataFrame,
    values: dict[str, pd.Series],
    train: pd.DataFrame,
    problem_type: ProblemType,
    mapping: TargetMapping,
) -> list[dict]:
    """Results per group of each sensitive column, on the test rows, with group sizes."""
    report = []
    for column, column_values in values.items():
        groups = _groups(column_values, train[column] if column in train else None)
        rows = [
            _group_result(name, pred.loc[groups == name], problem_type, mapping)
            for name in sorted(groups.unique(), key=str)
        ]
        report.append({"column": column, "groups": rows})
    return report


def _groups(values: pd.Series, train_values: pd.Series | None) -> pd.Series:
    """Group names. A number column with many values is cut at training quartiles."""
    is_number = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    if is_number and values.nunique() > MAX_GROUP_VALUES and train_values is not None:
        edges = sorted(set(train_values.quantile([0.25, 0.5, 0.75]).round(4)))
        names = pd.Series(MISSING, index=values.index, dtype=object)
        low = -np.inf
        for high in [*edges, np.inf]:
            inside = (values > low) & (values <= high)
            if np.isinf(low):
                text = f"{high:g} or less"
            elif np.isinf(high):
                text = f"above {low:g}"
            else:
                text = f"above {low:g} to {high:g}"
            names[inside] = text
            low = high
        return names
    return values.map(lambda v: MISSING if pd.isna(v) else label(v)).astype(object)


def _group_result(name: str, part: pd.DataFrame, problem_type: ProblemType, mapping) -> dict:
    found = {"group": name, "rows": int(len(part)), "too_small": len(part) < SMALL_GROUP}
    if problem_type == "regression":
        found["mean_actual"] = float(part["actual"].mean())
        found["mean_predicted"] = float(part["predicted"].mean())
        found["mae"] = float((part["predicted"] - part["actual"]).abs().mean())
        return found
    found["accuracy"] = float((part["actual_code"] == part["predicted_code"]).mean())
    if problem_type == "binary":
        real = part["actual_code"] == 1
        found["actual_positive_rate"] = float(real.mean())
        found["predicted_positive_rate"] = float((part["predicted_code"] == 1).mean())
        found["recall"] = None
        if real.any():
            found["recall"] = float((part.loc[real, "predicted_code"] == 1).mean())
    return found
