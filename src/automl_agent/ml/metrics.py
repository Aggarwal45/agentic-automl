"""Metrics. Inside the code, higher is always better: errors are stored as negative
numbers. Reports show the normal positive value with `shown`.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)

from automl_agent.schemas import ALLOWED_METRICS, ProblemType

ERROR_METRICS = {"log_loss", "rmse", "mae", "rmsle"}  # lower is better: stored negative
NEEDS_PROBABILITIES = {"roc_auc", "average_precision", "log_loss"}
SMALL_CLASS_SHARE = 0.2

NAMES = {
    "roc_auc": "ROC AUC",
    "average_precision": "average precision",
    "f1": "F1",
    "accuracy": "accuracy",
    "f1_macro": "macro F1",
    "log_loss": "log loss",
    "rmse": "RMSE",
    "mae": "MAE",
    "rmsle": "RMSLE",
    "r2": "R2",
}


class MetricError(ValueError):
    """The metric does not fit the problem or the target."""


def default_metric(problem_type: ProblemType, y: pd.Series) -> str:
    """Binary: ROC AUC, or average precision if the smaller class is below 20%.
    Multiclass: macro F1. Regression: RMSE."""
    if problem_type == "binary":
        smallest = y.value_counts(normalize=True).min()
        return "roc_auc" if smallest >= SMALL_CLASS_SHARE else "average_precision"
    return "f1_macro" if problem_type == "multiclass" else "rmse"


def check_metric(metric: str, problem_type: ProblemType, y: pd.Series) -> None:
    allowed = ALLOWED_METRICS[problem_type]
    if metric not in allowed:
        raise MetricError(
            f"The metric '{metric}' does not fit a {problem_type} problem. "
            f"Choose one of: {', '.join(sorted(allowed))}."
        )
    if metric == "rmsle" and (y < 0).any():
        raise MetricError("RMSLE needs a target without negative values.")


def score(metric: str, y_true: np.ndarray, output: np.ndarray, n_classes: int) -> float:
    """Higher is better. `output` is predict_proba for NEEDS_PROBABILITIES, else predict.

    Multiclass scores always use every class, so a fold whose validation part misses
    a class still gets a score.
    """
    labels = list(range(n_classes))
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, output[:, 1]))
    if metric == "average_precision":
        return float(average_precision_score(y_true, output[:, 1]))
    if metric == "log_loss":
        return -float(log_loss(y_true, output, labels=labels))
    if metric == "f1":
        return float(f1_score(y_true, output, pos_label=1, zero_division=0))
    if metric == "accuracy":
        return float(accuracy_score(y_true, output))
    if metric == "f1_macro":
        return float(f1_score(y_true, output, average="macro", labels=labels, zero_division=0))
    if metric == "rmse":
        return -float(root_mean_squared_error(y_true, output))
    if metric == "mae":
        return -float(mean_absolute_error(y_true, output))
    if metric == "rmsle":
        return -float(root_mean_squared_log_error(y_true, np.clip(output, 0, None)))
    if metric == "r2":
        return float(r2_score(y_true, output))
    raise MetricError(f"unknown metric '{metric}'")


def shown(metric: str, value: float) -> float:
    """The value people expect to read: RMSE 0.5, not -0.5."""
    return -value if metric in ERROR_METRICS else value
