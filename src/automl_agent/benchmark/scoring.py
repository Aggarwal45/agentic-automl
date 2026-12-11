"""Scores for the benchmark. Every score is computed here, in our environment, with our
metric code, so both tools are measured in exactly the same way.

Inside the code, higher is always better: errors such as RMSE are negative numbers.
"""

import numpy as np
import pandas as pd

from automl_agent.ml.metrics import shown
from automl_agent.ml.results import dummy_score, metric_value
from automl_agent.schemas import ProblemType

NOT_MEANINGFUL_SHARE = 0.01  # AutoGluon must beat the dummy by more than 1% of its value
NOT_MEANINGFUL_FLOOR = 0.001  # ... and by more than 0.001 when the dummy is near 0


def prediction_arrays(pred: pd.DataFrame, problem_type: ProblemType, n_classes: int):
    """(values, chances) from AutoGluon's predictions file."""
    if problem_type == "regression":
        return pred["predicted"].to_numpy(float), None
    chances = pred[[f"p{code}" for code in range(n_classes)]].to_numpy(float)
    return pred["predicted"].to_numpy(int), chances


def score_predictions(
    pred: pd.DataFrame, y: np.ndarray, metric: str, problem_type: ProblemType, n_classes: int
) -> float:
    """The metric (higher is better) of saved predictions against the true values."""
    values, chances = prediction_arrays(pred, problem_type, n_classes)
    return metric_value(metric, np.asarray(y), values, chances, n_classes)


def dummy_from_training(y_train: pd.Series, problem_type: ProblemType, n_classes: int) -> dict:
    """The simple guess, learned from the training rows only (as in ml/run.py)."""
    if problem_type == "regression":
        return {"mean": float(y_train.mean())}
    shares = np.bincount(y_train.to_numpy(int), minlength=n_classes) / len(y_train)
    return {"class_shares": shares.tolist()}


def dummy_on_test(
    y_train: pd.Series, y_test: np.ndarray, metric: str, problem_type: ProblemType, n_classes: int
) -> float:
    dummy = dummy_from_training(y_train, problem_type, n_classes)
    return dummy_score(metric, np.asarray(y_test), dummy, n_classes, problem_type)


def internal(metric: str, shown_value: float) -> float:
    """A shown value (RMSE 0.5) back to the higher-is-better value (-0.5)."""
    return shown(metric, shown_value)  # the same sign flip works in both directions


def normalized(ours: float, autogluon: float, dummy: float) -> float | None:
    """(ours - dummy) / (AutoGluon - dummy), higher-is-better values.

    0 = no better than the dummy, 1 = equal to AutoGluon, above 1 = better.
    None means "not meaningful": AutoGluon is almost equal to the dummy (or worse), so
    dividing by that tiny gap would give a huge, random number.
    """
    gap = autogluon - dummy
    if gap <= max(NOT_MEANINGFUL_SHARE * abs(dummy), NOT_MEANINGFUL_FLOOR):
        return None
    return (ours - dummy) / gap
