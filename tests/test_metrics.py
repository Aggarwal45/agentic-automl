import numpy as np
import pandas as pd
import pytest

from automl_agent.ml.metrics import MetricError, check_metric, default_metric, score, shown


def test_default_metrics():
    assert default_metric("binary", pd.Series([0] * 70 + [1] * 30)) == "roc_auc"
    assert default_metric("binary", pd.Series([0] * 90 + [1] * 10)) == "average_precision"
    assert default_metric("multiclass", pd.Series([0, 1, 2])) == "f1_macro"
    assert default_metric("regression", pd.Series([1.5, 2.0])) == "rmse"


def test_errors_are_stored_negative_and_shown_positive():
    y = np.array([1.0, 2.0, 3.0])
    rmse = score("rmse", y, np.array([1.0, 2.0, 5.0]), 0)
    assert rmse < 0
    assert shown("rmse", rmse) == pytest.approx(np.sqrt(4 / 3))
    assert shown("r2", 0.8) == 0.8


def test_rmsle_clips_negative_predictions():
    assert score("rmsle", np.array([0.0, 1.0]), np.array([-5.0, 1.0]), 0) == 0.0


def test_multiclass_scores_use_every_class_even_if_a_fold_misses_one():
    y = np.array([0, 0, 1, 1])  # class 2 has no rows in this validation part
    proba = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]])
    assert score("log_loss", y, proba, 3) < 0
    assert score("f1_macro", y, np.array([0, 0, 1, 1]), 3) == pytest.approx(2 / 3)


def test_a_metric_that_does_not_fit_is_refused():
    with pytest.raises(MetricError, match="Choose one of"):
        check_metric("rmse", "binary", pd.Series([0, 1]))
    with pytest.raises(MetricError, match="negative"):
        check_metric("rmsle", "regression", pd.Series([-1.0, 2.0]))
