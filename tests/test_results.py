"""Test numbers from saved predictions: metrics, 95% range, details, overfitting, fairness."""

import numpy as np
import pandas as pd
import pytest

from automl_agent.ml.results import bootstrap, fairness, overfit_check, scores_on_test
from automl_agent.ml.target import TargetMapping

BINARY = TargetMapping(problem_type="binary", classes=["No", "Yes"], positive_label="Yes")


def binary_predictions(n=200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p1 = np.clip(0.3 * y + rng.uniform(0, 0.7, n), 0, 1)
    predicted = (p1 >= 0.5).astype(int)
    return pd.DataFrame(
        {
            "actual": np.where(y == 1, "Yes", "No"),
            "actual_code": y,
            "predicted": np.where(predicted == 1, "Yes", "No"),
            "predicted_code": predicted,
            "p0": 1 - p1,
            "p1": p1,
        },
        index=pd.Index(range(1000, 1000 + n), name="row"),
    )


@pytest.mark.slow
def test_binary_scores_details_and_the_simple_guess():
    pred = binary_predictions()
    dummy = {"class_shares": [0.5, 0.5]}
    scores = scores_on_test(pred, "roc_auc", "binary", BINARY, dummy, seed=1)
    low, high = scores["interval"]
    assert low < scores["shown"] < high
    assert scores["dummy_shown"] == 0.5  # the same chance for every row
    assert set(scores["extra"]) == {"accuracy", "f1"}
    (tn, fp), (fn, tp) = scores["confusion"]
    assert tn + fp + fn + tp == len(pred)
    assert tp == int(((pred.actual_code == 1) & (pred.predicted_code == 1)).sum())
    yes = scores["per_class"][1]
    assert (yes["class"], yes["rows"]) == ("Yes", int((pred.actual_code == 1).sum()))


@pytest.mark.slow
def test_the_range_is_repeatable_with_the_same_seed():
    pred = binary_predictions()
    args = ("roc_auc", "binary", BINARY, {"class_shares": [0.5, 0.5]})
    first = scores_on_test(pred, *args, seed=3)["interval"]
    assert scores_on_test(pred, *args, seed=3)["interval"] == first


def test_resamples_with_one_class_are_skipped_and_counted():
    y = np.array([1, 0, 0, 0, 0, 0])
    chances = np.column_stack([1 - y * 0.8, y * 0.8])
    low, high, skipped = bootstrap("roc_auc", y, y, chances, 2, seed=0, n=200)
    assert skipped > 0
    assert low == high == 1.0


def test_regression_shows_positive_errors_and_the_largest_ones():
    pred = pd.DataFrame(
        {"actual": [10.0, 20.0, 30.0, 40.0], "predicted": [11.0, 20.0, 20.0, 41.0]},
        index=pd.Index([5, 6, 7, 8], name="row"),
    )
    mapping = TargetMapping(problem_type="regression")
    scores = scores_on_test(pred, "mae", "regression", mapping, {"mean": 25.0}, seed=0)
    assert scores["shown"] == 3.0
    assert scores["dummy_shown"] == 10.0
    largest = scores["largest_errors"][0]
    assert largest == {"row": 7, "actual": 30.0, "predicted": 20.0, "error": -10.0}
    assert scores["median_abs_error"] == 1.0


def test_overfit_check_in_plain_words():
    memorizes = overfit_check(train=0.99, cv=0.80, cv_std=0.01, test=0.79, metric="roc_auc")
    assert memorizes["memorizes"] and memorizes["test_agrees"]
    assert "memorizes" in memorizes["sentences"][0]
    honest = overfit_check(train=0.81, cv=0.80, cv_std=0.01, test=0.70, metric="roc_auc")
    assert not honest["memorizes"] and not honest["test_agrees"]
    assert "lower than the CV score" in honest["sentences"][1]
    rmse = overfit_check(train=-1.0, cv=-1.02, cv_std=0.05, test=-1.01, metric="rmse")
    assert (rmse["train"], rmse["cv"]) == (1.0, 1.02)  # shown as positive errors


def test_fairness_reports_group_sizes_and_small_groups():
    pred = binary_predictions(n=100)
    sex = pd.Series(["F"] * 80 + ["M"] * 20, index=pred.index)
    train = pd.DataFrame({"sex": ["F", "M"]})
    [column] = fairness(pred, {"sex": sex}, train, "binary", BINARY)
    groups = {g["group"]: g for g in column["groups"]}
    assert (groups["F"]["rows"], groups["M"]["rows"]) == (80, 20)
    assert groups["M"]["too_small"] and not groups["F"]["too_small"]
    assert 0 <= groups["F"]["predicted_positive_rate"] <= 1


def test_a_number_column_is_cut_at_training_quartiles():
    pred = binary_predictions(n=100)
    age = pd.Series(np.arange(100, dtype=float), index=pred.index)
    age.iloc[0] = np.nan
    train = pd.DataFrame({"age": np.arange(0, 100, dtype=float)})
    [column] = fairness(pred, {"age": age}, train, "binary", BINARY)
    names = [g["group"] for g in column["groups"]]
    assert "(missing)" in names
    assert "24.75 or less" in names and "above 74.25" in names
    assert sum(g["rows"] for g in column["groups"]) == 100
