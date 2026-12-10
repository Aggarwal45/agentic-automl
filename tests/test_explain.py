"""Importance (SHAP, or permutation as a fallback) and error groups."""

import numpy as np
import pandas as pd
import pytest

from automl_agent.ml import explain
from automl_agent.ml.explain import error_groups, importance, mean_abs, readable


def test_readable_names():
    assert readable("num_median__Age") == "Age"
    assert readable("category_missing_label_onehot__city = Pune") == "city = Pune"
    assert readable("missing_flags__missingindicator_Age") == "Age (was missing)"


@pytest.mark.parametrize(
    "values",
    [
        np.ones((10, 3)),
        np.ones((10, 3, 4)),  # rows, features, classes
        [np.ones((10, 3)), np.ones((10, 3))],  # a list per class
    ],
)
def test_mean_abs_accepts_every_shap_shape(values):
    assert mean_abs(values, 3).tolist() == [1.0, 1.0, 1.0]


def test_a_wrong_shap_shape_is_an_error():
    with pytest.raises(ValueError, match="unexpected SHAP shape"):
        mean_abs(np.ones((10, 2)), 3)


def test_permutation_importance_is_used_when_shap_fails(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"strong": rng.normal(size=200), "noise": rng.normal(size=200)})
    y = pd.Series((X["strong"] > 0).astype(int))
    model = LogisticRegression().fit(X, y)

    def broken(model, sample):
        raise TypeError("model not supported")

    monkeypatch.setattr(explain, "shap_importance", broken)
    found = importance(model, X, y, seed=0)
    assert found["method"] == "permutation importance"
    assert found["shap_error"] == "TypeError: model not supported"
    assert found["features"][0]["feature"] == "strong"


def test_error_groups_find_a_planted_weak_group():
    rng = np.random.default_rng(1)
    n = 600
    train = pd.DataFrame(
        {
            "city": rng.choice(["Pune", "Goa", "Delhi"], n),
            "tenure": rng.integers(0, 60, n).astype(float),
            "note": ["long free text"] * n,  # text is skipped
        },
        index=pd.Index(range(10, 10 + n), name="row"),
    )
    y = pd.Series(rng.integers(0, 2, n), index=train.index)
    # Right everywhere, except in Goa: there the chance points the wrong way.
    right = np.where(train["city"] == "Goa", 1 - y, y)
    oof = pd.DataFrame({"0": 1 - right * 0.9 - 0.05, "1": right * 0.9 + 0.05}, index=train.index)
    kinds = {"city": "category", "tenure": "number", "note": "text"}
    found = error_groups(train, y, oof, "binary", 0.5, kinds, seed=0)
    top = found["groups"][0]
    assert top["rule"] == "city = Goa"
    assert top["error"] == 1.0
    assert found["overall"] == pytest.approx((train["city"] == "Goa").mean())
    assert "note" not in " ".join(g["rule"] for g in found["groups"])
