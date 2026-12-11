"""Phase 5: the normalized score, "not meaningful", and the summary table."""

import numpy as np
import pandas as pd
import pytest

from automl_agent.benchmark.results import COLUMNS
from automl_agent.benchmark.scoring import dummy_on_test, internal, normalized
from automl_agent.benchmark.summarize import (
    NOT_MEANINGFUL,
    average_normalized,
    dataset_table,
    markdown,
    pairs,
)


def test_normalized_basic_points():
    assert normalized(ours=0.5, autogluon=0.9, dummy=0.5) == 0.0  # no better than guessing
    assert normalized(ours=0.9, autogluon=0.9, dummy=0.5) == 1.0  # equal to AutoGluon
    assert normalized(ours=0.95, autogluon=0.9, dummy=0.5) > 1.0  # better than AutoGluon


def test_normalized_with_an_error_metric_stored_negative():
    # RMSE: ours 0.5, AutoGluon 0.4, dummy 1.0 -> (1.0 - 0.5) / (1.0 - 0.4)
    value = normalized(ours=-0.5, autogluon=-0.4, dummy=-1.0)
    assert value == pytest.approx(0.5 / 0.6)


def test_not_meaningful_when_autogluon_is_almost_the_dummy():
    assert normalized(ours=0.6, autogluon=0.5004, dummy=0.5) is None
    assert normalized(ours=0.6, autogluon=0.49, dummy=0.5) is None  # AutoGluon below dummy
    assert normalized(ours=-0.9, autogluon=-0.995, dummy=-1.0) is None  # gap below 1%


def test_internal_turns_shown_errors_back_to_negative():
    assert internal("rmse", 0.5) == -0.5
    assert internal("roc_auc", 0.8) == 0.8


def test_dummy_on_test_uses_training_rows_only():
    y_train = pd.Series([0, 0, 0, 1])
    y_test = np.array([1, 1, 1, 1])
    # Most common training class is 0, so accuracy on an all-1 test set is 0.
    assert dummy_on_test(y_train, y_test, "accuracy", "binary", 2) == 0.0
    value = dummy_on_test(pd.Series([1.0, 3.0]), np.array([2.0, 2.0]), "rmse", "regression", 0)
    assert value == pytest.approx(0.0)


def row(dataset, seed, tool, status="ok", score=0.8, dummy=0.5, metric="roc_auc", **extra):
    found = {c: "" for c in COLUMNS}
    found.update(
        dataset=dataset,
        seed=seed,
        tool=tool,
        status=status,
        metric=metric,
        score=score if status == "ok" else "",
        score_shown=score if status == "ok" else "",
        dummy_score=dummy if status == "ok" else "",
        dummy_shown=dummy if status == "ok" else "",
        cv_score=score if status == "ok" else "",
        cv_spread=0.01,
        seconds=10,
        model="lightgbm" if tool == "ours" else "WeightedEnsemble_L3",
    )
    found.update(extra)
    return found


def test_pairs_include_failed_runs_and_not_meaningful():
    rows = pd.DataFrame(
        [
            row("a", 1, "ours", score=0.8),
            row("a", 1, "autogluon", score=0.9),
            row("a", 2, "ours", score=0.8),
            row("a", 2, "autogluon", status="failed", error="boom"),
            row("b", 1, "ours", score=0.6),
            row("b", 1, "autogluon", score=0.5001),
        ]
    )
    found = {(p.dataset, p.seed): p for p in pairs(rows)}
    assert found[("a", 1)].normalized == pytest.approx(0.75)
    assert found[("a", 2)].normalized is None
    assert found[("a", 2)].note == "failed or missing: autogluon"
    assert found[("b", 1)].note == NOT_MEANINGFUL
    table = dataset_table(rows).set_index("dataset")
    assert table.loc["a", "failed (ours / AG)"] == "0 / 1"
    assert table.loc["b", "normalized"] == NOT_MEANINGFUL
    assert average_normalized(rows) == pytest.approx(0.75)
    assert "failed or missing: autogluon" in markdown(rows)


def test_a_retried_run_replaces_the_failed_row():
    rows = pd.DataFrame(
        [
            row("a", 1, "ours", status="failed", error="stopped"),
            row("a", 1, "ours", score=0.8),
            row("a", 1, "autogluon", score=0.9),
        ]
    )
    assert pairs(rows)[0].normalized == pytest.approx(0.75)
