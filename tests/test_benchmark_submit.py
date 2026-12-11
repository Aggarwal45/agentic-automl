"""Phase 5: Kaggle submission files (prepared only, never uploaded)."""

import json

from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.submit import fit_on_all_rows, predict_for_kaggle
from tests.conftest import POSITIVE, churn_data


def competition(kind="label") -> Dataset:
    return Dataset(
        name="churn",
        source="kaggle_competition",
        ref="churn",
        file="train.csv",
        target="y",
        problem_type="binary",
        positive_label=POSITIVE,
        metric="f1",
        split="stratified",
        what_it_tests="t",
        licence="t",
        kaggle_test_file="test.csv",
        submission={"id_column": "customer_id", "kind": kind, "column": "y"},
        batch=1,
    )


def test_one_prediction_per_row_in_the_same_order(finished_run, run_copy):
    opened_before = (run_copy / "locked" / "opened.json").read_text()
    model, saved = fit_on_all_rows(finished_run.csv, run_copy, max_mb=10, max_rows=10_000)
    new = churn_data(n=60, seed=7).drop(columns="y").sample(frac=1, random_state=3)
    frame = predict_for_kaggle(model, saved, new, competition())
    assert list(frame.columns) == ["customer_id", "y"]
    assert list(frame["customer_id"]) == list(new["customer_id"])
    assert set(frame["y"]) <= {POSITIVE, "stayed"}
    # The locked test set was not opened again.
    assert (run_copy / "locked" / "opened.json").read_text() == opened_before


def test_refit_uses_all_labelled_rows_and_the_saved_settings(finished_run, run_copy, monkeypatch):
    from automl_agent.benchmark import submit

    seen = {}
    real_fit = submit.fit_pipeline

    def spy(name, params, X, y, *rest):
        seen.update(name=name, params=params, rows=len(X))
        return real_fit(name, params, X, y, *rest)

    monkeypatch.setattr(submit, "fit_pipeline", spy)
    fit_on_all_rows(finished_run.csv, run_copy, max_mb=10, max_rows=10_000)
    winner = json.loads((run_copy / "winner.json").read_text())
    split = json.loads((run_copy / "split.json").read_text())
    assert (seen["name"], seen["params"]) == (winner["model"], winner["params"])
    assert seen["rows"] == split["rows_total"]  # training rows and test rows together


def test_probability_submission_has_one_column_per_class(finished_run, run_copy):
    model, saved = fit_on_all_rows(finished_run.csv, run_copy, max_mb=10, max_rows=10_000)
    new = churn_data(n=20, seed=8).drop(columns="y")
    dataset = competition()
    dataset.submission = dataset.submission.model_copy(update={"kind": "probabilities"})
    frame = predict_for_kaggle(model, saved, new, dataset)
    assert list(frame.columns) == ["customer_id", "stayed", POSITIVE]
    assert frame[["stayed", POSITIVE]].sum(axis=1).round(6).eq(1).all()
