"""Phase 3 from a CSV file to a comparison, with the rules of section 4 checked."""

import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.data.splitter import FOLDS_FILE, SPLIT_FILE
from automl_agent.ml import evaluator
from automl_agent.ml.features import MakeFeatures
from automl_agent.ml.train_run import DecisionsNeeded, TrainError, train_file
from automl_agent.schemas import PipelinePlan

FORBIDDEN = {"customer_id", "store", "y_copy", "score_after", "y"}


@pytest.fixture
def shop_csv(tmp_path):
    """Customers in 30 stores. It contains every kind of column we must never train on:
    customer_id (an ID), store (the group column), y_copy (an exact copy of the target)
    and score_after (alone it predicts the target perfectly: the leakage check asks)."""
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(scale=0.7, size=n) > 0, "yes", "no")
    frame = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "store": np.repeat(np.arange(30), 10),
            "x": x.round(4),
            "city": rng.choice(["Pune", "Goa", "Delhi"], n),
            "score_after": (y == "yes") * 10 + rng.uniform(size=n).round(4),
            "y_copy": y,
            "y": y,
        }
    )
    path = tmp_path / "shop.csv"
    frame.to_csv(path, index=False)
    return path


def run(path, **options):
    settings = {
        "seed": 0,
        "max_mb": 10,
        "max_rows": 10_000,
        "time_limit_seconds": 600,
        "split": "group",
        "split_column": "store",
        "plan": PipelinePlan(models=["linear", "lightgbm"], rationale="test"),
        "artifacts_dir": path.parent / "out",
        **options,
    }
    return train_file(path, "y", **settings)


def only_run_folder(path):
    return next((path.parent / "out" / "runs").iterdir())


@pytest.mark.slow
def test_a_column_marked_ask_stops_training_until_the_user_chooses(shop_csv):
    with pytest.raises(DecisionsNeeded) as stopped:
        run(shop_csv)
    assert list(stopped.value.leak_columns) == ["score_after"]
    assert stopped.value.positive_classes is None  # yes/no: "yes" is clearly positive
    assert not (only_run_folder(shop_csv) / "training").exists()  # nothing was trained


@pytest.mark.slow
def test_keep_or_drop_only_for_columns_that_were_asked_about(shop_csv):
    with pytest.raises(TrainError, match="Not one of them: x"):
        run(shop_csv, keep=["x"])
    with pytest.raises(TrainError, match="kept and dropped"):
        run(shop_csv, keep=["score_after"], drop=["score_after"])


@pytest.mark.slow
def test_every_fit_sees_only_its_folds_training_rows_and_allowed_columns(shop_csv, monkeypatch):
    """The proof for rule 2: a spy on the first pipeline step records what it is fitted on.

    Every learned step (group means, imputers, encoders, scaler, model) comes after it in
    the same pipeline, so it sees exactly these rows and columns.
    """
    fits = []
    real_fit = MakeFeatures.fit

    def spy(self, X, y=None):
        fits.append((list(X.index), set(X.columns)))
        return real_fit(self, X, y)

    monkeypatch.setattr(MakeFeatures, "fit", spy)
    result = run(shop_csv, drop=["score_after"])

    saved = json.loads((result.run_dir / FOLDS_FILE).read_text(encoding="utf-8"))["folds"]
    test_rows = set(
        json.loads((result.run_dir / SPLIT_FILE).read_text(encoding="utf-8"))["test_rows"]
    )
    models = [r.model for r in result.results]
    assert models == ["dummy", "linear", "lightgbm"]
    assert [r.status for r in result.results] == ["ok"] * 3
    assert len(fits) == len(models) * len(saved)  # one fit per model and fold
    for number, (rows, columns) in enumerate(fits):
        fold = saved[number % len(saved)]  # every model uses the saved folds, in order
        assert rows == fold["train"]
        assert not set(rows) & set(fold["valid"])
        assert not set(rows) & test_rows
        assert not columns & FORBIDDEN
    assert columns == {"x", "city"}


@pytest.mark.slow
def test_excluded_columns_are_reported_with_reasons(shop_csv):
    result = run(shop_csv, drop=["score_after"])
    excluded = result.recipe.excluded
    assert excluded["customer_id"] == "ID column"
    assert excluded["store"] == "the group column of the split"
    assert excluded["y_copy"].startswith("leak: exactly the same values")
    assert excluded["score_after"].startswith("you chose to drop it")


@pytest.mark.slow
def test_a_kept_column_is_used(shop_csv):
    result = run(shop_csv, keep=["score_after"])
    assert "score_after" in result.recipe.rules
    linear = next(r for r in result.results if r.model == "linear")
    assert linear.mean > 0.99  # the leak is real: that is why we asked


@pytest.mark.slow
def test_benchmark_mode_drops_ask_columns_but_respects_keep(shop_csv):
    result = run(shop_csv, auto_drop_asked=True)
    assert result.dropped == ["score_after"]
    assert "score_after" not in result.recipe.rules
    assert "dropped automatically" in result.recipe.excluded["score_after"]
    decisions = json.loads((result.run_dir / "leak_decisions.json").read_text(encoding="utf-8"))
    assert decisions["decided_by"].startswith("benchmark")
    kept = run(shop_csv, auto_drop_asked=True, keep=["score_after"])
    assert kept.dropped == [] and "score_after" in kept.recipe.rules


@pytest.mark.slow
def test_the_test_set_is_never_opened(shop_csv, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the test set was opened")

    monkeypatch.setattr(evaluator, "open_test_set", forbidden)
    result = run(shop_csv, drop=["score_after"])
    assert not (result.run_dir / "locked" / "opened.json").exists()


@pytest.mark.slow
def test_results_and_decisions_are_saved(shop_csv):
    result = run(shop_csv, drop=["score_after"])
    folder = result.run_dir
    mapping = json.loads((folder / "target_mapping.json").read_text(encoding="utf-8"))
    assert mapping["classes"] == ["no", "yes"]
    assert mapping["positive_label"] == "yes"
    assert mapping["positive_chosen_by"] == "automatic"
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    assert (task["metric"], task["positive_label"]) == ("roc_auc", "yes")
    decisions = json.loads((folder / "leak_decisions.json").read_text(encoding="utf-8"))
    assert decisions["drop"] == ["score_after"]
    assert decisions["decided_by"] == "user"
    training = json.loads((folder / "training" / "results.json").read_text(encoding="utf-8"))
    assert [m["model"] for m in training["models"]] == ["dummy", "linear", "lightgbm"]
    assert len(training["models"][1]["fold_scores"]) == training["n_folds"]


@pytest.mark.slow
def test_unclear_classes_stop_and_ask_for_the_positive_class(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    frame = pd.DataFrame({"x": x, "y": np.where(x > 0, "left", "stayed")})
    frame["x"] += rng.normal(scale=1.0, size=200)
    path = tmp_path / "churn.csv"
    frame.to_csv(path, index=False)
    options = {"split": None, "split_column": None}
    with pytest.raises(DecisionsNeeded) as stopped:
        run(path, **options)
    assert stopped.value.positive_classes == ["left", "stayed"]
    result = run(path, positive_label="left", **options)
    assert result.mapping.classes == ["stayed", "left"]


@pytest.mark.slow
def test_a_bad_plan_lists_every_problem(shop_csv):
    bad = PipelinePlan(
        models=["linear"],
        rationale="bad",
        impute=[{"column": "city", "strategy": "median"}],
        new_features=[{"name": "n", "op": "ratio", "inputs": ["x", "customer_id"]}],
        target_transform="log1p",
    )
    with pytest.raises(TrainError) as error:
        run(shop_csv, plan=bad, drop=["score_after"])
    message = str(error.value)
    assert "impute: 'median' needs a number column, not 'city'" in message
    assert "column 'customer_id' cannot be used (ID column)" in message
    assert "target_transform: must be 'none' for classification" in message


def test_log1p_target_needs_a_target_without_negative_values(tmp_path):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"x": rng.normal(size=120), "profit": rng.normal(size=120) * 100})
    path = tmp_path / "profit.csv"
    frame.to_csv(path, index=False)
    log_plan = PipelinePlan(models=["linear"], rationale="t", target_transform="log1p")
    with pytest.raises(TrainError, match="log1p needs a target without negative values"):
        train_file(
            path,
            "profit",
            seed=0,
            max_mb=10,
            max_rows=10_000,
            time_limit_seconds=600,
            plan=log_plan,
            artifacts_dir=tmp_path / "out",
        )
