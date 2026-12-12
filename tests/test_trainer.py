import numpy as np
import pandas as pd
import pytest

from automl_agent.data.splitter import load_folds, save_split
from automl_agent.ml import trainer
from automl_agent.ml.pipeline import resolve_columns
from automl_agent.ml.trainer import models_to_train, train_models
from automl_agent.schemas import PipelinePlan, SplitConfig


def plan(*models: str, **parts) -> PipelinePlan:
    return PipelinePlan(models=list(models) or ["linear"], rationale="test", **parts)


@pytest.fixture
def run(tmp_path):
    """A saved Phase 2 split of a small binary problem: training rows and folds."""
    rng = np.random.default_rng(0)
    n = 160
    data = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "city": pd.array(rng.choice(["Pune", "Goa", "Delhi"], n), dtype="str"),
        }
    )
    data["y"] = (data["x"] + rng.normal(scale=0.8, size=n) > 0).astype(int)
    config = SplitConfig(target="y", problem_type="binary", split="stratified", seed=0)
    split = save_split(tmp_path / "run", data, config)
    return split.train, load_folds(tmp_path / "run")


def train(train_rows, folds, chosen: PipelinePlan, **options):
    recipe = resolve_columns(chosen, train_rows, "y", {"city": "category"}, {})
    settings = {
        "problem_type": "binary",
        "metric": "roc_auc",
        "seed": 0,
        "started": 0.0,
        "time_limit_seconds": 1e12,
        "n_classes": 2,
        **options,
    }
    return train_models(train_rows, train_rows["y"], folds, recipe, chosen, **settings)


def by_name(results):
    return {r.model: r for r in results}


def test_dummy_and_linear_are_always_trained_first():
    assert models_to_train(plan("catboost")) == ["dummy", "linear", "catboost"]
    assert models_to_train(plan("linear", "xgboost")) == ["dummy", "linear", "xgboost"]


def test_the_dummy_scores_about_half_roc_auc(run):
    results = by_name(train(*run, plan("linear")))
    assert results["dummy"].mean == pytest.approx(0.5)
    assert results["linear"].mean > 0.75
    assert len(results["linear"].fold_scores) == len(run[1]) == 5


def test_a_failing_model_is_reported_and_the_others_finish(run, monkeypatch):
    real = trainer.make_model

    def broken(name, problem_type, seed, params=None):
        if name == "random_forest":
            raise RuntimeError("out of memory")
        return real(name, problem_type, seed, params)

    monkeypatch.setattr(trainer, "make_model", broken)
    results = by_name(train(*run, plan("linear", "random_forest", "lightgbm")))
    assert results["random_forest"].status == "failed"
    assert results["random_forest"].error == "RuntimeError: out of memory"
    assert [results[m].status for m in ("dummy", "linear", "lightgbm")] == ["ok"] * 3


@pytest.mark.slow
def test_the_same_seed_gives_the_same_scores(run):
    every = plan("linear", "random_forest", "xgboost", "lightgbm", "catboost")
    first = train(*run, every)
    second = train(*run, every)
    assert [r.status for r in first] == ["ok"] * 6
    assert [r.fold_scores for r in first] == [r.fold_scores for r in second]
    assert [r.train_scores for r in first] == [r.train_scores for r in second]


def test_no_new_model_starts_after_60_percent_of_the_time(run, monkeypatch):
    clock = iter([0.0] + [70.0] * 10)  # the first model starts at once, then 70 s passed
    monkeypatch.setattr(trainer.time, "monotonic", lambda: next(clock))
    results = train(*run, plan("linear", "lightgbm"), time_limit_seconds=100)
    assert [r.status for r in results] == ["ok", "skipped", "skipped"]
    assert "60%" in results[1].error


def test_class_weights_are_computed_from_each_folds_training_rows(run, monkeypatch):
    seen = []
    real = trainer.compute_sample_weight

    def spy(kind, y):
        seen.append(set(y.index))
        return real(kind, y)

    monkeypatch.setattr(trainer, "compute_sample_weight", spy)
    train(*run, plan("linear", imbalance="class_weight"))
    folds = run[1]
    assert seen == [set(f.train) for f in folds] * 2  # dummy and linear
