"""Tuning on the saved folds, and choosing the winner by CV score (section 6.4)."""

import time

import optuna
import pytest

from automl_agent.data.splitter import load_folds, load_train
from automl_agent.ml.features import MakeFeatures
from automl_agent.ml.models import ALL_MODELS, make_model
from automl_agent.ml.target import to_codes
from automl_agent.ml.train_run import train_file
from automl_agent.ml.trainer import ModelResult
from automl_agent.ml.tuner import (
    ModelTuning,
    Trial,
    TuningError,
    choose_winner,
    suggest,
    top_models,
    tune_models,
)
from automl_agent.schemas import PipelinePlan
from tests.conftest import POSITIVE, churn_data


def trial(number, folds, seconds=1.0, params=None) -> Trial:
    mean = sum(folds) / len(folds)
    return Trial(
        number=number,
        params=params or {},
        status="ok",
        fold_scores=folds,
        mean=mean,
        std=0.0,
        seconds=seconds,
    )


def tuning(model, *trials) -> ModelTuning:
    return ModelTuning(model=model, trials=list(trials), stopped_by="test")


# ---------- choosing the winner ----------


def test_a_clearly_better_model_wins():
    good = tuning("catboost", trial(1, [0.90, 0.91, 0.92, 0.90, 0.91], seconds=20))
    weak = tuning("linear", trial(1, [0.80, 0.81, 0.80, 0.82, 0.81], seconds=1))
    winner = choose_winner([weak, good], "roc_auc", "binary")
    assert winner.model == "catboost"
    assert not winner.practically_equal
    assert "CatBoost had the best CV ROC AUC" in winner.reason
    assert "really better" in winner.reason


def test_practically_equal_models_the_faster_one_wins_and_the_reason_says_so():
    slow = tuning("catboost", trial(1, [0.86, 0.84, 0.87, 0.83, 0.86], seconds=30))
    fast = tuning("lightgbm", trial(1, [0.85, 0.85, 0.85, 0.84, 0.85], seconds=3))
    assert slow.best().mean > fast.best().mean  # the slower one has the higher score
    winner = choose_winner([slow, fast], "roc_auc", "binary")
    assert winner.model == "lightgbm"
    assert winner.practically_equal
    assert winner.runner_up == "catboost"
    assert "practically the same" in winner.reason
    assert "LightGBM was chosen because it is faster: 3.0 seconds" in winner.reason


def test_error_metrics_are_shown_as_positive_numbers_in_the_reason():
    a = tuning("linear", trial(1, [-1.0, -1.1, -1.0, -1.2, -1.0]))
    b = tuning("xgboost", trial(1, [-2.0, -2.1, -2.0, -2.2, -2.0]))
    winner = choose_winner([a, b], "rmse", "regression")
    assert winner.model == "linear"
    assert "Ridge regression had the best CV RMSE (1.0600, against 2.0600" in winner.reason


def test_the_best_trial_ties_go_to_the_default():
    same = [0.8, 0.8, 0.8]
    t = tuning("lightgbm", trial(1, same), trial(2, same, params={"num_leaves": 9}))
    assert t.best().number == 1


def test_the_dummy_is_never_tuned_and_only_two_models_are():
    def result(model, mean):
        return ModelResult(model=model, status="ok", fold_scores=[mean] * 3, mean=mean)

    results = [result("dummy", 0.99), result("linear", 0.7), result("xgboost", 0.8)]
    results += [result("lightgbm", 0.75), ModelResult(model="catboost", status="failed")]
    assert [r.model for r in top_models(results)] == ["xgboost", "lightgbm"]
    with pytest.raises(TuningError, match="No real model finished"):
        top_models([result("dummy", 0.5)])


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_every_search_space_makes_a_valid_model(problem_type):
    for name in ALL_MODELS:
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        params = suggest(study.ask(), name, problem_type)
        model = make_model(name, problem_type, 0, params)
        for key, value in params.items():
            assert model.get_params()[key] == value


# ---------- tuning on real folds ----------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tune")
    path = folder / "churn.csv"
    churn_data(n=300).to_csv(path, index=False)
    result = train_file(
        path,
        "y",
        seed=0,
        max_mb=10,
        max_rows=10_000,
        time_limit_seconds=600,
        plan=PipelinePlan(models=["linear", "lightgbm", "random_forest"], rationale="t"),
        positive_label=POSITIVE,
        artifacts_dir=folder,
    )
    return result


def tune(trained, n_trials=3, deadline=None):
    train = load_train(trained.run_dir)
    y = to_codes(train["y"], trained.mapping)
    return tune_models(
        trained.results,
        train[trained.recipe.input_columns],
        y,
        load_folds(trained.run_dir),
        trained.recipe,
        trained.plan,
        problem_type="binary",
        metric=trained.task.metric,
        seed=0,
        n_classes=2,
        n_trials=n_trials,
        deadline=time.monotonic() + 600 if deadline is None else deadline,
    )


def test_trial_one_is_the_default_and_tuning_never_looks_worse(trained, monkeypatch):
    fits = []
    real_fit = MakeFeatures.fit

    def spy(self, X, y=None):
        fits.append(list(X.index))
        return real_fit(self, X, y)

    monkeypatch.setattr(MakeFeatures, "fit", spy)
    tunings = tune(trained)
    by_name = {r.model: r for r in trained.results}
    assert len(tunings) == 2
    for t in tunings:
        first = t.trials[0]
        assert first.number == 1 and first.params == {}
        assert first.fold_scores == by_name[t.model].fold_scores  # the Phase 3 default
        assert len(t.trials) == 3 and t.stopped_by == "the limit of 3 trials"
        assert t.best().mean >= first.mean
    # Trials 2 and 3 of both models: one fit per fold, on the saved folds' training rows.
    folds = load_folds(trained.run_dir)
    assert len(fits) == 2 * 2 * len(folds)
    for number, rows in enumerate(fits):
        assert rows == folds[number % len(folds)].train


def test_no_time_left_keeps_only_the_default(trained):
    tunings = tune(trained, n_trials=30, deadline=time.monotonic() - 1)
    for t in tunings:
        assert len(t.trials) == 1
        assert t.stopped_by == "the time limit"
