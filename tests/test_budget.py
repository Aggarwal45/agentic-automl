"""The firm time limit: a run ends within its limit plus 10%, like AutoGluon's."""

import time
from types import SimpleNamespace

import pytest

from automl_agent.data import explore as explore_module
from automl_agent.data.splitter import load_folds, save_split
from automl_agent.ml import budget as budget_module
from automl_agent.ml import tuner
from automl_agent.ml.budget import SAFETY_SECONDS, SAFETY_SHARE, TimeBudget
from automl_agent.ml.pipeline import resolve_columns
from automl_agent.ml.run import run_file
from automl_agent.ml.train_run import train_file
from automl_agent.ml.trainer import ModelResult, train_one
from automl_agent.ml.tuner import tune_models
from automl_agent.schemas import PipelinePlan, SplitConfig
from tests.conftest import POSITIVE, churn_data

N_FOLDS = 5


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_the_budget_keeps_time_for_the_end_of_the_run():
    clock = FakeClock()
    budget = TimeBudget(100, clock=clock)
    clock.now = 40
    assert budget.used() == 40 and budget.left() == 60
    # The winner's out-of-fold refit (its CV time) plus the final fit (1.5 folds).
    expected = 20 * (1 + 1.5 / N_FOLDS) + SAFETY_SHARE * 100 + SAFETY_SECONDS
    assert budget.end_cost(20, N_FOLDS) == pytest.approx(expected)
    assert budget.has_room(30, end=30)  # 30 + 30 <= 60
    assert not budget.has_room(31, end=30)
    budget.reserve = 45  # a model that already finished may win: its end must fit too
    assert not budget.has_room(20, end=30)


# ---------- a model or trial is stopped between folds ----------


def test_a_model_stops_between_folds_when_time_runs_out(tmp_path):
    data = churn_data(n=200)
    config = SplitConfig(target="y", problem_type="binary", split="stratified", seed=0)
    split = save_split(tmp_path / "run", data, config)
    train, folds = split.train, load_folds(tmp_path / "run")
    y = (train["y"] == POSITIVE).astype(int)
    chosen = PipelinePlan(models=["linear"], rationale="t")
    recipe = resolve_columns(chosen, train, "y", {"city": "category"}, {"customer_id": "id"})
    asked = []

    def keep_going(seconds_left: float, total: float) -> bool:
        asked.append((seconds_left, total))
        return False

    setting = ("binary", "roc_auc", 0, 2)
    X = train[recipe.input_columns]
    result = train_one("linear", X, y, folds, recipe, chosen, *setting, keep_going=keep_going)
    assert result.status == "skipped"
    assert result.error.startswith("stopped after fold 1 of 5")
    assert len(asked) == 1  # no second fold was started
    seconds_left, total = asked[0]
    assert seconds_left == pytest.approx(total * 4 / 5)  # 4 of 5 folds still to do


# ---------- tuning with a fake clock: each fold takes a known time ----------


class FakeTraining:
    """Instead of real fits. Call number i takes fold_seconds[i] per fold (the last
    value repeats) on the fake clock, and asks keep_going after every fold."""

    def __init__(self, clock: FakeClock, fold_seconds: list[float]) -> None:
        self.clock = clock
        self.fold_seconds = fold_seconds
        self.calls = 0

    def train_one(self, name, X, y, folds, *args, keep_going=None) -> ModelResult:
        per_fold = self.fold_seconds[min(self.calls, len(self.fold_seconds) - 1)]
        self.calls += 1
        for number in range(1, len(folds) + 1):
            self.clock.now += per_fold
            spent, total = per_fold * number, per_fold * len(folds)
            if keep_going and not keep_going(total - spent, total):
                return ModelResult(model=name, status="skipped", seconds=spent, error="stopped")
        scores = [0.7] * len(folds)
        return ModelResult(
            model=name, status="ok", fold_scores=scores, mean=0.7, std=0.0, seconds=total
        )


def default(name: str, mean: float, seconds: float) -> ModelResult:
    scores = [mean] * N_FOLDS
    return ModelResult(
        model=name, status="ok", fold_scores=scores, mean=mean, std=0.0, seconds=seconds
    )


def fake_tune(monkeypatch, fold_seconds: list[float], limit: float):
    clock = FakeClock()
    fake = FakeTraining(clock, fold_seconds)
    monkeypatch.setattr(tuner, "train_one", fake.train_one)
    budget = TimeBudget(limit, clock=clock)
    results = [default("dummy", 0.5, 1), default("linear", 0.8, 10), default("lightgbm", 0.7, 10)]
    tunings = tune_models(
        results,
        None,
        None,
        [None] * N_FOLDS,
        None,
        None,
        problem_type="binary",
        metric="roc_auc",
        seed=0,
        n_classes=2,
        n_trials=1000,
        budget=budget,
    )
    return tunings, budget


def test_tuning_stops_starting_trials_when_the_end_would_not_fit(monkeypatch):
    tunings, budget = fake_tune(monkeypatch, fold_seconds=[2.0], limit=100)  # 10 s a trial
    assert all(t.stopped_by == "the time limit" for t in tunings)
    assert all(len(t.trials) > 1 for t in tunings)  # both models were tuned
    # After tuning, the end of the run (refit of the winner, final fit, test) still fits.
    assert budget.reserve == pytest.approx(budget.end_cost(10, N_FOLDS))
    assert budget.used() + budget.reserve <= budget.limit


def test_a_slow_trial_is_stopped_after_one_fold(monkeypatch):
    # Trial 2 is ten times slower than the default (100 s instead of 10 s).
    tunings, budget = fake_tune(monkeypatch, fold_seconds=[20.0, 2.0], limit=100)
    slow = tunings[0].trials[1]
    assert slow.status == "failed" and slow.error == "stopped"
    assert slow.seconds == 20.0  # one fold, not five
    assert budget.used() + budget.reserve <= budget.limit


def test_no_trial_starts_when_the_end_does_not_fit(monkeypatch):
    tunings, budget = fake_tune(monkeypatch, fold_seconds=[2.0], limit=30)
    assert [len(t.trials) for t in tunings] == [1, 1]  # only the defaults from Phase 3
    assert budget.used() == 0


# ---------- a real run ends within its limit plus 10% ----------


@pytest.mark.slow
def test_a_real_run_ends_within_its_limit_plus_ten_percent(tmp_path):
    limit = 30
    csv = tmp_path / "churn.csv"
    churn_data(n=3000).to_csv(csv, index=False)
    start = time.monotonic()
    result = run_file(
        csv,
        "y",
        seed=0,
        max_mb=10,
        max_rows=100_000,
        time_limit_seconds=limit,
        n_trials=1000,  # far more trials than fit: the limit must stop tuning
        plan=PipelinePlan(models=["random_forest", "lightgbm"], rationale="t"),
        positive_label=POSITIVE,
        full_report=False,
        artifacts_dir=tmp_path,
    )
    seconds = time.monotonic() - start
    assert seconds <= 1.1 * limit
    assert any(t.stopped_by == "the time limit" for t in result.tunings)
    assert (result.run_dir / "test" / "scores.json").exists()


# ---------- the clock starts after loading, cleaning and the split ----------


def test_restart_starts_the_clock_again():
    clock = FakeClock()
    budget = TimeBudget(60, clock=clock)
    clock.now = 100  # loading, cleaning and the split took 100 s
    budget.restart()
    assert budget.used() == 0 and budget.left() == 60
    assert budget.before_start == 100


@pytest.mark.slow
def test_loading_and_the_split_do_not_use_the_time_limit(tmp_path, monkeypatch):
    """Loading a large file must not use up the limit: AutoGluon's starts after it too."""
    offset = [0.0]
    monkeypatch.setattr(
        budget_module, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + offset[0])
    )
    real_load = explore_module.load_and_clean

    def slow_load(*args, **kwargs):
        loaded = real_load(*args, **kwargs)
        offset[0] += 1000  # as if loading and cleaning took 1,000 s: more than the limit
        return loaded

    monkeypatch.setattr(explore_module, "load_and_clean", slow_load)
    csv = tmp_path / "churn.csv"
    churn_data(n=300).to_csv(csv, index=False)
    budget = TimeBudget(600)
    trained = train_file(
        csv,
        "y",
        seed=0,
        max_mb=10,
        max_rows=100_000,
        time_limit_seconds=600,
        plan=PipelinePlan(models=["linear", "random_forest"], rationale="t"),
        positive_label=POSITIVE,
        artifacts_dir=tmp_path,
        budget=budget,
    )
    assert budget.before_start >= 1000
    assert budget.used() < 600
    assert all(r.status == "ok" for r in trained.results)  # nothing skipped for time
