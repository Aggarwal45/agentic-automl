"""Phase 7: the agent loop with a fake LLM. Every way the loop can end has a test.

Most tests use a fake trainer: it gives known fold scores for each plan, so the
comparison is exact and fast. One test runs the real thing end to end.
"""

import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.agent import loop
from automl_agent.agent.fake_llm import FakeBackend, FakeClock
from automl_agent.agent.llm_client import Limits, LLMClient
from automl_agent.agent.loop import AGENT_LOG_FILE, Agent, log_lines
from automl_agent.agent.reporter import explainer
from automl_agent.data.splitter import TEST_FILE, Fold
from automl_agent.ml.budget import TimeBudget
from automl_agent.ml.evaluator import OPENED_FILE
from automl_agent.ml.pipeline import column_kind, resolve_columns
from automl_agent.ml.run import run_file
from automl_agent.ml.train_run import PlanContext, PlanResult, TrainError
from automl_agent.ml.trainer import ModelResult
from automl_agent.schemas import PipelinePlan, TaskSpec
from automl_agent.services.db import read_rounds
from tests.conftest import POSITIVE, churn_data

BASE_SCORES = [0.80, 0.82, 0.78, 0.81, 0.79]
FIRST = PipelinePlan(models=["linear"], rationale="round 0")


def review(*changes: dict, diagnosis: str = "The train score is far above the CV score.") -> str:
    found = [
        c | {"reason": c.get("reason", "the gap between train and CV is large")} for c in changes
    ]
    return json.dumps({"diagnosis": diagnosis, "action": "revise", "changes": found})


STOP = json.dumps({"diagnosis": "Nothing clear is left to try.", "action": "stop"})
BETTER = {"change": "set_selection", "value": "importance"}  # +0.05 on every fold
WORSE = {"change": "set_imbalance", "value": "class_weight"}  # -0.02 on every fold
UNDO = {"change": "set_selection", "value": "none"}


def feature(name: str) -> dict:  # +0.03 on every fold
    return {"change": "add_feature", "name": name, "op": "product", "inputs": ["x", "x"]}


def scores_for(plan: PipelinePlan) -> list[float]:
    bonus = 0.05 * (plan.selection == "importance") - 0.02 * (plan.imbalance != "none")
    bonus += 0.03 * len(plan.new_features)
    return [s + bonus for s in BASE_SCORES]


@pytest.fixture
def context(tmp_path) -> PlanContext:
    train = churn_data(120)
    y = (train["y"] == POSITIVE).astype(int)
    order = np.arange(len(train))
    folds = [
        Fold(
            train=[int(i) for i in order if i % 5 != k], valid=[int(i) for i in order if i % 5 == k]
        )
        for k in range(5)
    ]
    task = TaskSpec(
        supported=True,
        problem_type="binary",
        target="y",
        positive_label=POSITIVE,
        metric="roc_auc",
        split="stratified",
        confidence=1,
        reason="test",
    )
    profile_kinds = {"customer_id": "id"}
    kinds = {c: column_kind(train[c], profile_kinds.get(c)) for c in train.columns if c != "y"}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return PlanContext(
        run_dir,
        train,
        y,
        folds,
        task,
        ["stayed", POSITIVE],
        kinds,
        profile_kinds,
        {"customer_id": "ID column"},
        [],
        0,
        TimeBudget(600),
    )


class FakeTrainer:
    """Trains nothing: known scores per plan, and a record of every plan it got."""

    def __init__(self, context: PlanContext, fail: bool = False):
        self.context, self.fail, self.plans = context, fail, []

    def __call__(self, plan: PipelinePlan) -> PlanResult:
        self.plans.append(plan)
        if self.fail:
            raise TrainError("The plan has problems:\n- something broke")
        c = self.context
        recipe = resolve_columns(plan, c.train, "y", c.profile_kinds, c.forbidden)
        scores = scores_for(plan)
        results = [
            ModelResult(
                model="dummy",
                status="ok",
                fold_scores=[0.5] * 5,
                train_scores=[0.5] * 5,
                mean=0.5,
                std=0.0,
                train_mean=0.5,
            ),
            ModelResult(
                model="linear",
                status="ok",
                fold_scores=scores,
                train_scores=[s + 0.1 for s in scores],
                mean=float(np.mean(scores)),
                std=float(np.std(scores)),
                train_mean=float(np.mean(scores)) + 0.1,
                seconds=1.0,
            ),
        ]
        return PlanResult(plan, recipe, results, seconds=2.0)


@pytest.fixture(autouse=True)
def no_extra_fits(monkeypatch):
    """The details of a round need real fits; the fake trainer has none."""
    monkeypatch.setattr(loop, "round_details", lambda c, r: {"model": "linear", "problems": []})


def fake_client(backends, limits: Limits | None = None) -> LLMClient:
    """The rate limiter waits on a fake clock, so the tests never really wait."""
    clock = FakeClock()
    return LLMClient(backends, limits, clock=clock, sleep=clock.sleep)


def run_loop(
    context,
    *replies,
    rounds: int = 3,
    limits: Limits | None = None,
    fail=False,
    enabled: bool = True,
):
    fake = FakeBackend(list(replies))
    client = fake_client([fake] if enabled else [], limits)
    agent = Agent(client, "who will leave?", 5000, rounds, database=context.run_dir / "db.sqlite")
    trainer = FakeTrainer(context, fail=fail)
    first = trainer(FIRST)
    best = agent.improve(context, first, trainer)
    return best, agent.log, fake, trainer


def saved_log(context) -> dict:
    return json.loads((context.run_dir / AGENT_LOG_FILE).read_text(encoding="utf-8"))


# ---------- every way the loop can end ----------


def test_without_an_llm_only_round_0_is_trained(context):
    best, log, fake, trainer = run_loop(context, enabled=False)
    assert log.stop_code == "no_llm" and "LLM_PROVIDER=none" in log.stop_reason
    assert best.plan == FIRST and len(trainer.plans) == 1
    assert [r.number for r in log.rounds] == [0]


def test_the_review_says_stop(context):
    best, log, fake, trainer = run_loop(context, STOP)
    assert log.stop_code == "review_stop"
    assert log.stop_reason == "The LLM said stop: Nothing clear is left to try."
    assert best.plan == FIRST and len(trainer.plans) == 1


def test_a_worse_round_is_not_kept_and_the_loop_stops(context):
    best, log, fake, trainer = run_loop(context, review(WORSE))
    assert log.stop_code == "not_better"
    assert best.plan == FIRST  # round 0 stays
    assert log.best_round == 0
    assert not log.rounds[1].kept and log.rounds[1].gain == pytest.approx(-0.02)
    assert "not better" in log.rounds[1].outcome


def test_the_best_plan_is_kept_never_simply_the_latest(context):
    best, log, fake, trainer = run_loop(context, review(BETTER), review(WORSE))
    assert [r.kept for r in log.rounds] == [True, True, False]
    assert log.best_round == 1 and log.stop_code == "not_better"
    assert best.plan.selection == "importance" and best.plan.imbalance == "none"
    assert best.best().fold_scores >= log.rounds[0].fold_scores  # never below round 0


def test_a_plan_that_was_already_tried_stops_the_loop(context):
    best, log, fake, trainer = run_loop(context, review(BETTER), review(UNDO))
    assert log.stop_code == "repeated"
    assert "same as round 0" in log.stop_reason
    assert len(trainer.plans) == 2  # the repeated plan is not trained again
    assert best.plan.selection == "importance"


def test_never_more_than_3_llm_rounds(context):
    replies = [review(feature("a")), review(feature("b")), review(feature("c")), STOP]
    best, log, fake, trainer = run_loop(context, *replies)
    assert log.stop_code == "max_rounds" and "3 LLM round(s)" in log.stop_reason
    assert len(trainer.plans) == 4 and len(fake.requests) == 3
    assert log.best_round == 3 and len(best.plan.new_features) == 3


@pytest.mark.parametrize("rounds", [0, 1])
def test_the_number_of_llm_rounds_is_a_setting(context, rounds):
    best, log, fake, trainer = run_loop(context, review(BETTER), rounds=rounds)
    assert len(fake.requests) == rounds and len(trainer.plans) == 1 + rounds
    assert log.stop_code == "max_rounds" and log.best_round == rounds


def test_no_time_for_another_round(context):
    context.budget = TimeBudget(10)  # rounds may use 6 s; round 0 took 2 s
    context.budget.started -= 5
    best, log, fake, trainer = run_loop(context, review(BETTER))
    assert log.stop_code == "time" and "Not enough time" in log.stop_reason
    assert fake.requests == [] and best.plan == FIRST


def test_the_call_limit_keeps_one_call_for_the_explanation(context):
    best, log, fake, trainer = run_loop(context, review(BETTER), limits=Limits(max_calls_per_run=1))
    assert log.stop_code == "calls" and fake.requests == []
    best, log, fake, trainer = run_loop(
        context, review(BETTER), review(BETTER), limits=Limits(max_calls_per_run=2)
    )
    assert log.stop_code == "calls" and len(fake.requests) == 1 and log.best_round == 1


def test_no_valid_review_after_three_answers(context):
    best, log, fake, trainer = run_loop(context, "not json", "{}", review(WORSE | {"reason": "no"}))
    assert log.stop_code == "no_review" and len(fake.requests) == 3
    assert best.plan == FIRST and len(trainer.plans) == 1


def test_a_plan_that_cannot_be_trained_ends_the_loop(context):
    fake = FakeBackend([review(BETTER)])
    agent = Agent(fake_client([fake]), "goal", 5000, 3)
    first = FakeTrainer(context)(FIRST)
    best = agent.improve(context, first, FakeTrainer(context, fail=True))
    assert agent.log.stop_code == "failed" and "something broke" in agent.log.stop_reason
    assert best is first


# ---------- the review: checks, feedback and what it sees ----------


def test_invalid_changes_are_sent_back_with_clear_errors(context):
    context.train["ticket"] = [f"T{i}" for i in range(len(context.train))]
    context.kinds["ticket"] = "category"
    replies = [
        review({"change": "drop_column", "column": "income"}),
        review({"change": "set_encode", "column": "customer_id", "method": "target"}),
        review({"change": "set_encode", "column": "ticket", "method": "onehot"}),
    ]
    best, log, fake, trainer = run_loop(context, *replies)
    feedback = [r[-1]["content"] for r in fake.requests[1:]]
    assert "drop: column 'income' does not exist" in feedback[0]
    assert "customer_id" in feedback[1]
    assert log.stop_code == "no_review"
    assert "onehot on 'ticket' is not allowed: it has 120 different values" in log.stop_reason


def test_a_metric_change_or_a_drop_without_reason_is_sent_back(context):
    metric = json.loads(review(BETTER)) | {"metric": "accuracy"}
    no_reason = json.dumps(
        {
            "diagnosis": "x",
            "action": "revise",
            "changes": [{"change": "drop_column", "column": "city", "reason": ""}],
        }
    )
    best, log, fake, trainer = run_loop(context, json.dumps(metric), no_reason, STOP)
    feedback = [r[-1]["content"] for r in fake.requests[1:]]
    assert "metric: Extra inputs are not permitted" in feedback[0]
    assert "reason" in feedback[1]
    assert log.stop_code == "review_stop" and best.plan == FIRST


def test_the_review_sees_the_results_and_the_earlier_rounds(context):
    best, log, fake, trainer = run_loop(context, review(BETTER), STOP)
    first, second = (r[1]["content"] for r in fake.requests)
    assert "Task: review the results" in first
    assert "metric: roc_auc (fixed)" in first
    assert "Best plan so far: round 0" in first
    assert "- linear: CV 0.8000, spread 0.0141, train 0.9000, gap 0.1000" in first
    assert "never use: ID column" in first and "now: number" in first
    assert "LLM calls left:" in first and "Time left:" in first
    assert "Best plan so far: round 1" in second
    assert "feature selection: importance (the gap between train and CV is large)" in second
    results = first[first.index("<results>") : first.index("</results>")]
    for word in ["test score", "Test ROC", "test rows", "test set"]:
        assert word not in results.lower()


def test_the_decision_log_is_saved_in_plain_language_and_in_sqlite(context):
    run_loop(context, review(BETTER), review(WORSE))
    saved = saved_log(context)
    assert saved["best_round"] == 1 and saved["stop_code"] == "not_better"
    lines = "\n".join(log_lines(saved))
    assert "Round 1 (fake (fake-model)):" in lines
    assert "Change: feature selection: importance. Why: the gap between train and CV" in lines
    assert "better: this is now the best plan" in lines
    assert "Stopped: Round 2 was not better than round 1" in lines
    rows = read_rounds(context.run_dir / "db.sqlite", context.run_dir.name)
    assert [(r["round_number"], r["accepted"]) for r in rows] == [(0, 1), (1, 1), (2, 0)]
    assert json.loads(rows[1]["plan_json"])["selection"] == "importance"
    assert len(json.loads(rows[0]["fold_scores_json"])) == 5
    for number in range(3):
        assert (context.run_dir / "rounds" / f"round_{number}.json").is_file()


# ---------- end to end: training rows only, never a test score ----------


@pytest.mark.slow
def test_a_real_run_reviews_training_rows_only_and_never_a_test_score(tmp_path, monkeypatch):
    monkeypatch.undo()  # real details: out-of-fold predictions, error groups, importance
    data = churn_data(300)
    data.loc[7, "x"] = 99999.0  # one extreme value: in train or in test after the split
    csv = tmp_path / "churn.csv"
    data.to_csv(csv, index=False)
    out = tmp_path / "out"

    def reply(messages) -> str:
        text = messages[1]["content"]
        if text.startswith("Task: review the results"):
            assert not list(out.glob(f"runs/*/{OPENED_FILE}"))  # the test set is still locked
            if "Best plan so far: round 0" in text:
                return review({"change": "set_models", "models": ["linear", "lightgbm"]})
            return STOP
        assert text.startswith("Task: explain the result")
        return json.dumps({"text": "The agent kept the best plan and checked it on the test rows."})

    fake = FakeBackend([reply] * 4)
    client = fake_client([fake])
    agent = Agent(client, "who will leave?", 5000, 3, first_made_by="your plan")
    result = run_file(
        csv,
        "y",
        seed=0,
        max_mb=10,
        max_rows=10_000,
        time_limit_seconds=600,
        n_trials=1,
        plan=FIRST,
        positive_label=POSITIVE,
        artifacts_dir=out,
        improve=agent.improve,
        explainer=explainer(client, "who will leave?"),
    )
    reviews = [r[1]["content"] for r in fake.requests if "Task: review" in r[1]["content"]]
    assert reviews
    test = pd.read_parquet(result.run_dir / TEST_FILE)
    scores = json.loads((result.run_dir / "test" / "scores.json").read_text(encoding="utf-8"))
    for text in reviews:
        assert "Classes, weakest first" in text and "Importance (" in text
        if 99999.0 in set(test["x"]):
            assert "1e+05" not in text and "99999" not in text
        assert f"{scores['shown']:.4f}" not in text
    log = json.loads((result.run_dir / AGENT_LOG_FILE).read_text(encoding="utf-8"))
    assert log["rounds"][0]["made_by"] == "your plan"
    chosen = log["rounds"][log["best_round"]]
    assert (
        chosen["fold_scores"]
        == max(
            (r for r in result.trained.results if r.model != "dummy" and r.status == "ok"),
            key=lambda r: r.mean,
        ).fold_scores
    )
    explanation = json.loads((result.run_dir / "explanation.json").read_text(encoding="utf-8"))
    assert explanation["source"] == "llm"
    report = (result.run_dir / "report.html").read_text(encoding="utf-8")
    assert "How the agent improved the plan" in report and "In short" in report


def test_at_most_3_changes_per_round(context):
    four = review(BETTER, feature("a"), feature("b"), feature("c"))
    best, log, fake, trainer = run_loop(context, four, STOP)
    assert "changes: List should have at most 3 items" in fake.requests[1][-1]["content"]
    assert log.stop_code == "review_stop" and len(trainer.plans) == 1


def test_numbers_that_are_not_in_the_results_are_marked_but_do_not_stop_the_run(context):
    diagnosis = "The linear model has a gap of 0.1000 and a recall of 0.31."
    change = BETTER | {"reason": "The gap of 0.1 is large; 7 columns are noise."}
    best, log, fake, trainer = run_loop(context, review(change, diagnosis=diagnosis), STOP)
    first = log.rounds[1]
    assert first.kept and log.best_round == 1  # the run went on as usual
    assert first.diagnosis == (
        "The linear model has a gap of 0.1000 and a recall of 0.31 [not checked]."
    )
    assert first.changes[0].why == "The gap of 0.1 is large; 7 [not checked] columns are noise."
    assert "0.31 [not checked]" in "\n".join(log_lines(saved_log(context)))
