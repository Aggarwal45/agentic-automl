"""The three planning tasks with a fake LLM: checks, retries with clear errors, defaults."""

import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.agent.default_plan import column_named_in, quoted_from
from automl_agent.agent.fake_llm import FakeBackend
from automl_agent.agent.limits import estimate_messages
from automl_agent.agent.llm_client import LLMClient
from automl_agent.agent.planner import Planner, PlanningError
from automl_agent.data.cleaner import default_cleaning_plan
from automl_agent.data.loader import load_csv
from automl_agent.data.profiler import profile_dataframe
from tests.conftest import POSITIVE, churn_data

MAX_INPUT = 5000


@pytest.fixture
def churn(tmp_path):
    csv = tmp_path / "churn.csv"
    churn_data(200).to_csv(csv, index=False)
    loaded = load_csv(csv, max_mb=10, max_rows=10_000)
    return loaded.data, profile_dataframe(loaded.data)


def planner_with(*replies, goal: str = "find the customers who will leave") -> tuple:
    fake = FakeBackend(list(replies))
    return Planner(LLMClient([fake]), goal, MAX_INPUT), fake


def task_json(**changes) -> str:
    task = {
        "supported": True,
        "problem_type": "binary",
        "target": "y",
        "positive_label": POSITIVE,
        "metric": "roc_auc",
        "split": "stratified",
        "split_column": None,
        "confidence": 0.9,
        "reason": "The goal asks who leaves.",
    }
    return json.dumps(task | changes)


def last_feedback(fake: FakeBackend) -> str:
    return fake.requests[-1][-1]["content"]


# ---------- understand_task ----------


def test_a_valid_task_is_used(churn):
    planner, fake = planner_with(task_json())
    task = planner.understand(churn[1], churn[0])
    assert (task.target, task.problem_type, task.positive_label) == ("y", "binary", POSITIVE)
    decision = planner.decisions[0]
    assert (decision.step, decision.source, decision.attempts) == ("understand_task", "fake", 1)
    assert "<goal>find the customers who will leave</goal>" in fake.requests[0][1]["content"]


def test_an_invented_target_is_rejected_with_a_clear_error(churn):
    planner, fake = planner_with(task_json(target="churned"), task_json())
    assert planner.understand(churn[1], churn[0]).target == "y"
    assert "target: column 'churned' does not exist" in last_feedback(fake)
    assert "'x'" in last_feedback(fake)  # the real columns are listed


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"target": "city", "positive_label": None}, "binary needs exactly 2 values in 'city'"),
        (
            {
                "target": "city",
                "problem_type": "regression",
                "metric": "rmse",
                "split": "random",
                "positive_label": None,
            },
            "regression needs a numeric target",
        ),
        (
            {
                "target": "x",
                "problem_type": "regression",
                "metric": "rmsle",
                "split": "random",
                "positive_label": None,
            },
            "rmsle needs a target without negative values",
        ),
        ({"positive_label": "yes"}, "positive_label: 'yes' is not a value of 'y'"),
        ({"split": "time", "split_column": "nope"}, "split_column: column 'nope' does not exist"),
        ({"target": "customer_id", "positive_label": None}, "is an ID column"),
    ],
)
def test_the_task_is_checked_against_the_data(churn, changes, error):
    planner, fake = planner_with(task_json(**changes), task_json())
    planner.understand(churn[1], churn[0])
    assert error in last_feedback(fake)


def test_a_wrong_schema_is_rejected_by_pydantic(churn):
    planner, fake = planner_with(task_json(metric="rmse"), task_json())
    planner.understand(churn[1], churn[0])
    assert "rmse does not fit binary" in last_feedback(fake)


def test_segments_are_not_supported(churn):
    reply = json.dumps(
        {"supported": False, "confidence": 0.95, "reason": "Segments are clustering."}
    )
    planner, _ = planner_with(reply, goal="Group my customers into segments")
    task = planner.understand(churn[1], churn[0])
    assert task.supported is False


def test_three_bad_answers_use_the_default_rules(churn):
    planner, fake = planner_with("bad", "{}", task_json(target="nope"), goal="predict y please")
    task = planner.understand(churn[1], churn[0])
    assert len(fake.requests) == 3
    assert task.target == "y" and task.problem_type == "binary"
    decision = planner.decisions[0]
    assert decision.source == "default" and decision.attempts == 3
    assert any("not valid" in p for p in decision.problems)


def test_no_llm_and_no_column_named_asks_for_the_target(churn):
    planner = Planner(LLMClient([]), "who will cancel?", MAX_INPUT)
    with pytest.raises(PlanningError, match="--target"):
        planner.understand(churn[1], churn[0])


def test_no_llm_uses_the_column_named_in_the_goal(churn):
    planner = Planner(LLMClient([]), "Predict X for every customer", MAX_INPUT)
    task = planner.understand(churn[1], churn[0])
    assert (task.target, task.problem_type, task.metric) == ("x", "regression", "rmse")
    assert planner.decisions[0].source == "default"


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("predict the monthly charges", "Monthly_Charges"),
        ("predict monthly charges total", "Monthly_Charges"),
        ("predict charges", "Charges"),
        ("predict nothing", None),
    ],
)
def test_the_longest_column_name_in_the_goal_wins(goal, expected):
    assert column_named_in(goal, ["Charges", "Monthly_Charges", "id"]) == expected


@pytest.mark.slow
def test_a_wide_table_stays_below_the_input_limit():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {f"feat_{i}": rng.poisson(0.3, 50).astype(str) for i in range(1, 94)}
        | {f"note_{i}_text": rng.choice(["a", "b"], 50) for i in range(300)}
        | {"target": rng.choice(["Class_1", "Class_2", "Class_3"], 50)},
        dtype="str",
    )
    reply = task_json(
        target="target", problem_type="multiclass", metric="f1_macro", positive_label=None
    )
    planner, fake = planner_with(reply, goal="predict the target class")
    planner.understand(profile_dataframe(data), data)
    assert estimate_messages(fake.requests[0]) <= MAX_INPUT
    assert '"feat_1" to "feat_93"' in fake.requests[0][1]["content"]
    assert "more columns not shown" in fake.requests[0][1]["content"]


# ---------- plan_cleaning ----------


def test_a_valid_cleaning_plan_is_used(churn):
    data, profile = churn
    plan = default_cleaning_plan(profile).model_copy(update={"strip_whitespace": False})
    planner, fake = planner_with(plan.model_dump_json())
    assert planner.cleaning_plan(profile, data, "y").strip_whitespace is False
    assert "<default_plan>" in fake.requests[0][1]["content"]


def test_a_cleaning_plan_with_an_invented_column_is_rejected(churn):
    data, profile = churn
    bad = {"steps": [{"action": "treat_as_missing", "column": "nope", "values": ["-"]}]}
    good = default_cleaning_plan(profile).model_dump_json()
    planner, fake = planner_with(json.dumps(bad), good)
    planner.cleaning_plan(profile, data, "y")
    assert "These columns are missing from the data: nope" in last_feedback(fake)


def test_bad_cleaning_answers_give_the_default_plan(churn):
    data, profile = churn
    planner, _ = planner_with("x", "y", "z")
    assert planner.cleaning_plan(profile, data, "y") == default_cleaning_plan(profile)
    assert planner.decisions[0].source == "default"


# ---------- the metric rule: the usual metric unless the goal asks for another ----------

ASKS = "find as many leavers as possible"


def test_another_metric_without_words_from_the_goal_gives_the_usual_metric(churn):
    planner, _ = planner_with(task_json(metric="accuracy"))
    task = planner.understand(churn[1], churn[0])
    assert task.metric == "roc_auc" and task.metric_quote is None
    assert planner.decisions[0].problems == [
        "The LLM chose the metric accuracy, but no words of the goal ask for it, so the "
        "usual metric roc_auc is used."
    ]


def test_another_metric_is_kept_when_the_llm_quotes_the_goal(churn):
    goal = f"Please, {ASKS.upper()}!"
    planner, _ = planner_with(task_json(metric="f1", metric_quote=f'"{ASKS}"'), goal=goal)
    task = planner.understand(churn[1], churn[0])
    assert task.metric == "f1" and task.metric_quote == f'"{ASKS}"'
    assert planner.decisions[0].problems == []


def test_an_invented_quote_gives_the_usual_metric(churn):
    planner, _ = planner_with(task_json(metric="f1", metric_quote=ASKS))  # not in this goal
    task = planner.understand(churn[1], churn[0])
    assert task.metric == "roc_auc"
    assert f"the quote '{ASKS}' is not in the goal" in planner.decisions[0].problems[0]


def test_the_usual_metric_needs_no_quote(churn):
    planner, _ = planner_with(task_json(metric="roc_auc", metric_quote="who will leave"))
    task = planner.understand(churn[1], churn[0])
    assert task.metric == "roc_auc" and task.metric_quote is None


def test_a_rare_class_makes_average_precision_the_usual_metric(churn):
    data, profile = churn
    data = data.copy()
    rare = data["y"] == POSITIVE
    data = pd.concat([data[~rare], data[rare].head(10)], ignore_index=True)  # 10 positives
    profile = profile_dataframe(data)
    planner, _ = planner_with(task_json(metric="roc_auc"))
    assert planner.understand(profile, data).metric == "average_precision"


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        (ASKS, True),
        ("as many leavers", True),
        ("leavers as possible.", True),
        ("many leaver", False),  # not whole words
        ("as", False),  # no real word
        ("", False),
        (None, False),
    ],
)
def test_a_quote_must_be_whole_words_of_the_goal(quote, found):
    assert quoted_from(quote, f"Please {ASKS}") is found
