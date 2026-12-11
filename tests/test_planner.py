"""The three planning tasks with a fake LLM: checks, retries with clear errors, defaults."""

import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.agent.default_plan import column_named_in
from automl_agent.agent.fake_llm import FakeBackend
from automl_agent.agent.limits import estimate_messages
from automl_agent.agent.llm_client import LLMClient
from automl_agent.agent.planner import DECISIONS_FILE, Planner, PlanningError
from automl_agent.data.cleaner import default_cleaning_plan
from automl_agent.data.loader import load_csv
from automl_agent.data.profiler import profile_dataframe
from automl_agent.data.splitter import TEST_FILE, load_train
from automl_agent.ml.train_run import DEFAULT_PLAN, PlanContext, train_file
from automl_agent.schemas import PipelinePlan, TaskSpec
from tests.conftest import POSITIVE, STRANGE_COLUMN, churn_data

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


# ---------- plan_pipeline (training rows only) ----------


@pytest.fixture
def context(tmp_path) -> PlanContext:
    train = churn_data(120)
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
    kinds = {
        "customer_id": "category",
        "x": "number",
        "city": "category",
        STRANGE_COLUMN: "category",
    }
    return PlanContext(tmp_path, train, task, kinds, {"customer_id": "ID column"}, [])


GOOD_PLAN = {"models": ["linear", "lightgbm"], "rationale": "simple start"}


def test_invented_columns_the_target_and_id_columns_are_rejected(context):
    invented = GOOD_PLAN | {"encode": [{"column": "income", "method": "onehot"}]}
    uses_target = GOOD_PLAN | {"new_features": [{"name": "t", "op": "log1p", "inputs": ["y"]}]}
    uses_id = GOOD_PLAN | {"encode": [{"column": "customer_id", "method": "target"}]}
    planner, fake = planner_with(json.dumps(invented), json.dumps(uses_target), json.dumps(uses_id))
    plan = planner.pipeline_plan(context)
    feedback = [r[-1]["content"] for r in fake.requests[1:]]
    assert "encode: column 'income' does not exist" in feedback[0]
    assert "new_features: the target 'y' cannot be used" in feedback[1]
    assert plan == DEFAULT_PLAN  # the third answer was bad too
    assert "customer_id" in planner.decisions[0].problems[-2]


def test_a_valid_pipeline_plan_is_used_and_decisions_are_saved(context):
    planner, fake = planner_with(json.dumps(GOOD_PLAN))
    plan = planner.plan_maker()(context)
    assert plan == PipelinePlan(**GOOD_PLAN)
    saved = json.loads((context.run_dir / DECISIONS_FILE).read_text(encoding="utf-8"))
    assert saved["decisions"][0]["source"] == "fake"
    prompt = fake.requests[0][1]["content"]
    assert "never use: ID column" in prompt
    assert "120 training rows" in prompt


def test_a_plan_file_from_the_user_skips_the_llm(context):
    planner, fake = planner_with()
    user = PipelinePlan(models=["linear"], rationale="mine")
    assert planner.plan_maker(user)(context) == user
    assert fake.requests == []
    assert planner.decisions[0].source == "user"


def test_plan_pipeline_sees_only_training_rows(tmp_path):
    data = churn_data(300)
    data.loc[7, "x"] = 99999.0  # one extreme value: in train or in test after the split
    csv = tmp_path / "churn.csv"
    data.to_csv(csv, index=False)
    planner, fake = planner_with(json.dumps(GOOD_PLAN))
    result = train_file(
        csv,
        "y",
        seed=0,
        max_mb=10,
        max_rows=10_000,
        time_limit_seconds=300,
        positive_label=POSITIVE,
        plan_maker=planner.plan_maker(),
        artifacts_dir=tmp_path / "out",
    )
    assert len(fake.requests) == 1
    prompt = fake.prompts()
    train = load_train(result.run_dir)
    test = pd.read_parquet(result.run_dir / TEST_FILE)
    assert f"{len(train)} training rows" in prompt
    assert str(len(test)) not in prompt.split("training rows")[0]
    assert f"max {train['x'].max():.4g}" in prompt
    if 99999.0 in set(test["x"]):
        assert "1e+05" not in prompt
    share = (train["y"] == POSITIVE).mean()
    assert f"{share:.1%}" in prompt
    assert result.plan == PipelinePlan(**GOOD_PLAN)
    assert (result.run_dir / DECISIONS_FILE).is_file()


def test_onehot_on_a_column_with_many_values_is_sent_back(context):
    context.train["ticket"] = [f"T{i}" for i in range(len(context.train))]
    context.kinds["ticket"] = "category"
    onehot = GOOD_PLAN | {"encode": [{"column": "ticket", "method": "onehot"}]}
    target = GOOD_PLAN | {"encode": [{"column": "ticket", "method": "target"}]}
    planner, fake = planner_with(json.dumps(onehot), json.dumps(target))
    plan = planner.pipeline_plan(context)
    assert plan.encode[0].method == "target"
    assert "onehot on 'ticket' is not allowed: it has 120 different values" in last_feedback(fake)
