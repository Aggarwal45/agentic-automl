from automl_agent.agent.validator import check_plan_against_data, validate_plan
from automl_agent.schemas import PipelinePlan, TaskSpec

TASK = TaskSpec(
    supported=True,
    problem_type="binary",
    target="y",
    metric="roc_auc",
    confidence=1,
    reason="test",
)
COLUMNS = {"a", "b", "city", "day", "note", "customer_id", "y"}
KINDS = {"a": "number", "b": "number", "city": "category", "day": "date", "note": "text"}


def plan(**parts) -> PipelinePlan:
    return PipelinePlan(**{"models": ["linear"], "rationale": "test", **parts})


def test_a_good_plan_has_no_problems():
    good = plan(
        drop=[{"column": "note", "reason": "noise"}],
        impute=[{"column": "a", "strategy": "median", "add_flag": True}],
        encode=[{"column": "city", "method": "onehot"}],
        new_features=[{"name": "a_per_b", "op": "ratio", "inputs": ["a", "b"]}],
    )
    assert validate_plan(good, TASK, COLUMNS) == []
    assert check_plan_against_data(good, KINDS, {}) == []


def test_the_target_and_invented_columns_are_rejected():
    bad = plan(
        impute=[{"column": "y", "strategy": "median"}],
        encode=[{"column": "nope", "method": "onehot"}],
    )
    errors = validate_plan(bad, TASK, COLUMNS)
    assert "impute: the target 'y' cannot be used" in errors
    assert "encode: column 'nope' does not exist" in errors


def test_wrong_number_of_inputs_and_repeated_names():
    bad = plan(
        new_features=[
            {"name": "s", "op": "sum", "inputs": ["a"]},
            {"name": "a", "op": "log1p", "inputs": ["b"]},
        ]
    )
    errors = validate_plan(bad, TASK, COLUMNS)
    assert "new_features: 'sum' needs 2 input(s)" in errors
    assert "new_features: name 'a' is already used" in errors


def test_dropping_every_feature_is_rejected():
    every = plan(drop=[{"column": c, "reason": "x"} for c in COLUMNS - {"y"}])
    assert "drop: at least one feature must remain" in validate_plan(every, TASK, COLUMNS)


def test_imbalance_and_target_transform_must_fit_the_problem():
    regression = TASK.model_copy(update={"problem_type": "regression", "metric": "rmse"})
    assert validate_plan(plan(imbalance="smote"), regression, COLUMNS) == [
        "imbalance: must be 'none' for regression"
    ]
    assert validate_plan(plan(target_transform="log1p"), TASK, COLUMNS) == [
        "target_transform: must be 'none' for classification"
    ]


def test_forbidden_columns_cannot_be_used_but_may_be_dropped():
    forbidden = {"customer_id": "an ID column"}
    used = plan(new_features=[{"name": "n", "op": "group_mean", "inputs": ["customer_id", "a"]}])
    errors = check_plan_against_data(used, KINDS, forbidden)
    assert errors == [
        "new_features 'n': column 'customer_id' cannot be used (an ID column)",
    ]
    dropped = plan(drop=[{"column": "customer_id", "reason": "id"}])
    assert check_plan_against_data(dropped, KINDS, forbidden) == []


def test_operations_need_the_right_column_kinds():
    bad = plan(
        impute=[{"column": "city", "strategy": "median"}],
        encode=[{"column": "day", "method": "onehot"}, {"column": "a", "method": "tfidf"}],
        new_features=[
            {"name": "r", "op": "ratio", "inputs": ["a", "city"]},
            {"name": "d", "op": "date_parts", "inputs": ["a"]},
            {"name": "g", "op": "group_mean", "inputs": ["city", "note"]},
        ],
    )
    errors = check_plan_against_data(bad, KINDS, {})
    assert "impute: 'median' needs a number column, not 'city'" in errors
    assert "encode: 'day' is a date; use the date_parts feature" in errors
    assert "encode: tfidf needs a text column, not 'a'" in errors
    assert any(e.startswith("new_features 'r': ratio needs number") for e in errors)
    assert any(e.startswith("new_features 'd': date_parts needs date") for e in errors)
    assert any(e.startswith("new_features 'g': group_mean needs number") for e in errors)
