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


# ---------- Phase 6: checks that need the training rows ----------


def rows(n_values: int, missing_share: float = 0.0, n: int = 200):
    import numpy as np
    import pandas as pd

    values = pd.Series([f"v{i % n_values}" for i in range(n)], dtype="object")
    values[: int(missing_share * n)] = np.nan
    return pd.DataFrame({"ticket": values, "a": range(n), "y": [0, 1] * (n // 2)})


def test_onehot_is_allowed_up_to_50_values():
    from automl_agent.agent.validator import ONEHOT_LIMIT, check_plan_against_rows

    onehot = plan(encode=[{"column": "ticket", "method": "onehot"}])
    assert ONEHOT_LIMIT == 50
    assert check_plan_against_rows(onehot, rows(50), "y") == []
    errors = check_plan_against_rows(onehot, rows(51), "y")
    assert errors == [
        "encode: onehot on 'ticket' is not allowed: it has 51 different values in the training "
        "rows (onehot is allowed up to 50). Use target encoding or drop the column"
    ]


def test_target_encoding_of_many_values_is_fine():
    from automl_agent.agent.validator import check_plan_against_rows

    target = plan(encode=[{"column": "ticket", "method": "target"}])
    assert check_plan_against_rows(target, rows(500, n=1000), "y") == []


def test_a_mostly_missing_column_needs_an_impute_rule_or_a_drop():
    from automl_agent.agent.validator import check_plan_against_rows

    data = rows(5, missing_share=0.78)
    used = plan(encode=[{"column": "ticket", "method": "onehot"}])
    errors = check_plan_against_rows(used, data, "y")
    assert errors == [
        "encode: 'ticket' is 78% missing in the training rows (more than 60%); add an impute "
        "rule for it (for example missing_label) or drop it"
    ]
    imputed = PipelinePlan.model_validate(
        used.model_dump() | {"impute": [{"column": "ticket", "strategy": "missing_label"}]}
    )
    assert check_plan_against_rows(imputed, data, "y") == []
    dropped = PipelinePlan.model_validate(
        used.model_dump() | {"drop": [{"column": "ticket", "reason": "mostly missing"}]}
    )
    assert check_plan_against_rows(dropped, data, "y") == []


def test_a_plan_that_leaves_a_sparse_column_alone_is_still_valid():
    """The default plan has no rules: the pipeline drops such a column by itself."""
    from automl_agent.agent.validator import check_plan_against_rows
    from automl_agent.ml.train_run import DEFAULT_PLAN

    assert check_plan_against_rows(DEFAULT_PLAN, rows(200, missing_share=0.9), "y") == []
