"""Phase 7: the changes of a review are applied by our code, each with a reason."""

import pytest
from pydantic import TypeAdapter, ValidationError

from automl_agent.agent.changes import apply_changes, describe, plan_key
from automl_agent.schemas import PipelinePlan, PlanChange, Review

BASE = PipelinePlan(models=["linear", "lightgbm"], rationale="start")
CHANGE = TypeAdapter(PlanChange)


def change(**fields):
    return CHANGE.validate_python(fields | {"reason": fields.get("reason", "the numbers say so")})


def applied(*changes, plan: PipelinePlan = BASE) -> PipelinePlan:
    new, errors = apply_changes(plan, list(changes), "round 1: try it")
    assert errors == []
    return new


def test_every_kind_of_change_is_applied():
    new = applied(
        change(change="drop_column", column="Ticket", reason="many values, low importance"),
        change(change="set_impute", column="Age", strategy="median", add_flag=True),
        change(change="set_encode", column="Name", method="tfidf"),
        change(change="add_feature", name="family", op="sum", inputs=["SibSp", "Parch"]),
        change(change="set_selection", value="importance"),
    )
    assert [(d.column, d.reason) for d in new.drop] == [("Ticket", "many values, low importance")]
    assert new.impute[0].add_flag and new.encode[0].method == "tfidf"
    assert new.new_features[0].name == "family" and new.selection == "importance"
    assert new.rationale == "round 1: try it"
    again = applied(
        change(change="use_column", column="Ticket"),
        change(change="remove_feature", name="family"),
        change(change="set_imbalance", value="class_weight"),
        change(change="set_models", models=["catboost"]),
        plan=new,
    )
    assert again.drop == [] and again.new_features == []
    assert again.imbalance == "class_weight" and again.models == ["catboost"]
    regression = applied(change(change="set_target_transform", value="log1p"))
    assert regression.target_transform == "log1p"


def test_a_rule_for_the_same_column_replaces_the_old_one():
    first = applied(change(change="set_encode", column="city", method="onehot"))
    second = applied(change(change="set_encode", column="city", method="target"), plan=first)
    assert [(r.column, r.method) for r in second.encode] == [("city", "target")]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (dict(change="use_column", column="x"), "'x' is not dropped by the plan"),
        (dict(change="remove_feature", name="f"), "the plan has no new feature 'f'"),
        (dict(change="set_selection", value="none"), "already uses selection 'none'"),
        (dict(change="set_models", models=["lightgbm", "linear"]), "exactly these models"),
    ],
)
def test_a_change_that_cannot_be_applied_is_a_clear_error(bad, message):
    new, errors = apply_changes(BASE, [change(**bad)], "r")
    assert new is None
    assert errors and message in errors[0] and errors[0].startswith("changes.0")


def test_dropping_twice_and_too_many_features_are_errors():
    dropped = applied(change(change="drop_column", column="a"))
    _, errors = apply_changes(dropped, [change(change="drop_column", column="a")], "r")
    assert "'a' is already dropped" in errors[0]
    many = [change(change="add_feature", name=f"f{i}", op="log1p", inputs=["x"]) for i in range(5)]
    full = applied(*many)
    full = applied(
        *[change(change="add_feature", name=f"g{i}", op="log1p", inputs=["x"]) for i in range(5)],
        plan=full,
    )
    _, errors = apply_changes(
        full, [change(change="add_feature", name="h", op="log1p", inputs=["x"])], "r"
    )
    assert "the changed plan is not valid" in errors[0] and "new_features" in errors[0]


def test_dropping_a_column_needs_a_reason():
    with pytest.raises(ValidationError, match="reason"):
        CHANGE.validate_python({"change": "drop_column", "column": "Name", "reason": ""})
    with pytest.raises(ValidationError, match="reason"):
        CHANGE.validate_python({"change": "drop_column", "column": "Name"})


def test_a_review_cannot_change_the_metric():
    with pytest.raises(ValidationError, match="metric"):
        Review.model_validate({"diagnosis": "use accuracy", "action": "stop", "metric": "accuracy"})
    with pytest.raises(ValidationError, match="change"):
        CHANGE.validate_python({"change": "set_metric", "value": "accuracy", "reason": "easier"})


def test_revise_needs_changes_and_stop_has_none():
    with pytest.raises(ValidationError, match="revise needs at least one change"):
        Review(diagnosis="overfits", action="revise")
    with pytest.raises(ValidationError, match="stop must come without changes"):
        Review.model_validate(
            {
                "diagnosis": "fine",
                "action": "stop",
                "changes": [{"change": "set_selection", "value": "importance", "reason": "fewer"}],
            }
        )
    assert Review(diagnosis="good enough", action="stop").changes == []


def test_plans_that_train_the_same_way_have_the_same_key():
    a = applied(
        change(change="drop_column", column="a", reason="first reason"),
        change(change="drop_column", column="b"),
    )
    b = applied(
        change(change="drop_column", column="b", reason="other words"),
        change(change="drop_column", column="a"),
    )
    assert plan_key(a) == plan_key(b)
    assert plan_key(a) != plan_key(BASE)
    assert plan_key(BASE) == plan_key(BASE.model_copy(update={"models": ["lightgbm", "linear"]}))


def test_describe_says_what_changed_in_plain_words():
    assert describe(change(change="drop_column", column="Ticket")) == "drop 'Ticket'"
    assert (
        describe(change(change="add_feature", name="fam", op="sum", inputs=["SibSp", "Parch"]))
        == "add 'fam' = sum of SibSp, Parch"
    )
    assert describe(change(change="set_imbalance", value="class_weight")) == (
        "class imbalance: class_weight"
    )


def test_a_review_has_at_most_3_changes():
    one = {"change": "set_selection", "value": "importance", "reason": "fewer features"}
    Review.model_validate({"diagnosis": "d", "action": "revise", "changes": [one] * 3})
    with pytest.raises(ValidationError, match="at most 3 items"):
        Review.model_validate({"diagnosis": "d", "action": "revise", "changes": [one] * 4})
