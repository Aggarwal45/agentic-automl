import pytest
from pydantic import ValidationError

from automl_agent.schemas import NewFeature, PipelinePlan, Review, TaskSpec


def task(**changes) -> dict:
    values = {
        "supported": True,
        "problem_type": "binary",
        "target": "churn",
        "metric": "roc_auc",
        "confidence": 0.9,
        "reason": "the goal names churn",
    }
    return {**values, **changes}


def test_a_complete_task_is_accepted():
    assert TaskSpec(**task()).metric == "roc_auc"


def test_an_unsupported_task_needs_nothing_else():
    spec = TaskSpec(supported=False, confidence=1, reason="clustering is not supported")
    assert spec.target is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"target": None}, "need problem_type, target and metric"),
        ({"metric": "rmse"}, "rmse does not fit binary"),
        ({"split": "group"}, "group split needs split_column"),
        ({"problem_type": "regression", "metric": "rmse", "split": "stratified"}, "stratified"),
        ({"confidence": 1.5}, "less than or equal to 1"),
        ({"surprise": 1}, "Extra inputs are not permitted"),
    ],
)
def test_bad_tasks_are_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        TaskSpec(**task(**changes))


def test_a_plan_needs_at_least_one_model():
    with pytest.raises(ValidationError, match="at least 1"):
        PipelinePlan(models=[], rationale="")


def test_a_plan_rejects_unknown_models_and_fields():
    with pytest.raises(ValidationError):
        PipelinePlan(models=["svm"], rationale="")
    with pytest.raises(ValidationError):
        PipelinePlan(models=["linear"], rationale="", code="import os")


def test_feature_names_must_be_simple():
    with pytest.raises(ValidationError):
        NewFeature(name="bad name; drop", op="sum", inputs=["a", "b"])
    assert NewFeature(name="a_plus_b", op="sum", inputs=["a", "b"]).op == "sum"


def test_revise_needs_at_least_one_change():
    with pytest.raises(ValidationError, match="revise needs at least one change"):
        Review(diagnosis="overfits", action="revise")
    assert Review(diagnosis="good enough", action="stop").changes == []
