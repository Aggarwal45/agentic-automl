"""Prompt version 3 of understand_task: other possible targets ("alternatives"), the rule
that they need a confidence below 0.7, and the list of goals that are not supported.
Fake LLM only."""

import json

import pytest
from pydantic import ValidationError

from automl_agent.agent.prompt_files import prompt_version, read_prompt
from automl_agent.agent.validator import check_task_against_data
from automl_agent.schemas import UNSURE_CONFIDENCE, TaskSpec
from tests.test_planner import churn, last_feedback, planner_with, task_json  # noqa: F401


def task(**changes) -> TaskSpec:
    return TaskSpec.model_validate(json.loads(task_json(**changes)))


# ---------- the schema ----------


def test_alternatives_are_empty_by_default():
    assert task().alternatives == []


def test_alternatives_with_low_confidence_are_valid():
    found = task(alternatives=["city"], confidence=0.5)
    assert found.alternatives == ["city"]


@pytest.mark.parametrize("confidence", [UNSURE_CONFIDENCE, 0.9])
def test_alternatives_need_a_confidence_below_0_7(confidence):
    with pytest.raises(ValidationError, match="confidence must be below 0.7"):
        task(alternatives=["city"], confidence=confidence)


@pytest.mark.parametrize("alternatives", [["y"], ["city", "city"]])
def test_alternatives_are_other_columns_each_once(alternatives):
    with pytest.raises(ValidationError, match="other columns than the target"):
        task(alternatives=alternatives, confidence=0.5)


def test_an_unsupported_goal_has_no_alternatives():
    with pytest.raises(ValidationError, match="only for supported"):
        TaskSpec(supported=False, confidence=0.9, reason="clustering", alternatives=["y"])


def test_at_most_5_alternatives():
    with pytest.raises(ValidationError):
        task(alternatives=[f"c{i}" for i in range(6)], confidence=0.5)


# ---------- against the data ----------


def test_an_alternative_must_be_a_real_column(churn):  # noqa: F811
    data, profile = churn
    problems = check_task_against_data(task(alternatives=["nope"], confidence=0.5), profile, data)
    assert problems == ["alternatives: column 'nope' does not exist"]


def test_an_id_column_is_not_an_alternative(churn):  # noqa: F811
    data, profile = churn
    found = task(alternatives=["customer_id"], confidence=0.5)
    assert check_task_against_data(found, profile, data) == [
        "alternatives: 'customer_id' cannot be predicted (id column)"
    ]


def test_valid_alternatives_pass_the_data_check(churn):  # noqa: F811
    data, profile = churn
    assert check_task_against_data(task(alternatives=["x"], confidence=0.5), profile, data) == []


# ---------- the planner with a fake LLM ----------


def test_alternatives_with_high_confidence_are_sent_back_and_corrected(churn):  # noqa: F811
    data, profile = churn
    too_sure = task_json(alternatives=["x"], confidence=0.9)
    unsure = task_json(alternatives=["x"], confidence=0.5)
    planner, fake = planner_with(too_sure, unsure)
    answer = planner.ask_task(profile, data)
    assert answer.attempts == 2
    assert answer.value.alternatives == ["x"] and answer.value.confidence == 0.5
    assert "confidence must be below 0.7" in last_feedback(fake)


def test_an_invented_alternative_is_sent_back(churn):  # noqa: F811
    data, profile = churn
    planner, fake = planner_with(
        task_json(alternatives=["nope"], confidence=0.5), task_json(confidence=0.5)
    )
    answer = planner.ask_task(profile, data)
    assert answer.attempts == 2 and answer.value.alternatives == []
    assert "column 'nope' does not exist" in last_feedback(fake)


def test_understand_keeps_the_alternatives(churn):  # noqa: F811
    data, profile = churn
    planner, _ = planner_with(task_json(alternatives=["x"], confidence=0.4))
    assert planner.understand(profile, data).alternatives == ["x"]


# ---------- the prompt ----------


def test_the_prompt_is_version_3():
    assert prompt_version("understand_task").startswith("3.")


@pytest.mark.parametrize(
    "words",
    [
        "clustering",
        "segments",
        "forecasting future periods",
        "images",
        "writing text",
        "dimensionality reduction",
    ],
)
def test_the_prompt_lists_what_is_not_supported(words):
    assert words in read_prompt("understand_task")[1]


def test_the_prompt_asks_for_alternatives_and_low_confidence(churn):  # noqa: F811
    data, profile = churn
    planner, _ = planner_with()
    [_, user] = planner.task_messages(profile)
    text = user["content"].casefold()
    assert "alternatives" in text and "below 0.7" in text
    assert '"alternatives"' in text  # the field is in the JSON schema too
