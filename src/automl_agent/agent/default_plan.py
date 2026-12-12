"""Built-in defaults, used when no LLM is configured or the LLM fails (rule 9).

- Task: the column whose name appears in the goal, with a guessed problem type and the
  usual metric. If no column is named, the user must give --target.
- Metric: the usual one from Phase 3 (ml/metrics.default_metric), unless the goal's own
  words ask for another one (metric_rule).
- Cleaning plan: data/cleaner.default_cleaning_plan.
- Pipeline plan: ml/train_run.DEFAULT_PLAN (automatic settings, all models).
"""

import re

import pandas as pd
from pydantic import ValidationError

from automl_agent.data.cleaner import clean, default_cleaning_plan
from automl_agent.data.explore import guess_problem_type
from automl_agent.data.profiler import DatasetProfile
from automl_agent.data.splitter import default_split
from automl_agent.ml.metrics import default_metric
from automl_agent.schemas import TaskSpec

DEFAULT_CONFIDENCE = 0.3


def words(text: str) -> str:
    """Lower case, with _ - . and repeated spaces turned into one space."""
    return " ".join(re.sub(r"[_\-.]+", " ", text.casefold()).split())


def column_named_in(goal: str, names: list[str]) -> str | None:
    """The longest column name that appears in the goal as whole words."""
    goal_words = f" {words(goal)} "
    found = [name for name in names if words(name) and f" {words(name)} " in goal_words]
    return max(found, key=lambda name: len(words(name)), default=None)


def default_task(goal: str, profile: DatasetProfile, data: pd.DataFrame) -> TaskSpec | None:
    """A task from simple rules, or None if the goal names no usable column."""
    usable = [c.name for c in profile.columns if c.kind not in {"id", "constant"}]
    target = column_named_in(goal, usable)
    if target is None:
        return None
    reason = f"Chosen by simple rules: the column '{target}' is named in the goal."
    return task_for_column(target, profile, data, DEFAULT_CONFIDENCE, reason)


def task_for_column(
    target: str, profile: DatasetProfile, data: pd.DataFrame, confidence: float, reason: str
) -> TaskSpec:
    """The task for a known target: guessed problem type, usual metric and split."""
    y = cleaned_target(target, profile, data)
    problem_type = guess_problem_type(y)
    return TaskSpec(
        supported=True,
        problem_type=problem_type,
        target=target,
        metric=default_metric(problem_type, y),
        split=default_split(problem_type),
        confidence=confidence,
        reason=reason[:500],
    )


def did_you_mean(task: TaskSpec) -> str:
    """For example "Did you mean MonthlyCharges or TotalCharges?"."""
    names = [task.target, *task.alternatives]
    return f"Did you mean {', '.join(names[:-1])} or {names[-1]}?"


def with_user_choices(task: TaskSpec, choices: dict) -> TaskSpec:
    """The user's choices (problem_type, split, metric, ...) win over the understood task.

    Choices that are None are not given. Raises ValueError with one plain sentence if
    the result is not a valid task."""
    given = {name: value for name, value in choices.items() if value is not None}
    if not given or not task.supported:
        return task
    if "metric" in given:  # the user's metric: no quote from the goal is needed
        given["metric_quote"] = None
    try:
        return TaskSpec.model_validate(task.model_dump() | given)
    except ValidationError as error:
        raise ValueError(error.errors()[0]["msg"].removeprefix("Value error, ")) from None


def cleaned_target(target: str, profile: DatasetProfile, data: pd.DataFrame) -> pd.Series:
    cleaned = clean(data, default_cleaning_plan(profile), mode="train", target=target).data
    return cleaned[target].dropna()


# ---------- the metric rule ----------


def goal_words(text: str) -> str:
    """Only the words: lower case, without punctuation or quote marks."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def quoted_from(quote: str | None, goal: str) -> bool:
    """True if the quote is really a part of the goal (whole words, any case)."""
    found = goal_words(quote or "")
    if not re.search(r"[^\W\d_]{3}", found):  # at least one real word
        return False
    return f" {found} " in f" {goal_words(goal)} "


def metric_rule(
    task: TaskSpec, goal: str, profile: DatasetProfile, data: pd.DataFrame
) -> tuple[TaskSpec, str | None]:
    """The usual metric, unless the LLM quoted the words of the goal that ask for another.

    Returns the task to use and, when the LLM's metric was replaced, a note that says why.
    """
    if not task.supported:
        return task, None
    usual = default_metric(task.problem_type, cleaned_target(task.target, profile, data))
    if task.metric == usual:
        return task.model_copy(update={"metric_quote": None}), None
    if quoted_from(task.metric_quote, goal):
        return task, None
    why = (
        f"the quote '{task.metric_quote}' is not in the goal"
        if task.metric_quote
        else "no words of the goal ask for it"
    )
    note = (
        f"The LLM chose the metric {task.metric}, but {why}, so the usual metric {usual} is used."
    )
    return task.model_copy(update={"metric": usual, "metric_quote": None}), note
