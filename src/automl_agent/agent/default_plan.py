"""Built-in defaults, used when no LLM is configured or the LLM fails (rule 9).

- Task: the column whose name appears in the goal, with a guessed problem type and the
  usual metric. If no column is named, the user must give --target.
- Cleaning plan: data/cleaner.default_cleaning_plan.
- Pipeline plan: ml/train_run.DEFAULT_PLAN (automatic settings, all models).
"""

import re

import pandas as pd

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
    cleaned = clean(data, default_cleaning_plan(profile), mode="train", target=target).data
    y = cleaned[target].dropna()
    problem_type = guess_problem_type(y)
    return TaskSpec(
        supported=True,
        problem_type=problem_type,
        target=target,
        metric=default_metric(problem_type, y),
        split=default_split(problem_type),
        confidence=DEFAULT_CONFIDENCE,
        reason=f"Chosen by simple rules: the column '{target}' is named in the goal."[:500],
    )
