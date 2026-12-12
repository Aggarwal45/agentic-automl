"""The planning tasks of Phase 6. The LLM returns JSON; our code checks it.

understand_task -> TaskSpec        (before the split: whole-file profile, masked)
plan_cleaning   -> CleaningPlan    (before the split: whole-file profile, masked)

The pipeline plan is not asked for here: Phase 7 always trains the default plan first
(round 0), and the agent loop (agent/loop.py) asks the LLM to improve it.

Every answer is checked with Pydantic and then against the real data. Errors go back
to the LLM (at most 2 retries). If there is still no valid answer, the built-in default
is used and the reason is saved in llm_decisions.json, which the report shows.
"""

import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from automl_agent.agent.default_plan import default_task, metric_rule
from automl_agent.agent.llm_base import InvalidAnswer, Message
from automl_agent.agent.llm_client import Answer, LLMClient, parse_json
from automl_agent.agent.profile_text import (
    compact_profile,
    lines_from_profile,
    quote,
)
from automl_agent.agent.prompt_files import (
    build_messages,
    clean_goal,
    dataset_budget,
    prompt_version,
    schema_text,
)
from automl_agent.agent.validator import check_task_against_data
from automl_agent.data.cleaner import clean, default_cleaning_plan
from automl_agent.data.profiler import DatasetProfile
from automl_agent.schemas import CleaningPlan, TaskSpec

DECISIONS_FILE = "llm_decisions.json"
MAX_PROBLEM_LENGTH = 300
MAX_ROWS_REMOVED = 0.5  # a cleaning plan may not remove half of the rows


class PlanningError(ValueError):
    """The task cannot be worked out. The message says what the user can do."""


class Decision(BaseModel):
    """Who made one decision, and what went wrong on the way."""

    step: str  # understand_task or plan_cleaning
    source: str  # the provider (gemini, groq, ...), "default" or "user"
    model: str | None = None
    prompt_version: str | None = None
    attempts: int = 0
    from_cache: bool = False
    problems: list[str] = []


class Planner:
    def __init__(self, client: LLMClient, goal: str, max_input_tokens: int):
        self.client = client
        self.goal = goal
        self.max_input_tokens = max_input_tokens
        self.decisions: list[Decision] = []

    # ---------- 1. understand the task ----------

    def understand(self, profile: DatasetProfile, data: pd.DataFrame) -> TaskSpec:
        """The task from the goal. Raises PlanningError if neither LLM nor rules find it."""
        answer = self.ask_task(profile, data)
        if answer.value is not None:
            task, note = metric_rule(answer.value, self.goal, profile, data)
            if note:
                self.decisions[-1].problems.append(note)
            return task
        task = default_task(self.goal, profile, data)
        if task is None:
            self.decisions[-1].problems.append("no column of the table is named in the goal")
            raise PlanningError(
                "The task could not be worked out from the goal:\n- "
                + "\n- ".join(self.decisions[-1].problems)
                + "\nName the column to predict with --target COLUMN."
            )
        return task

    def ask_task(self, profile: DatasetProfile, data: pd.DataFrame) -> Answer[TaskSpec]:
        """Only the LLM part of understand: the answer after all checks, or no value.

        The evaluation (evals/runner.py) uses this too, so it measures exactly the prompt
        and the checks of a real run, without the default rules.
        """

        def check(text: str) -> TaskSpec:
            task = parse_json(text, TaskSpec)
            errors = check_task_against_data(task, profile, data)
            if errors:
                raise InvalidAnswer(errors)
            return task

        return self._ask("understand_task", self.task_messages(profile), check)

    def task_messages(self, profile: DatasetProfile) -> list[Message]:
        """The exact messages of understand_task, without asking (also for show-profile)."""
        parts = {"goal": self.goal, "schema": schema_text(TaskSpec)}
        header = [f"{profile.rows} rows, {profile.n_columns} columns. One line per column:"]
        return self._messages("understand_task", lines_from_profile(profile), header, parts)

    def user_task(self) -> None:
        self.decisions.append(Decision(step="understand_task", source="user"))

    # ---------- 2. the cleaning plan ----------

    def cleaning_plan(
        self, profile: DatasetProfile, data: pd.DataFrame, target: str
    ) -> CleaningPlan:
        name = "plan_cleaning"
        default = default_cleaning_plan(profile)

        def check(text: str) -> CleaningPlan:
            plan = parse_json(text, CleaningPlan)
            try:
                rows = len(clean(data, plan, mode="train", target=target).data)
            except (ValueError, TypeError) as error:
                raise InvalidAnswer([f"the plan cannot be applied: {error}"]) from None
            if rows < (1 - MAX_ROWS_REMOVED) * len(data):
                raise InvalidAnswer([f"the plan removes too many rows: {len(data) - rows}"])
            return plan

        parts = {
            "goal": self.goal,
            "schema": schema_text(CleaningPlan),
            "target": quote(target),
            "default_plan": _safe_json(default.model_dump_json(exclude_defaults=True)),
        }
        header = [f"{profile.rows} rows, {profile.n_columns} columns. One line per column:"]
        messages = self._messages(name, lines_from_profile(profile), header, parts)
        answer = self._ask(name, messages, check)
        return answer.value if answer.value is not None else default

    def user_cleaning_plan(self) -> None:
        self.decisions.append(Decision(step="plan_cleaning", source="user"))

    # ---------- shared ----------

    def _messages(self, name: str, lines, header: list[str], parts: dict) -> list[Message]:
        budget = dataset_budget(name, self.max_input_tokens, **parts)
        dataset = compact_profile(header, lines, budget)
        return build_messages(name, dataset=dataset, **parts)

    def _ask(self, name: str, messages: list[Message], check) -> Answer:
        version = prompt_version(name)
        answer = self.client.ask(name, version, messages, check)
        self.decisions.append(
            Decision(
                step=name,
                source=answer.provider if answer.value is not None else "default",
                model=answer.model if answer.value is not None else None,
                prompt_version=version,
                attempts=answer.attempts,
                from_cache=answer.from_cache,
                problems=[p[:MAX_PROBLEM_LENGTH] for p in answer.problems],
            )
        )
        return answer

    def save(self, run_dir: Path) -> None:
        data = {
            "goal": clean_goal(self.goal),
            "decisions": [d.model_dump() for d in self.decisions],
        }
        (Path(run_dir) / DECISIONS_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _safe_json(text: str) -> str:
    """JSON that holds values from the data: < and > escaped, like the profile."""
    return text.replace("<", "\\u003c").replace(">", "\\u003e")
