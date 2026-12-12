"""The agent loop (Phase 7): a plain Python loop, no agent framework.

round 0 = the default plan (or the user's plan), trained without any LLM call
for round 1 to AGENT_MAX_LLM_ROUNDS (at most 3):
    stop if there is no LLM, too few LLM calls or too little time for another round
    review = the LLM reads the best round and all earlier rounds (training rows only)
    stop if the review says stop, or no valid review came after 3 answers
    new plan = the best plan + the review's changes (applied by our code)
    stop if this plan was already tried
    train the new plan on the SAME folds
    if it is better by the rule of section 6.4: it becomes the best plan
    else: stop, and the best plan stays
The run goes on with the best plan, never simply with the latest one. So the final CV
score is never below round 0's. Every round is written to the decision log.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from automl_agent.agent.changes import apply_changes, describe, plan_key
from automl_agent.agent.compare import gain
from automl_agent.agent.llm_base import InvalidAnswer
from automl_agent.agent.llm_client import Answer, LLMClient, parse_json
from automl_agent.agent.numbers import mark_unchecked
from automl_agent.agent.profile_text import NEVER_USE, compact_profile, lines_from_train
from automl_agent.agent.prompt_files import (
    build_messages,
    dataset_budget,
    prompt_version,
    safe_block,
    schema_text,
)
from automl_agent.agent.round_info import (
    details_text,
    models_text,
    new_features_text,
    recipe_notes,
    round_details,
    safe,
    task_text,
)
from automl_agent.ml.metrics import NAMES, shown
from automl_agent.ml.pipeline import PipelineError, resolve_columns
from automl_agent.ml.train_run import (
    PlanContext,
    PlanResult,
    PlanTrainer,
    TrainError,
    plan_problems,
)
from automl_agent.ml.trainer import TIME_SHARE_FOR_TRAINING
from automl_agent.schemas import Review
from automl_agent.services.db import add_round

AGENT_LOG_FILE = "agent_log.json"
ROUNDS_FOLDER = "rounds"
REVIEW = "review_results"
CALLS_KEPT_FOR_THE_END = 1  # the final explanation always gets one call
MAX_PROBLEM_LENGTH = 300


class Change(BaseModel):
    what: str  # written by our code from the change
    why: str  # the LLM's reason


class RoundRecord(BaseModel):
    """One line of the decision log: what changed, why, and what happened."""

    number: int
    made_by: str  # "default plan", "your plan" or "groq (model)"
    diagnosis: str = ""
    changes: list[Change] = []
    best_model: str | None = None
    score: float | None = None  # the best model's CV score, as people read it
    spread: float | None = None
    fold_scores: list[float] = []  # higher is better, as stored
    gain: float | None = None  # mean gain over the folds against the best plan
    needed: float | None = None  # the gain had to be larger than this
    kept: bool = False
    outcome: str = ""
    seconds: float = 0.0


class AgentLog(BaseModel):
    metric: str
    metric_name: str
    max_llm_rounds: int
    rounds: list[RoundRecord] = []
    best_round: int = 0
    stop_code: str = ""
    stop_reason: str = ""

    def best_round_so_far(self) -> int:
        """The last kept round is the best: a round is kept only if it beat the best."""
        return max(r.number for r in self.rounds if r.kept)


@dataclass
class Stop(Exception):
    """The loop ends. code: no_llm, calls, time, no_review, review_stop, repeated,
    not_better, failed or max_rounds."""

    code: str
    reason: str


class Agent:
    def __init__(
        self,
        client: LLMClient,
        goal: str,
        max_input_tokens: int,
        max_llm_rounds: int,
        *,
        database: str | Path | None = None,
        first_made_by: str = "default plan",
        on_start=None,
        on_event=None,
    ):
        """on_start(run_dir) is called once the run folder exists (the planner saves
        its decisions there, so the report can show them).
        on_event(stage, message) (Phase 9): each line of the decision log as it happens,
        so a frontend can show it live. stage is "reviewing" or "training"."""
        self.client = client
        self.goal = goal
        self.max_input_tokens = max_input_tokens
        self.max_llm_rounds = max_llm_rounds
        self.database = database
        self.first_made_by = first_made_by
        self.on_start = on_start
        self.on_event = on_event or (lambda stage, message: None)
        self.log: AgentLog | None = None
        self.details: dict[int, dict] = {}  # round number -> details of its best model
        self.seen = ""  # the text of the last review question

    # ---------- the loop ----------

    def improve(self, context: PlanContext, first: PlanResult, train_plan: PlanTrainer):
        """The Improver for train_file: returns the best round."""
        if self.on_start is not None:
            self.on_start(context.run_dir)
        metric = context.task.metric
        self.log = AgentLog(
            metric=metric, metric_name=NAMES[metric], max_llm_rounds=self.max_llm_rounds
        )
        best, best_number = first, 0
        record = self._record(0, self.first_made_by, first)
        record.kept = True
        record.outcome = f"Round 0 ({self.first_made_by}): {self._score_text(first, metric)}."
        self._add(context, record, first)
        tried = {plan_key(first.plan): 0}
        last_seconds = first.seconds
        try:
            for number in range(1, self.max_llm_rounds + 1):
                self._check_can_start(context, last_seconds)
                self.on_event("reviewing", f"Round {number}: the LLM reviews the results.")
                answer, plan = self._review(context, best, best_number)
                if plan_key(plan) in tried:
                    raise Stop(
                        "repeated",
                        f"The plan of round {number} is the same as round "
                        f"{tried[plan_key(plan)]}, which was already tried.",
                    )
                tried[plan_key(plan)] = number
                result, record = self._train(context, number, answer, plan, train_plan)
                last_seconds = result.seconds
                if record.kept:
                    best, best_number = result, number
                else:
                    raise Stop(
                        "not_better",
                        f"Round {number} was not better than round {best_number}, "
                        f"so round {best_number}'s plan stays.",
                    )
            raise Stop(
                "max_rounds",
                f"{self.max_llm_rounds} LLM round(s) were done, the most allowed "
                "(AGENT_MAX_LLM_ROUNDS).",
            )
        except Stop as stop:
            self.log.stop_code, self.log.stop_reason = stop.code, stop.reason
        self.log.best_round = best_number
        stopped = f"Stopped: {self.log.stop_reason} Best plan: round {best_number}."
        self.on_event("training", stopped)
        self._save(context.run_dir)
        return best

    def _check_can_start(self, context: PlanContext, last_seconds: float) -> None:
        if not self.client.enabled:
            raise Stop("no_llm", "No LLM is configured (LLM_PROVIDER=none), so no review.")
        if self.client.budget.calls_left() < 1 + CALLS_KEPT_FOR_THE_END:
            raise Stop(
                "calls",
                "Not enough LLM calls left for another review (LLM_MAX_CALLS_PER_RUN); "
                "one call is kept for the final explanation.",
            )
        budget = context.budget
        allowed = TIME_SHARE_FOR_TRAINING * budget.limit
        if budget.used() + last_seconds > allowed:
            raise Stop(
                "time",
                f"Not enough time for another round: {budget.used() / 60:.1f} minutes used, "
                f"a round takes about {last_seconds / 60:.1f}, and rounds may use "
                f"{allowed / 60:.1f} of the {budget.limit / 60:.1f} minutes.",
            )

    def _train(self, context, number, answer: Answer, plan, train_plan):
        review: Review = answer.value[0]
        made_by = f"{answer.provider} ({answer.model})"
        changes = [Change(what=describe(c), why=self._marked(c.reason)) for c in review.changes]
        self.on_event("training", f"Round {number}: training the new plan on the same folds.")
        try:
            result = train_plan(plan)
        except TrainError as error:
            record = RoundRecord(
                number=number,
                made_by=made_by,
                diagnosis=self._marked(review.diagnosis),
                changes=changes,
            )
            record.outcome = f"Round {number} could not be trained: {str(error)[:200]}"
            self._add(context, record, None, plan)
            raise Stop("failed", record.outcome) from None
        record = self._record(number, made_by, result)
        record.diagnosis, record.changes = self._marked(review.diagnosis), changes
        self._compare(record, result, number, context.task.metric)
        self._add(context, record, result)
        return result, record

    def _compare(self, record: RoundRecord, result: PlanResult, number: int, metric: str):
        best_number = self.log.best_round_so_far()
        best_record = next(r for r in self.log.rounds if r.number == best_number)
        new = result.best()
        if new is None:
            record.outcome = f"Round {number}: no model finished, so it is not better."
            return
        try:
            record.gain, record.needed = gain(new.fold_scores, best_record.fold_scores)
        except ValueError:  # fewer than 2 folds: no fair comparison
            record.outcome = f"Round {number}: the fold scores cannot be compared."
            return
        record.kept = record.gain > record.needed
        verdict = "better: this is now the best plan" if record.kept else "not better"
        record.outcome = (
            f"Round {number}: {self._score_text(result, metric)}, against "
            f"{best_record.score:.4f} for round {best_number}. Mean gain over "
            f"the folds {record.gain:+.4f}; more than {record.needed:.4f} was needed: {verdict}."
        )

    # ---------- the review ----------

    def _review(self, context: PlanContext, best: PlanResult, best_number: int):
        """A valid review that asks for changes, with the new plan. Raises Stop otherwise."""
        task, train = context.task, context.train

        def check(text: str):
            review = parse_json(text, Review)
            if review.action == "stop":
                return review, None
            plan, errors = apply_changes(best.plan, review.changes, review.diagnosis)
            if not errors:
                errors = plan_problems(plan, task, train, context.kinds, context.forbidden)
            if not errors:
                try:
                    resolve_columns(
                        plan, train, task.target, context.profile_kinds, context.forbidden
                    )
                except PipelineError as error:
                    errors = [str(error)]
            if errors:
                raise InvalidAnswer(errors)
            return review, plan

        messages = self._messages(context, best, best_number)
        self.seen = messages[-1]["content"]  # numbers in the review must come from here
        answer = self.client.ask(REVIEW, prompt_version(REVIEW), messages, check, use_cache=False)
        if answer.value is None:
            problem = " ".join(answer.problems[-2:]) or "no answer"  # the last error and why
            raise Stop("no_review", f"No valid review: {problem[:MAX_PROBLEM_LENGTH]}")
        review, plan = answer.value
        if plan is None:
            raise Stop("review_stop", f"The LLM said stop: {self._marked(review.diagnosis)}")
        return answer, plan

    def _messages(self, context: PlanContext, best: PlanResult, best_number: int):
        results = self.results_text(context, best, best_number)
        parts = {
            "goal": self.goal,
            "schema": schema_text(Review),
            "task": task_text(context),
            "n_folds": str(len(context.folds)),
            "results": safe_block(results),
        }
        notes = recipe_notes(best, context.forbidden, NEVER_USE)
        for column in context.kept:
            notes[column] = notes.get(column, "") + "; kept by the user"
        features = context.train.drop(columns=[context.task.target])
        lines = lines_from_train(features, context.kinds, notes)
        header = [
            f"{len(context.train)} training rows. One line per column, with how it is prepared now:"
        ]
        budget = dataset_budget(REVIEW, self.max_input_tokens, **parts)
        dataset = compact_profile(header, lines, budget)
        return build_messages(REVIEW, dataset=dataset, **parts)

    def results_text(self, context: PlanContext, best: PlanResult, best_number: int) -> str:
        """Everything the review reads about the rounds. Training information only."""
        metric = context.task.metric
        plan = best.plan.model_dump_json(exclude={"rationale"})
        plan = plan.replace("<", "\\u003c").replace(">", "\\u003e")
        lines = [
            f"Best plan so far: round {best_number}. Its plan: {plan}",
            f"CV {NAMES[metric]} per model (mean over the folds; spread = standard deviation; "
            "train = score on each fold's training part; gap = train minus CV, higher-is-"
            "better units):",
            *models_text(best, metric),
        ]
        made = new_features_text(best)
        if made:
            lines += ["New features of this plan:", *made]
        details = self._details(context, best, best_number)
        lines += details_text(details, context.task.problem_type)
        budget, calls = context.budget, self.client.budget.calls_left()
        lines.append(
            f"Time left: {budget.left() / 60:.1f} of {budget.limit / 60:.1f} minutes; "
            f"a round takes about {best.seconds / 60:.1f} minutes. LLM calls left: {calls}."
        )
        lines.append("Earlier rounds:")
        for r in self.log.rounds:
            changes = "; ".join(f"{c.what} ({c.why})" for c in r.changes) or "none"
            lines.append(
                f"- round {r.number} ({r.made_by}): changes: {safe(changes, 600)}. {r.outcome}"
            )
        return "\n".join(lines)

    def _details(self, context, best: PlanResult, best_number: int) -> dict:
        """Computed once per best round (it needs extra fits)."""
        if best_number not in self.details:
            self.details[best_number] = round_details(context, best)
        return self.details[best_number]

    # ---------- the decision log ----------

    def _marked(self, text: str) -> str:
        """LLM text for the log: a number that is not in what the review saw is marked
        "[not checked]". The run goes on: the mark only warns the reader."""
        return mark_unchecked(text, self.seen)

    def _record(self, number: int, made_by: str, result: PlanResult) -> RoundRecord:
        best = result.best()
        metric = self.log.metric
        return RoundRecord(
            number=number,
            made_by=made_by,
            best_model=best.model if best else None,
            score=shown(metric, best.mean) if best else None,
            spread=best.std if best else None,
            fold_scores=best.fold_scores if best else [],
            seconds=round(result.seconds, 1),
        )

    @staticmethod
    def _score_text(result: PlanResult, metric: str) -> str:
        best = result.best()
        if best is None:
            return "no model finished"
        return (
            f"best model {best.model}, CV {NAMES[metric]} {shown(metric, best.mean):.4f} "
            f"(spread {best.std:.4f})"
        )

    def _add(self, context, record: RoundRecord, result: PlanResult | None, plan=None) -> None:
        self.log.rounds.append(record)
        self.on_event("training", "\n".join(round_lines(record.model_dump())))
        plan = result.plan if result is not None else plan
        folder = context.run_dir / ROUNDS_FOLDER
        folder.mkdir(exist_ok=True)
        data = {"record": record.model_dump(), "plan": plan.model_dump()}
        if result is not None:
            data["models"] = [r.model_dump() for r in result.results]
            data["recipe"] = result.recipe.model_dump()
        path = folder / f"round_{record.number}.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if self.database is not None:
            add_round(
                self.database,
                context.run_dir.name,
                record.number,
                plan.model_dump_json(),
                record.fold_scores,
                record.kept,
            )

    def _save(self, run_dir: Path) -> None:
        (run_dir / AGENT_LOG_FILE).write_text(self.log.model_dump_json(indent=2), encoding="utf-8")


def log_lines(log: dict) -> list[str]:
    """The decision log in plain language, for the terminal and the facts."""
    lines = [line for r in log["rounds"] for line in round_lines(r)]
    lines.append(f"Stopped: {log['stop_reason']}")
    lines.append(f"Best plan: round {log['best_round']}.")
    return lines


def round_lines(r: dict) -> list[str]:
    """The decision log lines of one round (a RoundRecord as a dict)."""
    lines = [f"Round {r['number']} ({r['made_by']}):"]
    if r["diagnosis"]:
        lines.append(f"  Diagnosis: {r['diagnosis']}")
    for c in r["changes"]:
        lines.append(f"  Change: {c['what']}. Why: {c['why']}")
    lines.append(f"  Result: {r['outcome']}")
    return lines
