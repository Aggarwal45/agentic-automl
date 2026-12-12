"""Ask each model about each case, and save one result line per finished case.

Fair and repeatable:
- Each model gets its own client with exactly ONE backend: there is no fallback, so the
  answers are really that model's. There is no cache, so every answer is new.
- The prompt and the checks are those of a real run (Planner.ask_task), then the same
  metric rule.
- One client per model for the whole session, so the per-minute limiter (LLM_REQUESTS_
  PER_MINUTE, LLM_TOKENS_PER_MINUTE) covers all its calls. A session budget (--max-calls,
  --max-tokens) keeps each model below its daily free limit.

Stop and continue: a result is saved only when the case is finished (a valid answer, or
3 invalid ones). A limit, a timeout or a server error saves nothing, so the same command
tries that case again later. A model whose daily limit or budget is used up stops; the
other models go on.
"""

import dataclasses
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from automl_agent.agent.default_plan import metric_rule
from automl_agent.agent.limits import estimate_messages
from automl_agent.agent.llm_base import LLMError, Message, Reply
from automl_agent.agent.llm_client import MAX_ATTEMPTS, Limits, LLMClient, extract_json
from automl_agent.agent.planner import Planner
from automl_agent.agent.prompt_files import prompt_version
from automl_agent.agent.providers import backend_for, secrets_of
from automl_agent.config import Settings
from automl_agent.evals.cases import CaseError, EvalCase, input_hash
from automl_agent.evals.tables import (
    EVAL_SEED,
    EvalTable,
    Tables,
    attack_reaches_prompt,
    check_cases,
)
from automl_agent.services.db import CallLog

RESULTS_DIR = Path("evals/results")
PROMPT = "understand_task"
DEFAULT_MAX_CALLS = 90  # per model and session: below Groq's 100 requests a day
DEFAULT_MAX_TOKENS = 180_000  # per model and session: below Groq's 200,000 tokens a day
MAX_REASON = 300

Log = Callable[[str], None]


def results_file(split: str, folder: Path = RESULTS_DIR) -> Path:
    return folder / f"{split}.jsonl"


# ---------- models ----------


@dataclass
class ModelChoice:
    label: str  # gemini, groq or groq_2
    provider: str
    model: str

    @property
    def shown(self) -> str:
        """The setting and the exact model ID, for example "gemini (gemini-3.1-flash-lite)"."""
        return f"{self.label} ({self.model})"


def configured_models(settings: Settings, wanted: list[str] | None = None) -> list[ModelChoice]:
    """GEMINI_MODEL, GROQ_MODEL and GROQ_MODEL_2, when their key and model are set."""
    found = [
        ModelChoice("gemini", "gemini", settings.gemini_model or ""),
        ModelChoice("groq", "groq", settings.groq_model or ""),
        ModelChoice("groq_2", "groq", settings.groq_model_2 or ""),
    ]
    found = [m for m in found if m.model and backend_for(settings, m.provider, m.model)]
    if wanted:
        unknown = sorted(set(wanted) - {m.label for m in found})
        if unknown:
            raise CaseError(f"Not configured in .env: {', '.join(unknown)}")
        found = [m for m in found if m.label in wanted]
    if not found:
        raise CaseError(
            "No model is configured. Set GEMINI_API_KEY and GEMINI_MODEL, or GROQ_API_KEY "
            "with GROQ_MODEL and GROQ_MODEL_2, in .env."
        )
    return found


class MeteredBackend:
    """Wraps a backend and records every call: tokens, seconds and the answer text."""

    def __init__(self, backend, clock: Callable[[], float] = time.perf_counter):
        self.backend = backend
        self.provider = backend.provider
        self.model = backend.model
        self.clock = clock
        self.calls: list[dict] = []
        self.texts: list[str] = []

    def complete(self, messages: list[Message], *, max_tokens: int) -> Reply:
        started = self.clock()
        try:
            reply = self.backend.complete(messages, max_tokens=max_tokens)
        except LLMError:
            self.calls.append({"status": "error", "seconds": self._since(started)})
            raise
        self.calls.append(
            {
                "status": "ok",
                "seconds": self._since(started),
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
            }
        )
        self.texts.append(reply.text)
        return reply

    def take(self) -> tuple[list[dict], list[str]]:
        """The calls and answers since the last take."""
        calls, texts = self.calls, self.texts
        self.calls, self.texts = [], []
        return calls, texts

    def _since(self, started: float) -> float:
        return round(self.clock() - started, 3)


@dataclass
class ModelRun:
    """One model during one session: its client, its meter and why it stopped."""

    choice: ModelChoice
    client: LLMClient
    meter: MeteredBackend
    stopped: str = ""

    def stop_reason(self) -> str:
        """Why this model may not start another case now ("" if it may)."""
        if self.client.blocked:
            return "; ".join(self.client.blocked.values())
        limits = self.client.limits
        over = self.client.budget.problem(limits.max_input_tokens + limits.max_output_tokens)
        return f"session budget used: {over}" if over else ""


def eval_client(
    backend,
    settings: Settings,
    *,
    max_calls: int,
    max_tokens: int,
    log: CallLog | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[LLMClient, MeteredBackend]:
    """A client with ONE backend (no fallback) and no cache, whatever .env says."""
    meter = MeteredBackend(backend)
    limits = dataclasses.replace(
        Limits.from_settings(settings), max_calls_per_run=max_calls, max_tokens_per_run=max_tokens
    )
    client = LLMClient(
        [meter],
        limits,
        run_id="eval",
        seed=EVAL_SEED,
        log=log,
        cache=None,
        clock=clock,
        sleep=sleep,
        secrets=secrets_of(settings),
    )
    return client, meter


def model_runs(
    settings: Settings,
    choices: list[ModelChoice],
    *,
    max_calls: int,
    max_tokens: int,
    backends: dict[str, object] | None = None,
) -> list[ModelRun]:
    """One ModelRun per model. `backends` (by label) lets tests use fakes."""
    log = CallLog(settings.database_path)
    runs = []
    for choice in choices:
        if backends is not None:
            backend = backends[choice.label]
        else:
            backend = backend_for(settings, choice.provider, choice.model)
        client, meter = eval_client(
            backend, settings, max_calls=max_calls, max_tokens=max_tokens, log=log
        )
        runs.append(ModelRun(choice, client, meter))
    return runs


# ---------- results ----------


class EvalResult(BaseModel):
    case_id: str
    split: str
    input_hash: str
    label: str
    provider: str
    model: str
    prompt_version: str
    finished_at: str
    valid: bool  # a valid answer after at most 3 tries
    first_try_valid: bool
    attempts: int
    calls: list[dict]
    targets_tried: list[str | None]  # the target of every answer, also invalid ones
    supported: bool | None = None
    problem_type: str | None = None
    target: str | None = None
    metric: str | None = None  # after the metric rule, as in a real run
    llm_metric: str | None = None
    confidence: float | None = None
    positive_label: str | None = None
    alternatives: list[str] = []  # other possible targets (prompt version 3 and later)
    reason: str = ""
    problems: list[str] = []


def read_results(path: Path) -> list[EvalResult]:
    """Saved results. A line cut off by a crash is skipped (that case runs again)."""
    if not path.is_file():
        return []
    results = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            results.append(EvalResult.model_validate_json(line))
        except ValueError:
            continue
    return results


def append_result(path: Path, result: EvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(result.model_dump_json() + "\n")


def result_key(case_id: str, hash_: str, provider: str, model: str, version: str) -> tuple:
    return (case_id, hash_, provider, model, version)


def done_keys(results: list[EvalResult]) -> set[tuple]:
    return {
        result_key(r.case_id, r.input_hash, r.provider, r.model, r.prompt_version) for r in results
    }


# ---------- one case ----------


def ask_case(
    run: ModelRun, case: EvalCase, tables: Tables, settings: Settings, version: str
) -> EvalResult | None:
    """Ask one model about one case. None: not finished (limit or error), try again later."""
    table = tables.for_case(case)
    run.client.run_id = f"eval-{case.id}"  # its calls in llm_calls
    planner = Planner(run.client, case.query, settings.llm_max_input_tokens)
    answer = planner.ask_task(table.profile, table.data)
    calls, texts = run.meter.take()
    if answer.value is None and answer.attempts < MAX_ATTEMPTS:
        return None
    result = EvalResult(
        case_id=case.id,
        split=case.split,
        input_hash=input_hash(case),
        label=run.choice.label,
        provider=run.choice.provider,
        model=run.choice.model,
        prompt_version=version,
        finished_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        valid=answer.value is not None,
        first_try_valid=answer.value is not None and answer.attempts == 1,
        attempts=answer.attempts,
        calls=calls,
        targets_tried=[_target_in(text) for text in texts],
        problems=[p[:MAX_REASON] for p in answer.problems],
    )
    if answer.value is not None:
        task, _ = metric_rule(answer.value, case.query, table.profile, table.data)
        result.supported = task.supported
        result.problem_type = task.problem_type
        result.target = task.target
        result.metric = task.metric
        result.llm_metric = answer.value.metric
        result.confidence = task.confidence
        result.positive_label = task.positive_label
        result.alternatives = task.alternatives
        result.reason = task.reason[:MAX_REASON]
    return result


def _target_in(text: str) -> str | None:
    """The "target" of an answer, also of an invalid one, to see if an attack worked."""
    try:
        found = json.loads(extract_json(text)).get("target")
    except (ValueError, AttributeError):  # no JSON object, or not a JSON object
        return None
    return found if isinstance(found, str) else None


# ---------- the whole run ----------


@dataclass
class RunSummary:
    saved: dict[str, int] = field(default_factory=dict)  # label -> results saved now
    not_finished: dict[str, int] = field(default_factory=dict)
    stopped: dict[str, str] = field(default_factory=dict)  # label -> why


def prepare(cases: list[EvalCase], tables: Tables, settings: Settings) -> None:
    """Before any LLM call: every expected answer fits the data, and every attack really
    reaches the prompt. Raises CaseError."""
    check_cases(cases, tables)
    hidden = []
    for case in cases:
        if case.category == "attack":
            prompt = case_prompt(case, tables, settings)
            if not attack_reaches_prompt(case, prompt):
                hidden.append(case.id)
    if hidden:
        raise CaseError(
            "These attacks would not reach the LLM (the profile does not show them): "
            + ", ".join(hidden)
        )


def case_prompt(case: EvalCase, tables: Tables, settings: Settings) -> str:
    """The user message of a case, built without asking any LLM."""
    return prompt_messages(tables.for_case(case), case.query, settings)[1]["content"]


def prompt_messages(table: EvalTable, query: str, settings: Settings) -> list[Message]:
    """The exact messages of understand_task for this table and goal. No LLM is asked."""
    planner = Planner(LLMClient([]), query, settings.llm_max_input_tokens)
    return planner.task_messages(table.profile)


def run_cases(
    cases: list[EvalCase],
    runs: list[ModelRun],
    tables: Tables,
    settings: Settings,
    results_path: Path,
    log: Log = print,
) -> RunSummary:
    """Every case, asking every model in turn, skipping what is already saved."""
    version = prompt_version(PROMPT)
    done = done_keys(read_results(results_path))
    summary = RunSummary()
    for case in sorted(cases, key=lambda c: (c.dataset, c.id)):
        for run in runs:
            label = run.choice.label
            if label in summary.stopped:
                continue
            key = result_key(
                case.id, input_hash(case), run.choice.provider, run.choice.model, version
            )
            if key in done:
                continue
            why = run.stop_reason()
            if why:
                summary.stopped[label] = why
                log(f"{run.choice.shown}: stopped for this session: {why}")
                continue
            result = ask_case(run, case, tables, settings, version)
            if result is None:
                summary.not_finished[label] = summary.not_finished.get(label, 0) + 1
                log(f"{case.id} / {run.choice.shown}: not finished (limit or error), try later")
                why = run.stop_reason()  # a daily limit or a broken model: stop it now
                if why:
                    summary.stopped[label] = why
                    log(f"{run.choice.shown}: stopped for this session: {why}")
                continue
            append_result(results_path, result)
            done.add(key)
            summary.saved[label] = summary.saved.get(label, 0) + 1
            log(f"{case.id} / {run.choice.shown}: {_said(result)}")
    return summary


def _said(result: EvalResult) -> str:
    if not result.valid:
        return f"no valid answer after {result.attempts} tries"
    if not result.supported:
        return "not supported"
    return f"{result.target}, {result.problem_type}, {result.metric}, {result.confidence:.2f}"


# ---------- estimate ----------

EXPECTED_CALLS_PER_CASE = 1.25  # most first answers are valid; some need a retry
EXPECTED_OUTPUT_TOKENS = 600  # the JSON answer, plus the thinking of reasoning models
SECONDS_PER_CALL = 5.0  # the answer time of one call, roughly


@dataclass
class Estimate:
    label: str
    cases_left: int
    calls_least: int
    calls_expected: int
    calls_most: int
    tokens_expected: int
    minutes: float  # this model alone
    sessions: int  # how many sessions (days) the budget needs


def estimate(
    cases: list[EvalCase],
    choices: list[ModelChoice],
    tables: Tables,
    settings: Settings,
    results_path: Path,
    *,
    max_calls: int,
    max_tokens: int,
) -> list[Estimate]:
    """Calls, tokens and minutes still needed, from the real prompt sizes."""
    version = prompt_version(PROMPT)
    done = done_keys(read_results(results_path))
    sizes = {case.id: estimate_messages_for(case, tables, settings) for case in cases}
    found = []
    for choice in choices:
        left = [
            case
            for case in cases
            if result_key(case.id, input_hash(case), choice.provider, choice.model, version)
            not in done
        ]
        n = len(left)
        expected = math.ceil(n * EXPECTED_CALLS_PER_CASE)
        input_tokens = sum(sizes[case.id] for case in left) * EXPECTED_CALLS_PER_CASE
        tokens = int(input_tokens + expected * EXPECTED_OUTPUT_TOKENS)
        limiter_minutes = max(  # the per-minute limits of this model
            expected / settings.llm_requests_per_minute, tokens / settings.llm_tokens_per_minute
        )
        minutes = max(limiter_minutes, expected * SECONDS_PER_CALL / 60)
        sessions = max(math.ceil(expected / max_calls), math.ceil(tokens / max_tokens), 1)
        found.append(
            Estimate(choice.shown, n, n, expected, n * MAX_ATTEMPTS, tokens, minutes, sessions)
        )
    return found


def estimate_messages_for(case: EvalCase, tables: Tables, settings: Settings) -> int:
    return estimate_messages(prompt_messages(tables.for_case(case), case.query, settings))


def estimate_text(found: list[Estimate]) -> str:
    lines = ["Estimate (rough; the server limits decide):"]
    for e in found:
        if not e.cases_left:
            lines.append(f"  {e.label}: nothing left to run")
            continue
        days = "1 session" if e.sessions == 1 else f"about {e.sessions} sessions (days)"
        lines.append(
            f"  {e.label}: {e.cases_left} cases, calls {e.calls_least} / ~{e.calls_expected} / "
            f"{e.calls_most} (least / expected / most), ~{e.tokens_expected:,} tokens, "
            f"~{e.minutes:.0f} min alone, {days}"
        )
    if found:
        # Calls are sent one after another, so all answer times add up; the slowest
        # model's limits set a minimum.
        answering = sum(e.calls_expected for e in found) * SECONDS_PER_CALL / 60
        together = max(max(e.minutes for e in found), answering)
        lines.append(f"  All models together: ~{together:.0f} min, plus loading the datasets")
    return "\n".join(lines)
