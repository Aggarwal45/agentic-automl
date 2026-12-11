"""Ask an LLM for JSON, check the answer, and never let a failure stop the run.

The order for every question:
1. The main provider. If it answers with invalid JSON, the exact error is sent back,
   at most 2 times (3 answers in total). Then the caller uses its default.
2. If the main provider is not available (limit used up, server down, key rejected),
   the fallback provider gets the same conversation.
3. If no provider answers, `value` is None and the caller uses its default.

Before every call the limits per minute (limits.RateLimiter) and per run
(limits.RunBudget) are checked. Every call is logged in SQLite (services/db.py).
"""

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError

from automl_agent.agent.limits import (
    TOKENS_PER_MESSAGE,
    RateLimiter,
    RunBudget,
    estimate_messages,
    estimate_tokens,
)
from automl_agent.agent.llm_base import (
    BadRequest,
    ChatBackend,
    InvalidAnswer,
    LLMError,
    Message,
    RateLimited,
)
from automl_agent.services.db import CallLog, LLMCall

MAX_ATTEMPTS = 3  # one answer and at most 2 retries
MAX_RATE_LIMIT_WAITS = 2
GROWING_WAITS = (5.0, 15.0, 45.0)  # seconds, when the server does not say how long
MAX_ECHO = 1500  # characters of a wrong answer that are sent back with the errors
MAX_FEEDBACK = 1500  # characters of the error list
FEEDBACK = (
    "Your answer was not valid:\n{errors}\n"
    "Return the complete corrected JSON object only, with no other text."
)
# Room that one retry (the wrong answer and the errors) needs inside LLM_MAX_INPUT_TOKENS
RETRY_RESERVE_TOKENS = estimate_tokens("x" * (MAX_ECHO + MAX_FEEDBACK) + FEEDBACK) + (
    2 * TOKENS_PER_MESSAGE
)
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class Limits:
    requests_per_minute: int = 8
    tokens_per_minute: int = 7500
    max_input_tokens: int = 5000
    max_output_tokens: int = 2000
    max_wait_seconds: float = 60
    max_calls_per_run: int = 15
    max_tokens_per_run: int = 60_000

    @classmethod
    def from_settings(cls, settings) -> "Limits":
        return cls(
            requests_per_minute=settings.llm_requests_per_minute,
            tokens_per_minute=settings.llm_tokens_per_minute,
            max_input_tokens=settings.llm_max_input_tokens,
            max_output_tokens=settings.llm_max_output_tokens,
            max_wait_seconds=settings.llm_max_wait_seconds,
            max_calls_per_run=settings.llm_max_calls_per_run,
            max_tokens_per_run=settings.llm_max_tokens_per_run,
        )


@dataclass
class Answer[T]:
    value: T | None = None  # None: use the default
    provider: str | None = None
    model: str | None = None
    attempts: int = 0  # answers that were checked
    problems: list[str] = field(default_factory=list)
    from_cache: bool = False


# ---------- JSON ----------


def extract_json(text: str) -> str:
    """The JSON object inside an answer: without <think> parts, code fences or chat."""
    text = THINKING.sub("", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise InvalidAnswer(["the answer contains no JSON object; return one JSON object only"])
    return text[start : end + 1]


def parse_json[M: BaseModel](text: str, model: type[M]) -> M:
    """Parse and validate an answer with Pydantic. Errors become clear lines."""
    try:
        return model.model_validate_json(extract_json(text))
    except ValidationError as error:
        raise InvalidAnswer(validation_errors(error)) from None


def validation_errors(error: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(part) for part in e['loc']) or 'answer'}: {e['msg']}"
        for e in error.errors()
    ]


# ---------- cache (development only) ----------


class AnswerCache:
    """Saved answers, so repeated development runs do not use the free limits.

    The key contains provider, model, prompt version, the full input and the run seed.
    Only answers that passed every check are saved.
    """

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def key(
        self, provider: str, model: str, prompt_version: str, messages: list[Message], seed: int
    ) -> str:
        parts = {
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "messages": messages,
            "seed": seed,
        }
        text = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        path = self.folder / f"{key}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["text"]

    def put(self, key: str, text: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / f"{key}.json").write_text(json.dumps({"text": text}), encoding="utf-8")


# ---------- the client ----------


class LLMClient:
    def __init__(
        self,
        backends: list[ChatBackend],
        limits: Limits | None = None,
        *,
        run_id: str = "",
        seed: int = 0,
        log: CallLog | None = None,
        cache: AnswerCache | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        secrets: list[str] | tuple[str, ...] = (),
    ):
        self.backends = backends
        self.limits = limits or Limits()
        self.run_id = run_id
        self.seed = seed
        self.log = log
        self.cache = cache
        self.clock = clock
        self.sleep = sleep
        self.secrets = [s for s in secrets if s]
        self.budget = RunBudget(self.limits.max_calls_per_run, self.limits.max_tokens_per_run)
        self.blocked: dict[int, str] = {}  # id(backend) -> why it is not used any more
        self.limiters: dict[tuple[str, str], RateLimiter] = {}
        self._question_length = 0  # messages of the question, before any retry
        self._max_attempts = MAX_ATTEMPTS  # for the question being asked
        self._cache_on = cache is not None

    @property
    def enabled(self) -> bool:
        return bool(self.backends)

    def ask[T](
        self,
        purpose: str,
        prompt_version: str,
        messages: list[Message],
        check: Callable[[str], T],
        *,
        max_attempts: int = MAX_ATTEMPTS,
        use_cache: bool = True,
    ) -> Answer[T]:
        """Ask until an answer passes `check`, or give up. Never raises for LLM problems.

        check(text) returns the value or raises InvalidAnswer with the errors to send back.
        max_attempts: answers that are checked, in total (3: one answer and 2 retries).
        use_cache=False: never read or save a saved answer (Phase 7 reviews, because they
        compare plans, and the final explanation).
        """
        answer: Answer[T] = Answer()
        if not self.backends:
            answer.problems.append("no LLM is configured (LLM_PROVIDER=none)")
            return answer
        conversation = list(messages)
        self._question_length = len(messages)
        self._max_attempts = max_attempts
        self._cache_on = use_cache and self.cache is not None
        for backend in self.backends:
            if id(backend) in self.blocked:
                answer.problems.append(f"{_name(backend)} skipped: {self.blocked[id(backend)]}")
                continue
            outcome = self._ask_backend(
                backend, purpose, prompt_version, conversation, check, answer
            )
            if outcome != "switch":
                break
        return answer

    def _ask_backend(self, backend, purpose, version, conversation, check, answer) -> str:
        """Returns "done" (valid answer), "switch" (try the fallback) or "stop"."""
        waits = 0
        call = {"purpose": purpose, "version": version, "backend": backend}
        while answer.attempts < self._max_attempts:
            attempt = answer.attempts + 1
            if self._from_cache(backend, version, conversation, check, answer, call):
                return "done"
            input_tokens = self._fit(conversation)
            if input_tokens > self.limits.max_input_tokens:
                answer.problems.append(
                    f"the question is too long ({input_tokens} tokens, "
                    f"LLM_MAX_INPUT_TOKENS is {self.limits.max_input_tokens})"
                )
                return "stop"
            reserved = input_tokens + self.limits.max_output_tokens
            over = self.budget.problem(reserved)
            if over:
                answer.problems.append(f"no more LLM calls: {over}")
                self._log(call, attempt, "budget", error=over)
                return "stop"
            entry = self._limiter(backend).wait_for(reserved)
            self.budget.add_call()
            started = self.clock()
            try:
                reply = backend.complete(conversation, max_tokens=self.limits.max_output_tokens)
            except RateLimited as error:
                seconds = self.clock() - started
                status = "daily_limit" if error.daily else "rate_limited"
                self._log(call, attempt, status, seconds=seconds, error=str(error))
                wait = _wait_after(error, waits)
                if (
                    error.daily
                    or waits >= MAX_RATE_LIMIT_WAITS
                    or wait > self.limits.max_wait_seconds
                ):
                    if error.daily:  # waiting will not help today: never ask it again
                        self._block(backend, f"daily limit used up: {error}", answer)
                    else:  # a minute limit: use the fallback now, try again next question
                        why = self._clean(str(error))
                        answer.problems.append(
                            f"{_name(backend)} not used: rate limit, wait {wait:.0f} s: {why}"
                        )
                    return "switch"
                self.sleep(wait)
                waits += 1
                continue
            except BadRequest as error:
                seconds = self.clock() - started
                if not error.invalid_json:
                    self._log(call, attempt, "error", seconds=seconds, error=str(error))
                    self._block(backend, str(error), answer)
                    return "switch"
                answer.attempts += 1
                self._log(call, attempt, "invalid", seconds=seconds, error=str(error))
                self._invalid(backend, answer, conversation, None, [str(error)])
                continue
            except LLMError as error:
                self._log(call, attempt, "error", seconds=self.clock() - started, error=str(error))
                self._block(backend, str(error), answer)
                return "switch"

            seconds = self.clock() - started
            used = reply.input_tokens + reply.output_tokens
            self._limiter(backend).settle(entry, used)
            self.budget.add_tokens(used)
            answer.attempts += 1
            tokens = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
            try:
                if reply.finish_reason == "length":
                    raise InvalidAnswer(
                        [
                            f"the answer was cut off at {self.limits.max_output_tokens} tokens; "
                            "give a shorter answer"
                        ]
                    )
                value = check(reply.text)
            except InvalidAnswer as error:
                self._log(
                    call,
                    attempt,
                    "invalid",
                    seconds=seconds,
                    error="; ".join(error.errors),
                    **tokens,
                )
                self._invalid(backend, answer, conversation, reply.text, error.errors)
                continue
            self._log(call, attempt, "ok", seconds=seconds, **tokens)
            if self._cache_on:
                self.cache.put(self._cache_key(backend, version, conversation), reply.text)
            answer.value, answer.provider, answer.model = value, backend.provider, backend.model
            return "done"
        answer.problems.append(f"no valid answer after {self._max_attempts} tries")
        return "stop"

    def _fit(self, conversation: list[Message]) -> int:
        """Drop the oldest retry (wrong answer and errors) while the input is too long."""
        start = self._question_length
        tokens = estimate_messages(conversation)
        while tokens > self.limits.max_input_tokens and len(conversation) > start + 2:
            remove = 2 if conversation[start]["role"] == "assistant" else 1
            del conversation[start : start + remove]
            tokens = estimate_messages(conversation)
        return tokens

    def _invalid(self, backend, answer, conversation, text: str | None, errors: list[str]):
        """Record the problem and add the answer and the exact errors to the conversation."""
        listed = "\n".join(f"- {self._clean(e)}" for e in errors)[:MAX_FEEDBACK]
        answer.problems.append(f"{_name(backend)} answer {answer.attempts} not valid:\n{listed}")
        if text is not None:
            conversation.append({"role": "assistant", "content": text[:MAX_ECHO]})
        conversation.append({"role": "user", "content": FEEDBACK.format(errors=listed)})

    def _from_cache(self, backend, version, conversation, check, answer, call) -> bool:
        if not self._cache_on:
            return False
        text = self.cache.get(self._cache_key(backend, version, conversation))
        if text is None:
            return False
        try:
            value = check(text)
        except InvalidAnswer:
            return False  # saved with older checks: ask again
        self._log(call, answer.attempts + 1, "cache", input_tokens=0, output_tokens=0, seconds=0)
        answer.value, answer.provider, answer.model = value, backend.provider, backend.model
        answer.attempts += 1
        answer.from_cache = True
        return True

    def _cache_key(self, backend, version, conversation) -> str:
        return self.cache.key(backend.provider, backend.model, version, conversation, self.seed)

    def _limiter(self, backend) -> RateLimiter:
        key = (backend.provider, backend.model)
        if key not in self.limiters:
            self.limiters[key] = RateLimiter(
                self.limits.requests_per_minute,
                self.limits.tokens_per_minute,
                clock=self.clock,
                sleep=self.sleep,
            )
        return self.limiters[key]

    def _block(self, backend, why: str, answer: Answer) -> None:
        """Do not use this provider again in this run."""
        why = self._clean(why)
        self.blocked[id(backend)] = why
        answer.problems.append(f"{_name(backend)} not used: {why}")

    def _clean(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text

    def _log(self, call: dict, attempt: int, status: str, *, error: str = "", **numbers) -> None:
        if self.log is None:
            return
        backend = call["backend"]
        self.log.add(
            LLMCall(
                run_id=self.run_id,
                purpose=call["purpose"],
                provider=backend.provider,
                model=backend.model,
                prompt_version=call["version"],
                attempt=attempt,
                input_tokens=numbers.get("input_tokens"),
                output_tokens=numbers.get("output_tokens"),
                seconds=None if numbers.get("seconds") is None else round(numbers["seconds"], 2),
                status=status,
                error=self._clean(error),
            )
        )


def _wait_after(error: RateLimited, waits: int) -> float:
    if error.retry_after is not None:
        return error.retry_after
    return GROWING_WAITS[min(waits, len(GROWING_WAITS) - 1)]


def _name(backend) -> str:
    return f"{backend.provider} ({backend.model})"
