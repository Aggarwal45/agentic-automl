"""Phase 12: the LLM for the final benchmark. One fixed model and never a fallback.

In the app, a failed LLM call means: try the fallback, else use the default plan (the
app must always finish). In the benchmark that would mix "the LLM did not help" with
"the LLM was not reachable". So StrictBackend turns provider problems into exceptions
that are NOT LLMErrors: LLMClient does not catch them, and they leave the run at once.

- a daily limit (HTTP 429, per day)          -> DailyLimitReached: stop, continue tomorrow
- a minute limit (HTTP 429)                  -> wait and send again, a few times
- any other provider problem (timeout, 5xx,  -> LLMUnavailable: this run is thrown away
  key rejected, a request it refuses)           and tried again later
- invalid JSON refused by the server         -> stays a normal invalid answer (the LLM's
                                                 own quality, which the benchmark measures)

Gemini's free daily limits start again at midnight Pacific time.
"""

import time
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from automl_agent.agent.llm_base import BadRequest, LLMError, Message, RateLimited, Reply
from automl_agent.services.db import LLM_CALLS_TABLE, SENT_STATUSES, CallLog, LLMCall, connect

PACIFIC = ZoneInfo("America/Los_Angeles")
MINUTE_LIMIT_TRIES = 4  # sends in total when the server says "too many this minute"
MINUTE_WAIT_SECONDS = 60.0  # when the server does not say how long to wait


class DailyLimitReached(Exception):  # noqa: N818 (a stop signal, named for what happened)
    """The LLM's daily limit is used up. The benchmark stops until `continue_after`."""

    def __init__(self, detail: str, continue_after: datetime):
        self.continue_after = continue_after
        super().__init__(
            f"The LLM's daily limit is used up ({detail[:200]}). Continue after "
            f"{when_text(continue_after)}: run the same command again then."
        )


class LLMUnavailable(Exception):  # noqa: N818
    """The LLM could not be reached or refused the request. The run must not be kept."""


def next_reset(now: datetime) -> datetime:
    """The next midnight in Pacific time, as a UTC time."""
    local = now.astimezone(PACIFIC)
    midnight = datetime(local.year, local.month, local.day, tzinfo=PACIFIC) + timedelta(days=1)
    return midnight.astimezone(UTC)


def day_start(now: datetime) -> datetime:
    """The last midnight in Pacific time (the start of today's free limit), as UTC."""
    local = now.astimezone(PACIFIC)
    return datetime(local.year, local.month, local.day, tzinfo=PACIFIC).astimezone(UTC)


def when_text(moment: datetime) -> str:
    """For example: 2026-12-14 08:00 UTC (13:30 on this computer)."""
    local = moment.astimezone()
    return f"{moment.astimezone(UTC):%Y-%m-%d %H:%M} UTC ({local:%Y-%m-%d %H:%M} on this computer)"


def utc_now() -> datetime:
    return datetime.now(UTC)


class StrictBackend:
    """Wraps one real backend. Same provider and model; no problem is hidden."""

    def __init__(
        self,
        backend,
        *,
        now: Callable[[], datetime] = utc_now,
        sleep: Callable[[float], None] = time.sleep,
        log: CallLog | None = None,
    ):
        """log: the minute-limit refusals this class waits out itself are logged here,
        so "LLM calls today" also counts them (LLMClient never sees them)."""
        self.backend = backend
        self.provider = backend.provider
        self.model = backend.model
        self.now = now
        self.sleep = sleep
        self.log = log

    def complete(self, messages: list[Message], *, max_tokens: int) -> Reply:
        for attempt in range(1, MINUTE_LIMIT_TRIES + 1):
            try:
                return self.backend.complete(messages, max_tokens=max_tokens)
            except RateLimited as error:
                if error.daily:
                    raise DailyLimitReached(str(error), next_reset(self.now())) from None
                self._log_refused(attempt, str(error))
                if attempt == MINUTE_LIMIT_TRIES:
                    raise LLMUnavailable(f"the minute limit did not clear: {error}") from None
                self.sleep(error.retry_after or MINUTE_WAIT_SECONDS)
            except BadRequest as error:
                if error.invalid_json:
                    raise  # the LLM's own answer: LLMClient counts it as an invalid answer
                raise LLMUnavailable(f"the request was refused: {error}") from None
            except LLMError as error:
                raise LLMUnavailable(str(error)) from None
        raise AssertionError("not reached")

    def _log_refused(self, attempt: int, error: str) -> None:
        if self.log is None:
            return
        self.log.add(
            LLMCall(
                run_id="benchmark-wait",
                purpose="minute_limit",
                provider=self.provider,
                model=self.model,
                prompt_version="-",
                attempt=attempt,
                input_tokens=None,
                output_tokens=None,
                seconds=None,
                status="rate_limited",
                error=error,
            )
        )


def calls_today(database: str | Path, provider: str, model: str, now: datetime) -> int:
    """Calls really sent to this model since midnight Pacific time (its free day)."""
    path = Path(database)
    if not path.is_file():
        return 0
    since = day_start(now).isoformat(timespec="seconds")
    marks = ", ".join("?" for _ in SENT_STATUSES)
    query = (
        "SELECT COUNT(*) FROM llm_calls WHERE time >= ? AND provider = ? AND model = ? "
        f"AND status IN ({marks})"
    )
    with closing(connect(path)) as connection:
        connection.execute(LLM_CALLS_TABLE)
        return connection.execute(query, [since, provider, model, *SENT_STATUSES]).fetchone()[0]
