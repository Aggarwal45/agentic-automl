"""Stay inside the free plans: limits per minute, and hard limits per run.

Groq's free plan allows 8,000 tokens a minute, and from 14 December 2026 about 10
requests a minute. Both are counted here before a call is sent. A daily limit is
not counted here: the server says when it is used up (HTTP 429), and the client then
switches to the fallback at once.
"""

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from automl_agent.agent.llm_base import Message

WINDOW_SECONDS = 60.0
CHARS_PER_TOKEN = 3  # real text is closer to 4; 3 keeps us on the safe side
TOKENS_PER_MESSAGE = 4  # role and separators


def estimate_tokens(text: str) -> int:
    """A rough token count without a tokenizer package."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_messages(messages: list[Message]) -> int:
    return sum(estimate_tokens(m["content"]) + TOKENS_PER_MESSAGE for m in messages)


class RateLimiter:
    """A sliding window of the last 60 seconds, for one provider and model.

    Every call reserves its tokens first (estimated input + the output limit). After the
    call, `settle` replaces the reservation with the real number from the server.
    """

    def __init__(
        self,
        requests_per_minute: int,
        tokens_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.clock = clock
        self.sleep = sleep
        self.calls: deque[list[float]] = deque()  # [time, tokens]

    def wait_for(self, tokens: int) -> list[float]:
        """Wait until a call with `tokens` fits in the window, then reserve it."""
        while True:
            now = self.clock()
            while self.calls and self.calls[0][0] <= now - WINDOW_SECONDS:
                self.calls.popleft()
            used = sum(tokens_used for _, tokens_used in self.calls)
            fits = len(self.calls) < self.requests_per_minute
            fits = fits and (used + tokens <= self.tokens_per_minute or not self.calls)
            if fits:
                entry = [now, float(tokens)]
                self.calls.append(entry)
                return entry
            self.sleep(max(self.calls[0][0] + WINDOW_SECONDS - now, 0.01))

    def settle(self, entry: list[float], tokens: int) -> None:
        entry[1] = float(tokens)


@dataclass
class RunBudget:
    """Hard limits for one run, from LLM_MAX_CALLS_PER_RUN and LLM_MAX_TOKENS_PER_RUN."""

    max_calls: int
    max_tokens: int
    calls: int = 0
    tokens: int = 0

    def problem(self, reserved_tokens: int) -> str | None:
        """Why the next call may not be sent, or None if it may."""
        if self.calls >= self.max_calls:
            return f"the limit of {self.max_calls} LLM calls per run (LLM_MAX_CALLS_PER_RUN)"
        if self.tokens + reserved_tokens > self.max_tokens:
            return (
                f"the limit of {self.max_tokens} LLM tokens per run (LLM_MAX_TOKENS_PER_RUN): "
                f"{self.tokens} used, the next call may need {reserved_tokens}"
            )
        return None

    def calls_left(self) -> int:
        return max(self.max_calls - self.calls, 0)

    def add_call(self) -> None:
        self.calls += 1

    def add_tokens(self, tokens: int) -> None:
        self.tokens += tokens
