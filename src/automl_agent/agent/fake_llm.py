"""A fake LLM for tests. It never touches the network and needs no key.

    fake = FakeBackend(['not json', '{"supported": false, ...}'])
    fake = FakeBackend([rate_limit(daily=True)])

Each call takes the next scripted item: a text is returned as the answer, an
exception is raised. Every request is recorded in `fake.requests`, so tests can
check exactly what the LLM was shown.
"""

from collections.abc import Callable

from automl_agent.agent.llm_base import (
    BadRequest,
    LLMError,
    Message,
    RateLimited,
    Reply,
    Unavailable,
)

Script = str | LLMError | Callable[[list[Message]], str]


class FakeBackend:
    def __init__(
        self,
        replies: list[Script],
        *,
        provider: str = "fake",
        model: str = "fake-model",
        output_tokens: int = 50,
    ):
        self.provider = provider
        self.model = model
        self.replies = list(replies)
        self.output_tokens = output_tokens
        self.requests: list[list[Message]] = []

    def complete(self, messages: list[Message], *, max_tokens: int) -> Reply:
        self.requests.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError(f"FakeBackend {self.provider}: no scripted reply left")
        item = self.replies.pop(0)
        if isinstance(item, LLMError):
            raise item
        text = item(messages) if callable(item) else item
        words = sum(len(m["content"]) for m in messages) // 4
        return Reply(text=text, input_tokens=words, output_tokens=self.output_tokens)

    def prompts(self) -> list[str]:
        """All text sent to this fake, joined, for "never contains" checks."""
        return "\n".join(m["content"] for request in self.requests for m in request)


def rate_limit(*, daily: bool = False, retry_after: float | None = None) -> RateLimited:
    kind = "requests per day (RPD)" if daily else "tokens per minute (TPM)"
    return RateLimited(f"Rate limit reached on {kind}", retry_after=retry_after, daily=daily)


def unavailable(message: str = "server error 503") -> Unavailable:
    return Unavailable(message)


def bad_json_rejected() -> BadRequest:
    return BadRequest("Failed to generate JSON (json_validate_failed)", invalid_json=True)


class FakeClock:
    """A clock that moves only when someone sleeps, so tests never really wait."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
