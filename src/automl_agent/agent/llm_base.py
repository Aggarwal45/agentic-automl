"""What every LLM backend has in common: the reply, the errors and the interface.

A backend sends one list of messages and returns one reply. It never retries and
never waits: llm_client.LLMClient decides what to do after an error.
"""

from dataclasses import dataclass
from typing import Protocol

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str = "stop"  # "length": the answer was cut off at max_tokens


class LLMError(Exception):
    """A call failed. The message never contains an API key."""


class RateLimited(LLMError):
    """HTTP 429. daily=True: the daily limit is used up, so waiting will not help."""

    def __init__(self, message: str, retry_after: float | None = None, daily: bool = False):
        super().__init__(message)
        self.retry_after = retry_after
        self.daily = daily


class Unavailable(LLMError):
    """Timeout, server error, no connection, unknown model or a rejected key."""


class BadRequest(LLMError):
    """HTTP 400. invalid_json=True: the provider itself rejected the model's JSON."""

    def __init__(self, message: str, invalid_json: bool = False):
        super().__init__(message)
        self.invalid_json = invalid_json


class InvalidAnswer(ValueError):
    """The answer is not valid. `errors` are sent back to the LLM, one per line."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class ChatBackend(Protocol):
    provider: str  # gemini, groq, ollama or fake
    model: str

    def complete(self, messages: list[Message], *, max_tokens: int) -> Reply: ...
