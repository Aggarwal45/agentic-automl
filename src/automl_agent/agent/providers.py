"""The real LLM backends: Gemini, Groq and (optional) Ollama, all through the openai package.

All three offer an OpenAI-compatible endpoint, so one class is enough. Model IDs and
keys come from .env (config.py). Ollama is never needed: it is only used when
LLM_PROVIDER or LLM_FALLBACK is "ollama".

JSON: we ask for {"type": "json_object"}, which Gemini, Groq and Ollama all accept,
put the schema in the prompt, and always validate the answer ourselves. If a model
rejects an option (response_format or reasoning_effort) with HTTP 400, the call is
sent once more without it, and the model keeps working without it.
"""

import json
import re
import time
from dataclasses import dataclass

import openai
from openai import OpenAI

from automl_agent.agent.limits import estimate_messages, estimate_tokens
from automl_agent.agent.llm_base import (
    BadRequest,
    LLMError,
    Message,
    RateLimited,
    Reply,
    Unavailable,
)
from automl_agent.agent.llm_client import AnswerCache, Limits, LLMClient, extract_json
from automl_agent.config import Settings
from automl_agent.services.db import CallLog, LLMCall

DAILY = re.compile(r"per ?day|\bRPD\b|\bTPD\b", re.IGNORECASE)
TRY_AGAIN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", re.IGNORECASE)
RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)
INVALID_JSON = re.compile(r"json_validate_failed|failed to generate json", re.IGNORECASE)
OPTIONAL = {
    "response_format": re.compile(r"response_format|json mode|json_object", re.IGNORECASE),
    "reasoning_effort": re.compile(r"reasoning", re.IGNORECASE),
}


class OpenAIBackend:
    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
        *,
        timeout: float,
        reasoning_effort: str | None = None,
        http_client=None,  # tests pass an httpx client with a mock transport (no network)
    ):
        self.provider = provider
        self.model = model
        self._key = api_key
        # max_retries=0: LLMClient decides about retries, waits and the fallback.
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )
        self.options: dict = {"response_format": {"type": "json_object"}}
        if reasoning_effort:
            self.options["reasoning_effort"] = reasoning_effort

    def complete(self, messages: list[Message], *, max_tokens: int) -> Reply:
        while True:
            try:
                response = self._client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max_tokens, **self.options
                )
            except openai.BadRequestError as error:
                text = self.clean(error_text(error))
                if INVALID_JSON.search(text):
                    raise BadRequest(text, invalid_json=True) from None
                option = _rejected_option(text, self.options)
                if option is None:
                    raise BadRequest(text) from None
                del self.options[option]  # this model does not support it: send without
                continue
            except openai.RateLimitError as error:
                raise rate_limited(error, self.clean(error_text(error))) from None
            except (openai.AuthenticationError, openai.PermissionDeniedError):
                raise Unavailable("the API key was rejected (check it in .env)") from None
            except openai.APIError as error:  # timeout, no connection, unknown model, 5xx
                raise Unavailable(self.clean(error_text(error))) from None
            return _reply(response, messages)

    def clean(self, text: str) -> str:
        """Error texts may repeat the request; make sure the key is never in them."""
        return text.replace(self._key, "***") if self._key else text


def error_text(error: openai.APIError) -> str:
    """The message and the body: Gemini puts the quota and the wait only in the body."""
    text = str(error)
    body = getattr(error, "body", None)
    if body is not None and not isinstance(body, str):
        text += " " + json.dumps(body, default=str)
    elif body:
        text += " " + body
    return text


def _rejected_option(text: str, options: dict) -> str | None:
    for option, pattern in OPTIONAL.items():
        if option in options and pattern.search(text):
            return option
    return None


def _reply(response, messages: list[Message]) -> Reply:
    if not response.choices:
        raise Unavailable("the provider sent an empty answer")
    choice = response.choices[0]
    text = choice.message.content or ""
    usage = response.usage
    return Reply(
        text=text,
        input_tokens=usage.prompt_tokens if usage else estimate_messages(messages),
        output_tokens=usage.completion_tokens if usage else estimate_tokens(text),
        finish_reason=choice.finish_reason or "stop",
    )


def rate_limited(error: openai.RateLimitError, text: str) -> RateLimited:
    """Daily or per minute, and how long to wait, from the headers or the error text."""
    headers = error.response.headers if error.response is not None else {}
    return RateLimited(
        text, retry_after=retry_seconds(headers.get("retry-after"), text), daily=is_daily(text)
    )


def is_daily(text: str) -> bool:
    """Groq: "requests per day (RPD)". Gemini: "...PerDayPerProjectPerModel..."."""
    return bool(DAILY.search(text))


def retry_seconds(header: str | None, text: str) -> float | None:
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    found = TRY_AGAIN.search(text)
    if found:
        hours, minutes, seconds = found.groups()
        return 3600 * int(hours or 0) + 60 * int(minutes or 0) + float(seconds)
    found = RETRY_DELAY.search(text)
    return float(found.group(1)) if found else None


# ---------- from settings ----------

PROVIDER_FIELDS = {
    "gemini": ("gemini_api_key", "gemini_model", "gemini_base_url"),
    "groq": ("groq_api_key", "groq_model", "groq_base_url"),
    "ollama": (None, "ollama_model", "ollama_base_url"),
}


def backend_for(
    settings: Settings, provider: str, model: str | None = None
) -> OpenAIBackend | None:
    """The backend of one provider, or None if its key or model is not set."""
    if provider not in PROVIDER_FIELDS:
        return None
    key_field, model_field, url_field = PROVIDER_FIELDS[provider]
    model = model or getattr(settings, model_field)
    secret = getattr(settings, key_field) if key_field else None
    if not model or (key_field and secret is None):
        return None
    key = secret.get_secret_value() if secret is not None else "ollama"  # Ollama needs no key
    effort = None if settings.llm_reasoning_effort == "off" else settings.llm_reasoning_effort
    return OpenAIBackend(
        provider,
        model,
        getattr(settings, url_field),
        key,
        timeout=settings.llm_timeout_seconds,
        reasoning_effort=effort,
    )


def chosen_providers(settings: Settings) -> list[str]:
    """LLM_PROVIDER, then LLM_FALLBACK; "none" and repeats removed."""
    chosen = [settings.llm_provider, settings.llm_fallback]
    return [p for i, p in enumerate(chosen) if p != "none" and p not in chosen[:i]]


def setup_problems(settings: Settings) -> list[str]:
    """Chosen providers that cannot be used, said without showing any key."""
    problems = []
    for provider in chosen_providers(settings):
        if backend_for(settings, provider) is None:
            key_field, model_field, _ = PROVIDER_FIELDS[provider]
            needs = " and ".join(f.upper() for f in (key_field, model_field) if f)
            problems.append(f"{provider} is chosen in .env but not usable: it needs {needs}")
    return problems


def secrets_of(settings: Settings) -> list[str]:
    keys = [settings.gemini_api_key, settings.groq_api_key]
    return [k.get_secret_value() for k in keys if k is not None]


def make_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool) -> LLMClient:
    """The client for one run. use_cache=False for benchmarks and evaluations."""
    backends = [backend_for(settings, p) for p in chosen_providers(settings)]
    cache = AnswerCache(settings.llm_cache_dir) if use_cache and settings.llm_cache else None
    return LLMClient(
        [b for b in backends if b is not None],
        Limits.from_settings(settings),
        run_id=run_id,
        seed=seed,
        log=CallLog(settings.database_path),
        cache=cache,
        secrets=secrets_of(settings),
    )


# ---------- check-llm ----------

CHECK_MESSAGES = [
    {"role": "system", "content": "You test a connection. Return only JSON."},
    {"role": "user", "content": 'Return exactly this JSON object: {"ok": true}'},
]
CHECK_RUN_ID = "check-llm"


@dataclass
class CheckResult:
    name: str
    model: str
    status: str  # ok, failed, skipped
    seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    detail: str = ""


def check_targets(settings: Settings) -> list[tuple[str, str, str | None]]:
    """(label, provider, model) for every model check-llm tries."""
    return [
        ("gemini", "gemini", settings.gemini_model),
        ("groq", "groq", settings.groq_model),
        ("groq, model 2 (Phase 8)", "groq", settings.groq_model_2),
        ("ollama (optional)", "ollama", settings.ollama_model),
    ]


def check_models(
    settings: Settings, backends: dict[str, object] | None = None
) -> list[CheckResult]:
    """One tiny request per configured model. `backends` lets tests use fakes by label."""
    log = CallLog(settings.database_path)
    results = []
    for label, provider, model in check_targets(settings):
        if provider == "ollama" and provider not in chosen_providers(settings):
            results.append(CheckResult(label, model or "-", "skipped", detail="not chosen in .env"))
            continue
        if backends is not None:
            backend = backends.get(label)
        else:
            backend = backend_for(settings, provider, model) if model else None
        if backend is None:
            results.append(CheckResult(label, model or "-", "skipped", detail="not configured"))
            continue
        results.append(check_one(label, backend, settings, log))
    return results


def check_one(label: str, backend, settings: Settings, log: CallLog) -> CheckResult:
    started = time.perf_counter()
    result = CheckResult(label, backend.model, "failed")
    status, error = "error", ""
    try:
        reply = backend.complete(CHECK_MESSAGES, max_tokens=settings.llm_max_output_tokens)
    except LLMError as failure:
        error = str(failure)
        status = "daily_limit" if getattr(failure, "daily", False) else "error"
        if isinstance(failure, RateLimited) and not failure.daily:
            status = "rate_limited"
    except Exception as failure:  # never show a traceback that might hold a key
        error = f"{type(failure).__name__}: {failure}"
    else:
        result.input_tokens, result.output_tokens = reply.input_tokens, reply.output_tokens
        if _is_ok_json(reply.text):
            result.status, status = "ok", "ok"
        else:
            error = f"answered, but not the JSON asked for: {reply.text[:80]!r}"
            status = "invalid"
    result.seconds = round(time.perf_counter() - started, 2)
    for secret in secrets_of(settings):
        error = error.replace(secret, "***")
    result.detail = error[:200] if error else "valid JSON"
    log.add(
        LLMCall(
            run_id=CHECK_RUN_ID,
            purpose="check",
            provider=backend.provider,
            model=backend.model,
            prompt_version="check-1",
            attempt=1,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            seconds=result.seconds,
            status=status,
            error=error,
        )
    )
    return result


def _is_ok_json(text: str) -> bool:
    try:
        return json.loads(extract_json(text)).get("ok") is True
    except (ValueError, AttributeError):
        return False
