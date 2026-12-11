"""The real backend, tested with a mock HTTP transport: no network, no real key."""

import json

import httpx2 as httpx  # the HTTP package the openai package uses
import pytest

from automl_agent.agent.fake_llm import FakeBackend, unavailable
from automl_agent.agent.llm_base import BadRequest, RateLimited, Unavailable
from automl_agent.agent.providers import (
    OpenAIBackend,
    backend_for,
    check_models,
    chosen_providers,
    is_daily,
    make_client,
    retry_seconds,
    setup_problems,
)
from automl_agent.config import Settings
from automl_agent.services.db import read_calls

SECRET = "gsk-test-SECRET-987654"
MESSAGES = [{"role": "user", "content": "Return JSON"}]


def completion(content: str = '{"ok": true}', finish: str = "stop") -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }


def backend_with(*responses: httpx.Response, sent: list | None = None) -> OpenAIBackend:
    answers = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if sent is not None:
            sent.append(json.loads(request.content))
        return answers.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAIBackend(
        "groq",
        "test-model",
        "https://llm.invalid/v1",
        SECRET,
        timeout=5,
        reasoning_effort="low",
        http_client=client,
    )


def error(status: int, body, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json=body, headers=headers or {})


def test_reply_text_tokens_and_finish_reason():
    reply = backend_with(httpx.Response(200, json=completion(finish="length"))).complete(
        MESSAGES, max_tokens=50
    )
    assert reply.text == '{"ok": true}'
    assert (reply.input_tokens, reply.output_tokens) == (11, 3)
    assert reply.finish_reason == "length"


def test_json_mode_reasoning_and_max_tokens_are_sent():
    sent: list = []
    backend_with(httpx.Response(200, json=completion()), sent=sent).complete(
        MESSAGES, max_tokens=50
    )
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[0]["reasoning_effort"] == "low"
    assert sent[0]["max_tokens"] == 50
    assert sent[0]["model"] == "test-model"


def test_a_rejected_option_is_dropped_and_the_call_sent_again():
    sent: list = []
    rejected = error(400, {"error": {"message": "reasoning_effort is not supported by this model"}})
    backend = backend_with(rejected, httpx.Response(200, json=completion()), sent=sent)
    assert backend.complete(MESSAGES, max_tokens=50).text == '{"ok": true}'
    assert "reasoning_effort" not in sent[1]
    assert "reasoning_effort" not in backend.options  # remembered for the next calls
    assert sent[1]["response_format"] == {"type": "json_object"}


def test_json_rejected_by_groq_is_an_invalid_answer():
    body = {"error": {"message": "Failed to generate JSON", "code": "json_validate_failed"}}
    with pytest.raises(BadRequest) as caught:
        backend_with(error(400, body)).complete(MESSAGES, max_tokens=50)
    assert caught.value.invalid_json


def test_other_bad_requests_are_not_retried():
    body = {"error": {"message": "context too long"}}
    with pytest.raises(BadRequest) as caught:
        backend_with(error(400, body)).complete(MESSAGES, max_tokens=50)
    assert not caught.value.invalid_json


def test_groq_daily_limit_is_recognised():
    body = {
        "error": {
            "message": "Rate limit reached for model `m` on requests per day (RPD): Limit 100, "
            "Used 100, Requested 1. Please try again in 2m31.5s.",
            "code": "rate_limit_exceeded",
        }
    }
    with pytest.raises(RateLimited) as caught:
        backend_with(error(429, body, {"retry-after": "152"})).complete(MESSAGES, max_tokens=50)
    assert caught.value.daily
    assert caught.value.retry_after == 152


def test_groq_minute_limit_waits_the_time_given():
    body = {"error": {"message": "on tokens per minute (TPM): Please try again in 7.66s."}}
    with pytest.raises(RateLimited) as caught:
        backend_with(error(429, body)).complete(MESSAGES, max_tokens=50)
    assert not caught.value.daily
    assert caught.value.retry_after == pytest.approx(7.66)


@pytest.mark.parametrize(
    ("quota", "daily"),
    [
        ("GenerateRequestsPerDayPerProjectPerModel-FreeTier", True),
        ("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", False),
    ],
)
def test_gemini_limits_are_recognised(quota, daily):
    body = [
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"violations": [{"quotaId": quota}]},
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"},
                ],
            }
        }
    ]
    with pytest.raises(RateLimited) as caught:
        backend_with(error(429, body)).complete(MESSAGES, max_tokens=50)
    assert caught.value.daily is daily
    assert caught.value.retry_after == 41


def test_a_rejected_key_says_so_without_the_key():
    with pytest.raises(Unavailable, match="key was rejected") as caught:
        backend_with(error(401, {"error": {"message": f"bad key {SECRET}"}})).complete(
            MESSAGES, max_tokens=50
        )
    assert SECRET not in str(caught.value)


def test_a_key_inside_a_server_error_is_hidden():
    with pytest.raises(Unavailable) as caught:
        backend_with(error(500, {"error": {"message": f"sent {SECRET}"}})).complete(
            MESSAGES, max_tokens=50
        )
    assert SECRET not in str(caught.value)
    assert "***" in str(caught.value)


def test_retry_seconds_and_daily_words():
    assert retry_seconds("3", "") == 3
    assert retry_seconds(None, "Please try again in 1h2m3s") == 3723
    assert retry_seconds(None, "nothing here") is None
    assert is_daily("tokens per day (TPD)")
    assert not is_daily("tokens per minute (TPM)")


# ---------- from settings ----------


def settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_a_provider_needs_key_and_model():
    assert backend_for(settings(gemini_model="g"), "gemini") is None
    assert backend_for(settings(gemini_api_key=SECRET), "gemini") is None
    backend = backend_for(settings(gemini_api_key=SECRET, gemini_model="g"), "gemini")
    assert (backend.provider, backend.model) == ("gemini", "g")


def test_ollama_needs_no_key_and_is_never_contacted_when_built():
    backend = backend_for(settings(ollama_model="qwen3:8b"), "ollama")
    assert backend is not None and backend.model == "qwen3:8b"


def test_reasoning_effort_off_is_not_sent():
    backend = backend_for(
        settings(groq_api_key=SECRET, groq_model="m", llm_reasoning_effort="off"), "groq"
    )
    assert "reasoning_effort" not in backend.options


def test_provider_none_gives_a_client_without_backends(tmp_path):
    client = make_client(
        settings(database_path=tmp_path / "db.sqlite"), run_id="r", seed=1, use_cache=True
    )
    assert not client.enabled
    assert client.cache is None


def test_fallback_order_and_cache_only_when_asked(tmp_path):
    values = {
        "llm_provider": "gemini",
        "llm_fallback": "groq",
        "gemini_api_key": SECRET,
        "gemini_model": "g",
        "groq_api_key": "other-key",
        "groq_model": "q",
        "llm_cache": True,
        "llm_cache_dir": tmp_path / "cache",
    }
    client = make_client(settings(**values), run_id="r", seed=1, use_cache=True)
    assert [b.provider for b in client.backends] == ["gemini", "groq"]
    assert client.cache is not None
    assert make_client(settings(**values), run_id="r", seed=1, use_cache=False).cache is None


def test_chosen_providers_skip_none_and_repeats():
    assert chosen_providers(settings(llm_provider="groq", llm_fallback="groq")) == ["groq"]
    assert chosen_providers(settings()) == []


def test_setup_problems_name_the_setting_not_the_key():
    problems = setup_problems(settings(llm_provider="gemini", gemini_api_key=SECRET))
    assert problems == [
        "gemini is chosen in .env but not usable: it needs GEMINI_API_KEY and GEMINI_MODEL"
    ]
    assert SECRET not in problems[0]


# ---------- check-llm ----------


def test_check_models_reports_ok_failed_and_skipped(tmp_path):
    values = settings(
        gemini_api_key=SECRET,
        gemini_model="g",
        groq_api_key="other",
        groq_model="q",
        database_path=tmp_path / "db.sqlite",
    )
    fakes = {
        "gemini": FakeBackend(['{"ok": true}'], provider="gemini", model="g"),
        "groq": FakeBackend([unavailable(f"down, key {SECRET}")], provider="groq", model="q"),
    }
    results = {r.name: r for r in check_models(values, backends=fakes)}
    assert results["gemini"].status == "ok"
    assert results["groq"].status == "failed"
    assert SECRET not in results["groq"].detail
    assert results["groq, model 2 (Phase 8)"].status == "skipped"
    assert results["ollama (optional)"].status == "skipped"
    rows = read_calls(tmp_path / "db.sqlite")
    assert [r["status"] for r in rows] == ["ok", "error"]
    assert all(r["run_id"] == "check-llm" for r in rows)
    assert SECRET not in json.dumps(rows)


def test_check_models_sends_one_request_to_model_2(tmp_path):
    values = settings(
        groq_api_key="k", groq_model="q", groq_model_2="q2", database_path=tmp_path / "d"
    )
    second = FakeBackend(["not json"], provider="groq", model="q2")
    fakes = {"groq": FakeBackend(['{"ok": true}']), "groq, model 2 (Phase 8)": second}
    results = {r.name: r for r in check_models(values, backends=fakes)}
    assert len(second.requests) == 1
    assert results["groq, model 2 (Phase 8)"].status == "failed"
    assert "not the JSON" in results["groq, model 2 (Phase 8)"].detail
