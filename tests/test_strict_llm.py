"""Phase 12: the benchmark's LLM never falls back, and every provider problem is clear."""

from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from automl_agent.agent.fake_llm import FakeBackend, bad_json_rejected, rate_limit, unavailable
from automl_agent.agent.llm_base import BadRequest
from automl_agent.agent.llm_client import LLMClient
from automl_agent.benchmark.strict_llm import (
    PACIFIC,
    DailyLimitReached,
    LLMUnavailable,
    StrictBackend,
    calls_today,
    day_start,
    next_reset,
)
from automl_agent.services.db import CallLog, LLMCall, connect

MESSAGES = [{"role": "user", "content": "hi"}]
NOW = datetime(2026, 12, 13, 18, 0, tzinfo=UTC)  # 10:00 in Pacific time


def strict(replies, sleeps=None, log=None) -> StrictBackend:
    sleeps = sleeps if sleeps is not None else []
    return StrictBackend(FakeBackend(replies), now=lambda: NOW, sleep=sleeps.append, log=log)


def test_the_daily_limit_resets_at_midnight_pacific_time():
    reset = next_reset(NOW)
    assert reset.astimezone(PACIFIC).hour == 0
    assert reset.astimezone(PACIFIC).date() == datetime(2026, 12, 14).date()
    assert day_start(NOW) == reset - timedelta(days=1)


def test_a_daily_limit_stops_with_the_time_to_continue():
    backend = strict([rate_limit(daily=True)])
    with pytest.raises(DailyLimitReached) as stop:
        backend.complete(MESSAGES, max_tokens=100)
    assert stop.value.continue_after == next_reset(NOW)
    assert "Continue after 2026-12-14 08:00 UTC" in str(stop.value)


def test_a_minute_limit_is_waited_out_and_logged(tmp_path):
    sleeps = []
    database = tmp_path / "calls.db"
    backend = strict([rate_limit(retry_after=7), '{"ok": true}'], sleeps, CallLog(database))
    assert backend.complete(MESSAGES, max_tokens=100).text == '{"ok": true}'
    assert sleeps == [7]
    assert calls_today(database, "fake", "fake-model", datetime.now(UTC)) == 1


def test_a_minute_limit_that_does_not_clear_makes_the_llm_unavailable():
    backend = strict([rate_limit()] * 4)
    with pytest.raises(LLMUnavailable, match="minute limit did not clear"):
        backend.complete(MESSAGES, max_tokens=100)


@pytest.mark.parametrize(
    "error", [unavailable("timeout"), BadRequest("model not found"), unavailable("key rejected")]
)
def test_other_provider_problems_make_the_llm_unavailable(error):
    with pytest.raises(LLMUnavailable):
        strict([error]).complete(MESSAGES, max_tokens=100)


def test_invalid_json_stays_a_normal_invalid_answer():
    with pytest.raises(BadRequest):
        strict([bad_json_rejected()]).complete(MESSAGES, max_tokens=100)


def test_the_client_cannot_fall_back_to_another_llm_or_the_default():
    """A fallback backend is never asked: the problem leaves the client at once."""
    fallback = FakeBackend(['{"ok": true}'], provider="other")
    client = LLMClient([strict([rate_limit(daily=True)]), fallback])
    with pytest.raises(DailyLimitReached):
        client.ask("review_results", "v1", MESSAGES, lambda text: text)
    assert fallback.requests == []
    client = LLMClient([strict([unavailable()]), fallback])
    with pytest.raises(LLMUnavailable):
        client.ask("review_results", "v1", MESSAGES, lambda text: text)
    assert fallback.requests == []


def test_calls_today_counts_only_this_model_and_only_since_midnight_pacific(tmp_path):
    database = tmp_path / "calls.db"
    log = CallLog(database)

    def call(model: str, status: str = "ok") -> LLMCall:
        return LLMCall("run", "review_results", "gemini", model, "v1", 1, 10, 5, 0.5, status)

    for item in [call("m"), call("m", "invalid"), call("m", "budget"), call("other")]:
        log.add(item)
    now = datetime.now(UTC)
    assert calls_today(database, "gemini", "m", now) == 2  # "budget" was never sent
    with closing(connect(database)) as connection, connection:  # yesterday's call
        connection.execute("UPDATE llm_calls SET time = ? WHERE status = 'invalid'", ["2000-01-01"])
    assert calls_today(database, "gemini", "m", now) == 1
    assert calls_today(tmp_path / "none.db", "gemini", "m", now) == 0
