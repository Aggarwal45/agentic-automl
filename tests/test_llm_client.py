"""The LLM client: retries, fallback, rate limits, run limits, cache and the call log.

Every test uses FakeBackend and FakeClock: no network, no key, no real waiting.
"""

import sqlite3

import pytest
from pydantic import BaseModel, Field

from automl_agent.agent.fake_llm import (
    FakeBackend,
    FakeClock,
    bad_json_rejected,
    rate_limit,
    unavailable,
)
from automl_agent.agent.limits import RateLimiter, RunBudget, estimate_tokens
from automl_agent.agent.llm_base import InvalidAnswer
from automl_agent.agent.llm_client import (
    MAX_ATTEMPTS,
    AnswerCache,
    Limits,
    LLMClient,
    extract_json,
    parse_json,
)
from automl_agent.services.db import CallLog, read_calls

GOOD = '{"answer": 7}'
MESSAGES = [
    {"role": "system", "content": "Return only JSON."},
    {"role": "user", "content": "What is 3 + 4?"},
]
SECRET = "sk-test-SECRET-123456"


class Small(BaseModel):
    answer: int = Field(ge=0)


def check(text: str) -> Small:
    return parse_json(text, Small)


def make_client(*backends, tmp_path=None, clock=None, cache=None, **limits) -> LLMClient:
    clock = clock or FakeClock()
    return LLMClient(
        list(backends),
        Limits(**limits),
        run_id="run-1",
        seed=42,
        log=CallLog(tmp_path / "calls.db") if tmp_path else None,
        cache=cache,
        clock=clock,
        sleep=clock.sleep,
        secrets=[SECRET],
    )


# ---------- answers and retries ----------


def test_a_valid_answer_is_returned():
    fake = FakeBackend([GOOD], provider="gemini", model="g-1")
    answer = make_client(fake).ask("test", "1", MESSAGES, check)
    assert answer.value == Small(answer=7)
    assert (answer.provider, answer.model, answer.attempts) == ("gemini", "g-1", 1)


def test_invalid_json_then_valid_json_the_retry_works():
    fake = FakeBackend(["this is not json", GOOD])
    answer = make_client(fake).ask("test", "1", MESSAGES, check)
    assert answer.value == Small(answer=7)
    assert answer.attempts == 2
    retry = fake.requests[1]
    assert retry[:2] == MESSAGES  # the original question is kept
    assert retry[2] == {"role": "assistant", "content": "this is not json"}
    assert "not valid" in retry[3]["content"]
    assert "no JSON object" in retry[3]["content"]


def test_the_exact_validation_error_is_sent_back():
    fake = FakeBackend(['{"answer": -1}', GOOD])
    make_client(fake).ask("test", "1", MESSAGES, check)
    feedback = fake.requests[1][-1]["content"]
    assert "answer: Input should be greater than or equal to 0" in feedback


def test_three_bad_answers_give_no_value_so_the_default_is_used():
    fake = FakeBackend(["bad", "{}", '{"answer": "x"}', GOOD])
    answer = make_client(fake).ask("test", "1", MESSAGES, check)
    assert answer.value is None
    assert answer.attempts == MAX_ATTEMPTS == 3
    assert len(fake.requests) == 3  # at most 2 retries
    assert any("not valid" in p for p in answer.problems)


def test_invalid_answers_do_not_switch_to_the_fallback():
    main = FakeBackend(["bad", "bad", "bad"])
    backup = FakeBackend([GOOD])
    answer = make_client(main, backup).ask("test", "1", MESSAGES, check)
    assert answer.value is None
    assert backup.requests == []


def test_json_rejected_by_the_provider_counts_as_an_invalid_answer():
    fake = FakeBackend([bad_json_rejected(), GOOD])
    answer = make_client(fake).ask("test", "1", MESSAGES, check)
    assert answer.value == Small(answer=7)
    assert answer.attempts == 2


def test_a_cut_off_answer_is_invalid():
    fake = FakeBackend([GOOD, GOOD])
    real = fake.complete

    def first_cut_off(messages, *, max_tokens):
        reply = real(messages, max_tokens=max_tokens)
        if len(fake.requests) == 1:
            reply.finish_reason = "length"
        return reply

    fake.complete = first_cut_off
    answer = make_client(fake).ask("test", "1", MESSAGES, check)
    assert answer.attempts == 2
    assert "cut off" in fake.requests[1][-1]["content"]


# ---------- JSON extraction ----------


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        f"```json\n{GOOD}\n```",
        f"<think>maybe {{'answer': 1}}</think>\n{GOOD}",
        f"Here it is: {GOOD} Thanks.",
    ],
)
def test_json_is_found_inside_fences_and_after_thinking(text):
    assert parse_json(text, Small) == Small(answer=7)


def test_no_json_gives_a_clear_error():
    with pytest.raises(InvalidAnswer, match="no JSON object"):
        extract_json("sorry, I cannot")


# ---------- rate limits and fallback ----------


def test_a_daily_limit_switches_to_the_fallback_at_once():
    clock = FakeClock()
    main = FakeBackend([rate_limit(daily=True, retry_after=30)], provider="gemini")
    backup = FakeBackend([GOOD], provider="groq")
    answer = make_client(main, backup, clock=clock).ask("test", "1", MESSAGES, check)
    assert answer.value == Small(answer=7)
    assert answer.provider == "groq"
    assert clock.sleeps == []  # no waiting for a daily limit


def test_a_429_switches_to_the_fallback_when_waiting_is_too_long():
    clock = FakeClock()
    main = FakeBackend([rate_limit(retry_after=600)], provider="gemini")
    backup = FakeBackend([GOOD], provider="groq")
    answer = make_client(main, backup, clock=clock, max_wait_seconds=60).ask(
        "test", "1", MESSAGES, check
    )
    assert answer.provider == "groq"
    assert clock.sleeps == []


def test_a_short_429_waits_and_tries_the_same_provider_again():
    clock = FakeClock()
    main = FakeBackend([rate_limit(retry_after=7), GOOD], provider="gemini")
    backup = FakeBackend([], provider="groq")
    answer = make_client(main, backup, clock=clock).ask("test", "1", MESSAGES, check)
    assert answer.provider == "gemini"
    assert 7 in clock.sleeps


def test_a_429_without_retry_after_uses_growing_waits_then_switches():
    clock = FakeClock()
    main = FakeBackend([rate_limit(), rate_limit(), rate_limit()], provider="gemini")
    backup = FakeBackend([GOOD], provider="groq")
    answer = make_client(main, backup, clock=clock).ask("test", "1", MESSAGES, check)
    assert answer.provider == "groq"
    assert clock.sleeps[:2] == [5, 15]


def test_a_daily_limit_is_remembered_for_the_rest_of_the_run():
    main = FakeBackend([rate_limit(daily=True)], provider="gemini")
    backup = FakeBackend([GOOD, GOOD], provider="groq")
    client = make_client(main, backup)
    client.ask("first", "1", MESSAGES, check)
    client.ask("second", "1", MESSAGES, check)
    assert len(main.requests) == 1
    assert len(backup.requests) == 2


def test_an_unavailable_provider_switches_to_the_fallback():
    main = FakeBackend([unavailable()], provider="gemini")
    backup = FakeBackend([GOOD], provider="groq")
    assert make_client(main, backup).ask("test", "1", MESSAGES, check).provider == "groq"


def test_both_providers_down_gives_the_default():
    main = FakeBackend([unavailable()], provider="gemini")
    backup = FakeBackend([rate_limit(daily=True)], provider="groq")
    answer = make_client(main, backup).ask("test", "1", MESSAGES, check)
    assert answer.value is None
    assert len(answer.problems) == 2


def test_no_provider_gives_the_default_without_any_call(tmp_path):
    answer = make_client(tmp_path=tmp_path).ask("test", "1", MESSAGES, check)
    assert answer.value is None
    assert answer.attempts == 0
    assert "no LLM is configured" in answer.problems[0]
    assert not (tmp_path / "calls.db").exists()


# ---------- limits per minute ----------


def test_requests_per_minute_make_the_next_call_wait():
    clock = FakeClock()
    limiter = RateLimiter(
        requests_per_minute=2, tokens_per_minute=100_000, clock=clock, sleep=clock.sleep
    )
    for _ in range(3):
        limiter.wait_for(10)
    assert sum(clock.sleeps) == pytest.approx(60)


def test_tokens_per_minute_make_the_next_call_wait():
    clock = FakeClock()
    limiter = RateLimiter(
        requests_per_minute=100, tokens_per_minute=7500, clock=clock, sleep=clock.sleep
    )
    limiter.wait_for(4000)
    assert clock.sleeps == []
    limiter.wait_for(4000)  # 8000 > 7500: wait for the first to expire
    assert sum(clock.sleeps) == pytest.approx(60)


def test_real_usage_replaces_the_reservation():
    clock = FakeClock()
    limiter = RateLimiter(
        requests_per_minute=100, tokens_per_minute=7500, clock=clock, sleep=clock.sleep
    )
    entry = limiter.wait_for(7000)
    limiter.settle(entry, 500)  # the call really used only 500 tokens
    limiter.wait_for(6000)
    assert clock.sleeps == []


def test_the_client_respects_tokens_per_minute():
    clock = FakeClock()
    fake = FakeBackend([GOOD, GOOD], output_tokens=1500)  # the real usage is large
    client = make_client(
        fake, clock=clock, tokens_per_minute=2200, max_output_tokens=2000, max_input_tokens=100
    )
    client.ask("a", "1", MESSAGES, check)
    client.ask("b", "1", MESSAGES, check)
    assert sum(clock.sleeps) > 0


def test_token_estimate_is_on_the_safe_side():
    assert estimate_tokens("abc" * 100) == 100
    assert estimate_tokens("") == 0


# ---------- hard limits per run ----------


def test_the_call_limit_per_run_stops_further_calls():
    fake = FakeBackend([GOOD, GOOD, GOOD])
    client = make_client(fake, max_calls_per_run=2)
    client.ask("a", "1", MESSAGES, check)
    client.ask("b", "1", MESSAGES, check)
    answer = client.ask("c", "1", MESSAGES, check)
    assert answer.value is None
    assert len(fake.requests) == 2
    assert any("LLM_MAX_CALLS_PER_RUN" in p for p in answer.problems)


def test_the_token_limit_per_run_stops_further_calls():
    fake = FakeBackend([GOOD, GOOD])
    client = make_client(fake, max_tokens_per_run=2050, max_output_tokens=2000)
    assert client.ask("a", "1", MESSAGES, check).value is not None
    answer = client.ask("b", "1", MESSAGES, check)
    assert answer.value is None
    assert any("LLM_MAX_TOKENS_PER_RUN" in p for p in answer.problems)


def test_run_budget_counts_calls_and_tokens():
    budget = RunBudget(max_calls=2, max_tokens=100)
    assert budget.problem(50) is None
    budget.add_call()
    budget.add_tokens(60)
    assert "LLM_MAX_TOKENS_PER_RUN" in budget.problem(50)
    budget.add_call()
    assert "LLM_MAX_CALLS_PER_RUN" in budget.problem(1)


# ---------- call log ----------


def test_every_call_is_logged_with_tokens_time_and_status(tmp_path):
    clock = FakeClock()
    main = FakeBackend([rate_limit(daily=True)], provider="gemini", model="g-1")
    backup = FakeBackend(["bad", GOOD], provider="groq", model="q-1")
    make_client(main, backup, tmp_path=tmp_path, clock=clock).ask(
        "understand_task", "3", MESSAGES, check
    )
    rows = read_calls(tmp_path / "calls.db")
    assert [r["status"] for r in rows] == ["daily_limit", "invalid", "ok"]
    assert [r["provider"] for r in rows] == ["gemini", "groq", "groq"]
    assert all(r["run_id"] == "run-1" for r in rows)
    assert all(r["purpose"] == "understand_task" for r in rows)
    assert all(r["prompt_version"] == "3" for r in rows)
    assert rows[-1]["input_tokens"] > 0 and rows[-1]["output_tokens"] == 50
    assert rows[-1]["seconds"] is not None


def test_the_key_never_reaches_the_log_or_the_problems(tmp_path):
    main = FakeBackend([unavailable(f"bad key {SECRET} was sent")], provider="gemini")
    answer = make_client(main, tmp_path=tmp_path).ask("test", "1", MESSAGES, check)
    assert SECRET not in " ".join(answer.problems)
    with sqlite3.connect(tmp_path / "calls.db") as connection:
        dump = "\n".join(connection.iterdump())
    assert SECRET not in dump
    assert "bad key" in dump


def test_the_prompt_is_never_stored_in_the_log(tmp_path):
    make_client(FakeBackend([GOOD]), tmp_path=tmp_path).ask("test", "1", MESSAGES, check)
    with sqlite3.connect(tmp_path / "calls.db") as connection:
        dump = "\n".join(connection.iterdump())
    assert "What is 3 + 4?" not in dump


# ---------- cache ----------


def test_the_cache_returns_a_saved_answer_without_a_call(tmp_path):
    cache = AnswerCache(tmp_path / "cache")
    first = FakeBackend([GOOD])
    make_client(first, cache=cache).ask("test", "1", MESSAGES, check)
    second = FakeBackend([])
    answer = make_client(second, cache=cache).ask("test", "1", MESSAGES, check)
    assert answer.value == Small(answer=7)
    assert answer.from_cache
    assert second.requests == []


def test_invalid_answers_are_not_cached(tmp_path):
    cache = AnswerCache(tmp_path / "cache")
    make_client(FakeBackend(["bad", "bad", "bad"]), cache=cache).ask("t", "1", MESSAGES, check)
    assert list((tmp_path / "cache").glob("*.json")) == []


def test_cache_key_contains_provider_model_prompt_version_input_and_seed(tmp_path):
    cache = AnswerCache(tmp_path)
    base = cache.key("groq", "m", "1", MESSAGES, 42)
    assert base != cache.key("gemini", "m", "1", MESSAGES, 42)
    assert base != cache.key("groq", "m2", "1", MESSAGES, 42)
    assert base != cache.key("groq", "m", "2", MESSAGES, 42)
    assert base != cache.key("groq", "m", "1", MESSAGES[:1], 42)
    assert base != cache.key("groq", "m", "1", MESSAGES, 43)
    assert base == cache.key("groq", "m", "1", list(MESSAGES), 42)


def test_cache_hits_are_logged(tmp_path):
    cache = AnswerCache(tmp_path / "cache")
    make_client(FakeBackend([GOOD]), cache=cache).ask("test", "1", MESSAGES, check)
    make_client(FakeBackend([]), cache=cache, tmp_path=tmp_path).ask("test", "1", MESSAGES, check)
    assert [r["status"] for r in read_calls(tmp_path / "calls.db")] == ["cache"]


def test_a_minute_limit_is_not_remembered_for_the_next_question():
    main = FakeBackend([rate_limit(retry_after=600), GOOD], provider="gemini")
    backup = FakeBackend([GOOD], provider="groq")
    client = make_client(main, backup)
    assert client.ask("first", "1", MESSAGES, check).provider == "groq"
    assert client.ask("second", "1", MESSAGES, check).provider == "gemini"


def test_a_question_can_turn_the_cache_off(tmp_path):
    """Phase 7: reviews compare plans, so they never read or save a saved answer."""
    cache = AnswerCache(tmp_path / "cache")
    make_client(FakeBackend([GOOD]), cache=cache).ask("t", "1", MESSAGES, check)
    fresh = FakeBackend(['{"answer": 8}'])
    answer = make_client(fresh, cache=cache).ask("t", "1", MESSAGES, check, use_cache=False)
    assert answer.value == Small(answer=8) and not answer.from_cache
    assert len(fresh.requests) == 1
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1  # the new answer was not saved
    again = make_client(FakeBackend([]), cache=cache).ask("t", "1", MESSAGES, check)
    assert again.value == Small(answer=7)  # the cache is used as before when it is on


def test_a_question_can_allow_fewer_answers():
    fake = FakeBackend(["bad", "bad", GOOD])
    answer = make_client(fake).ask("t", "1", MESSAGES, check, max_attempts=2)
    assert answer.value is None and len(fake.requests) == 2
    assert "no valid answer after 2 tries" in answer.problems[-1]
