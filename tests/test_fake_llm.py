"""The fake LLM must behave predictably: every other LLM test depends on it."""

import pytest

from automl_agent.agent.fake_llm import FakeBackend, FakeClock, rate_limit, unavailable
from automl_agent.agent.llm_base import RateLimited, Unavailable

MESSAGES = [{"role": "user", "content": "hello"}]


def test_replies_come_in_order_and_requests_are_recorded():
    fake = FakeBackend(["first", "second"])
    assert fake.complete(MESSAGES, max_tokens=10).text == "first"
    assert fake.complete([{"role": "user", "content": "again"}], max_tokens=10).text == "second"
    assert [r[0]["content"] for r in fake.requests] == ["hello", "again"]
    assert "again" in fake.prompts()


def test_scripted_errors_are_raised():
    fake = FakeBackend([rate_limit(daily=True, retry_after=5), unavailable()])
    with pytest.raises(RateLimited) as error:
        fake.complete(MESSAGES, max_tokens=10)
    assert error.value.daily and error.value.retry_after == 5
    with pytest.raises(Unavailable):
        fake.complete(MESSAGES, max_tokens=10)


def test_a_reply_can_depend_on_the_messages():
    fake = FakeBackend([lambda messages: messages[-1]["content"].upper()])
    assert fake.complete(MESSAGES, max_tokens=10).text == "HELLO"


def test_running_out_of_replies_fails_loudly():
    with pytest.raises(AssertionError, match="no scripted reply"):
        FakeBackend([]).complete(MESSAGES, max_tokens=10)


def test_recorded_requests_are_copies():
    fake = FakeBackend(["ok"])
    messages = [{"role": "user", "content": "before"}]
    fake.complete(messages, max_tokens=10)
    messages[0]["content"] = "after"
    assert fake.requests[0][0]["content"] == "before"


def test_fake_clock_moves_only_when_sleeping():
    clock = FakeClock()
    start = clock()
    clock.sleep(2.5)
    assert clock() == start + 2.5
    assert clock.sleeps == [2.5]
