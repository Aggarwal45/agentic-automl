"""Helpers for the Phase 9 tests: fake LLM clients for the worker's child process.

The worker starts each run part in a new "spawn" process, so a monkeypatch in the test
does not reach it. Instead the test gives the worker one of these factories: the child
imports it by name (tests.run_helpers.fake_client). No network, no key, no .env.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.agent.fake_llm import FakeBackend, FakeClock
from automl_agent.agent.llm_client import LLMClient
from automl_agent.config import Settings
from automl_agent.services.db import CallLog

# The LLM is unsure: 'renewed' or 'y'. The test chooses 'y'.
UNSURE_TASK = {
    "supported": True,
    "problem_type": "binary",
    "target": "renewed",
    "positive_label": None,
    "metric": "roc_auc",
    "split": "stratified",
    "split_column": None,
    "confidence": 0.6,
    "reason": "The goal could mean renewing or leaving.",
    "alternatives": ["y"],
}
SURE_TASK = UNSURE_TASK | {"target": "y", "confidence": 0.9, "alternatives": []}
STOP = {"diagnosis": "Nothing clear is left to try.", "action": "stop"}
SUMMARY = {"text": "The agent kept the best plan, and the winner was checked once on test rows."}
SLOW_SECONDS = 20.0
MARKER = "still_running.txt"  # written by the slow fake only if its process was NOT stopped


def settings_for(folder: Path, **changes) -> Settings:
    """Settings that never read .env, with everything inside the test folder."""
    values = {
        "database_path": folder / "automl.db",
        "artifacts_dir": folder / "artifacts",
        "agent_max_llm_rounds": 1,
    }
    return Settings(_env_file=None, **(values | changes))


def reply(messages, task: dict = UNSURE_TASK) -> str:
    text = messages[1]["content"]
    if text.startswith("Task: work out"):
        return json.dumps(task)
    if text.startswith("Task: write the cleaning plan"):
        start = text.index("<default_plan>") + len("<default_plan>")
        return text[start : text.index("</default_plan>")]  # keep the default plan
    if text.startswith("Task: review the results"):
        return json.dumps(STOP)
    return json.dumps(SUMMARY)


def _client(settings: Settings, run_id: str, backend: FakeBackend) -> LLMClient:
    clock = FakeClock()  # the rate limiter never really waits
    return LLMClient(
        [backend],
        run_id=run_id,
        log=CallLog(settings.database_path),
        clock=clock,
        sleep=clock.sleep,
    )


def fake_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool) -> LLMClient:
    return _client(settings, run_id, FakeBackend([reply] * 20))


def sure_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool) -> LLMClient:
    """The LLM is sure: target y, no alternatives."""
    return _client(settings, run_id, FakeBackend([lambda m: reply(m, SURE_TASK)] * 20))


def slow_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool) -> LLMClient:
    """Answers only after SLOW_SECONDS, then writes MARKER. If the worker stopped the
    process in time, MARKER never appears."""

    def slow(messages) -> str:
        time.sleep(SLOW_SECONDS)
        (Path(settings.artifacts_dir) / MARKER).write_text("the process was not stopped")
        return reply(messages)

    return _client(settings, run_id, FakeBackend([slow] * 5))


def churn_csv(folder: Path, n: int = 300) -> Path:
    """Customers who leave (y) or renew. score_after is known only afterwards: alone it
    predicts y almost perfectly, so the leakage check asks about it."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(scale=0.7, size=n) > 0, "yes", "no")
    frame = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "x": x.round(4),
            "city": rng.choice(["Pune", "Goa", "Delhi"], n),
            "renewed": rng.choice(["yes", "no"], n),
            "score_after": (y == "yes") * 10 + rng.uniform(size=n).round(4),
            "y": y,
        }
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "churn.csv"
    frame.to_csv(path, index=False)
    return path


def offline_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool) -> LLMClient:
    """No LLM at all (like LLM_PROVIDER=none): built-in rules and the default plan."""
    return LLMClient([], run_id=run_id, log=CallLog(settings.database_path))


def capped_sure_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool) -> LLMClient:
    """sure_client with the public demo's daily limit of LLM calls (Phase 11)."""
    from automl_agent.services.demo import with_daily_cap

    client = sure_client(settings, run_id=run_id, seed=seed, use_cache=use_cache)
    return with_daily_cap(client, settings, run_id)
