"""`automl run <file> --query "<goal>"`, check-llm and llm-calls, with a fake LLM.

The real .env is never read, and no real LLM is called.
"""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from automl_agent import cli
from automl_agent.agent.fake_llm import FakeBackend
from automl_agent.agent.llm_client import LLMClient
from automl_agent.agent.providers import check_models
from automl_agent.config import Settings
from automl_agent.services.db import CallLog

SECRET = "AIza-test-SECRET-555"
TASK = {
    "supported": True,
    "problem_type": "binary",
    "target": "y",
    "positive_label": "left",
    "metric": "roc_auc",
    "split": "stratified",
    "split_column": None,
    "confidence": 0.9,
    "reason": "The goal asks who leaves.",
}
PLAN = {"models": ["linear"], "rationale": "a fast start"}


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path) -> Settings:
    """No .env file, and a database in the test folder."""
    values = Settings(_env_file=None, database_path=tmp_path / "calls.db")
    monkeypatch.setattr(cli, "get_settings", lambda: values)
    monkeypatch.setenv("COLUMNS", "300")
    return values


def answer_for(task: dict = TASK):
    """A fake LLM that answers each of the three tasks sensibly."""

    def reply(messages) -> str:
        text = messages[1]["content"]
        if text.startswith("Task: work out"):
            return json.dumps(task)
        if text.startswith("Task: write the cleaning plan"):
            start = text.index("<default_plan>") + len("<default_plan>")
            return text[start : text.index("</default_plan>")]  # keep the default plan
        return json.dumps(PLAN)

    return reply


@pytest.fixture
def fake(monkeypatch) -> FakeBackend:
    backend = FakeBackend([answer_for()] * 3)

    def make(settings, *, run_id, seed, use_cache):
        return LLMClient([backend], run_id=run_id, log=CallLog(settings.database_path))

    monkeypatch.setattr(cli, "make_client", make)
    return backend


def churn_csv(tmp_path, labels=("left", "stayed"), target="y") -> str:
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    frame = pd.DataFrame(
        {
            "x": x.round(4),
            "city": rng.choice(["Pune", "Goa"], 200),
            target: np.where(x + rng.normal(scale=0.8, size=200) > 0, *labels),
        }
    )
    path = tmp_path / "churn.csv"
    frame.to_csv(path, index=False)
    return str(path)


def invoke(*args: str, input: str | None = None):
    return CliRunner().invoke(cli.app, list(args), input=input)


def test_a_run_from_only_a_csv_and_a_goal(tmp_path, fake):
    out = tmp_path / "out"
    result = invoke(
        "run",
        churn_csv(tmp_path),
        "--query",
        "who will leave?",
        "--yes",
        "--trials",
        "1",
        "--out",
        str(out),
    )
    assert result.exit_code == 0, result.output
    for text in [
        "Understood task (decided by fake, fake-model)",
        "Positive class",
        "left",
        "Task: fake (fake-model)",
        "Cleaning plan: fake",
        "Pipeline plan: fake",
        "Test ROC AUC",
    ]:
        assert text in result.output
    assert len(fake.requests) == 3
    run_dir = next((out / "runs").iterdir())
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["query"] == (
        "who will leave?"
    )
    assert json.loads((run_dir / "pipeline_plan.json").read_text(encoding="utf-8"))["models"] == [
        "linear"
    ]
    report = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "How the plan was made" in report and "LLM: fake, fake-model" in report

    calls = invoke("llm-calls", "--run", run_dir.name)
    assert calls.exit_code == 0, calls.output
    for purpose in ["understand_task", "plan_cleaning", "plan_pipeline"]:
        assert purpose in calls.output
    assert "3 calls" in calls.output


def test_answering_no_trains_nothing_and_prints_the_command(tmp_path, fake):
    out = tmp_path / "out"
    csv = churn_csv(tmp_path)
    result = invoke("run", csv, "--query", "who will leave?", "--out", str(out), input="n\n")
    assert result.exit_code == 0, result.output
    assert "Train with these settings?" in result.output
    assert "Nothing was trained" in result.output
    assert (
        f'run {csv} --target y --query "who will leave?" --out {out} --problem-type binary '
        "--split stratified --metric roc_auc --positive-label left"
    ) in result.output
    assert not (out / "runs").exists()
    assert len(fake.requests) == 1  # no cleaning or pipeline call after "no"


def test_an_unsupported_goal_ends_with_code_3(tmp_path, monkeypatch):
    task = {"supported": False, "confidence": 0.9, "reason": "Segments need clustering."}
    backend = FakeBackend([answer_for(task)])
    monkeypatch.setattr(cli, "make_client", lambda *a, **k: LLMClient([backend]))
    out = tmp_path / "out"
    result = invoke(
        "run", churn_csv(tmp_path), "--query", "Group my customers into segments", "--out", str(out)
    )
    assert result.exit_code == 3, result.output
    assert "Segments need clustering." in result.output
    assert "not supported" in result.output
    assert not (out / "runs").exists()


def test_a_task_that_does_not_fit_the_options_is_an_error(tmp_path, fake):
    result = invoke(
        "run",
        churn_csv(tmp_path),
        "--query",
        "who leaves",
        "--problem-type",
        "regression",
        "--yes",
        "--out",
        str(tmp_path / "out"),
    )
    assert result.exit_code == 1
    assert "do not fit" in result.output
    assert "Traceback" not in result.output


def test_without_an_llm_the_rules_use_the_column_named_in_the_goal(tmp_path):
    out = tmp_path / "out"
    csv = churn_csv(tmp_path, labels=(1, 0), target="survived")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN), encoding="utf-8")
    result = invoke(
        "run",
        csv,
        "--query",
        "predict who survived",
        "--yes",
        "--trials",
        "1",
        "--plan",
        str(plan),
        "--out",
        str(out),
    )
    assert result.exit_code == 0, result.output
    assert "LLM_PROVIDER=none" in result.output
    assert "Understood task (decided by built-in rules" in result.output
    assert "Task: built-in default" in result.output
    assert not (tmp_path / "calls.db").exists()  # nothing was sent anywhere


def test_a_choice_needed_prints_a_command_that_keeps_task_and_cleaning(tmp_path):
    out = tmp_path / "out"
    csv = churn_csv(tmp_path)
    result = invoke("run", csv, "--query", "predict y", "--yes", "--out", str(out))
    assert result.exit_code == 2, result.output
    run_dir = next((out / "runs").iterdir())
    assert (
        f'--target y --query "predict y" --yes --cleaning-plan {run_dir / "cleaning_plan.json"}'
    ) in result.output
    assert "--positive-label left" in result.output


def test_target_without_goal_never_creates_an_llm_client(tmp_path, monkeypatch):
    def no_client(*args, **kwargs):
        raise AssertionError("no LLM client may be created without --query")

    monkeypatch.setattr(cli, "make_client", no_client)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN), encoding="utf-8")
    csv = churn_csv(tmp_path, labels=("yes", "no"))
    result = invoke(
        "run",
        csv,
        "--target",
        "y",
        "--plan",
        str(plan),
        "--trials",
        "1",
        "--out",
        str(tmp_path / "out"),
    )
    assert result.exit_code == 0, result.output


def test_neither_target_nor_goal_is_a_clear_error(tmp_path):
    result = invoke("run", churn_csv(tmp_path))
    assert result.exit_code == 1
    assert "--query" in result.output and "--target" in result.output


def test_check_llm_shows_ok_and_skipped_but_never_the_key(monkeypatch, tmp_path):
    values = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=SECRET,
        gemini_model="gemini-test",
        database_path=tmp_path / "calls.db",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: values)
    fakes = {"gemini": FakeBackend(['{"ok": true}'], provider="gemini", model="gemini-test")}
    monkeypatch.setattr(cli, "check_models", lambda s: check_models(s, backends=fakes))
    result = invoke("check-llm")
    assert result.exit_code == 0, result.output
    assert "gemini-test" in result.output and "ok" in result.output
    assert "skipped" in result.output
    assert SECRET not in result.output


def test_check_llm_with_nothing_configured_fails_without_a_traceback():
    result = invoke("check-llm")
    assert result.exit_code == 1
    assert "skipped" in result.output
    assert "Traceback" not in result.output


def test_llm_calls_with_an_empty_log():
    result = invoke("llm-calls")
    assert result.exit_code == 0
    assert "No LLM calls logged yet." in result.output


GEMINI_503 = (
    'Error code: 503 [{"error": {"code": 503, "message": "This model is currently experiencing '
    'high demand. Spikes in demand are usually temporary. Please try again later.", "status": '
    '"UNAVAILABLE"}}]'
)


def test_llm_calls_shows_errors_as_one_short_line(settings):
    from automl_agent.services.db import LLMCall

    CallLog(settings.database_path).add(
        LLMCall("r1", "check", "gemini", "g", "check-1", 1, None, None, 3.9, "error", GEMINI_503)
    )
    result = invoke("llm-calls")
    assert result.exit_code == 0, result.output
    assert "503 UNAVAILABLE: This model is currently experiencing hig..." in result.output
    assert "Spikes in demand" not in result.output


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (GEMINI_503, "503 UNAVAILABLE: This model is currently experiencing hig..."),
        ("Request timed out.", "Request timed out."),
        ("", ""),
        ("line one\nline two", "line one line two"),
        ("x" * 100, "x" * 57 + "..."),
    ],
)
def test_short_error(text, expected):
    assert cli.short_error(text) == expected
    assert len(cli.short_error(text)) <= cli.SHORT_ERROR_LENGTH
