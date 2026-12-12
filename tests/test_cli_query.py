"""`automl run <file> --query "<goal>"`, check-llm and llm-calls, with a fake LLM.

The real .env is never read, and no real LLM is called.
"""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from automl_agent import cli
from automl_agent.agent.fake_llm import FakeBackend, FakeClock
from automl_agent.agent.llm_client import LLMClient
from automl_agent.agent.providers import check_models
from automl_agent.config import Settings
from automl_agent.services.db import CallLog, read_calls, read_rounds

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
REVISE = {
    "diagnosis": "Only one model was tried.",
    "action": "revise",
    "changes": [
        {"change": "set_models", "models": ["linear", "lightgbm"], "reason": "try boosting too"}
    ],
}
STOP = {"diagnosis": "Nothing clear is left to try.", "action": "stop"}
SUMMARY = {"text": "The agent kept the best plan, and the winner was checked on the test rows."}


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path) -> Settings:
    """No .env file, and a database in the test folder."""
    values = Settings(_env_file=None, database_path=tmp_path / "calls.db")
    monkeypatch.setattr(cli, "get_settings", lambda: values)
    monkeypatch.setenv("COLUMNS", "300")
    return values


def answer_for(task: dict = TASK):
    """A fake LLM that answers each task sensibly: the first review asks for a change,
    later reviews say stop, and the summary has no numbers."""

    def reply(messages) -> str:
        text = messages[1]["content"]
        if text.startswith("Task: work out"):
            return json.dumps(task)
        if text.startswith("Task: write the cleaning plan"):
            start = text.index("<default_plan>") + len("<default_plan>")
            return text[start : text.index("</default_plan>")]  # keep the default plan
        if text.startswith("Task: review the results"):
            return json.dumps(REVISE if "Best plan so far: round 0" in text else STOP)
        assert text.startswith("Task: explain the result"), text[:80]
        return json.dumps(SUMMARY)

    return reply


@pytest.fixture
def fake(monkeypatch) -> FakeBackend:
    backend = FakeBackend([answer_for()] * 5)

    def make(settings, *, run_id, seed, use_cache):
        clock = FakeClock()  # the rate limiter never really waits
        return LLMClient(
            [backend],
            run_id=run_id,
            log=CallLog(settings.database_path),
            clock=clock,
            sleep=clock.sleep,
        )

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


@pytest.mark.slow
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
        "Agent rounds: CV ROC AUC of each plan's best model",
        "Decision log",
        "Round 0 (default plan):",
        "Round 1 (fake (fake-model)):",
        "Diagnosis: Only one model was tried.",
        "Change: models: linear, lightgbm. Why: try boosting too",
        "Stopped: ",
        "Test ROC AUC",
        "Summary (written by fake (fake-model); every number was checked):",
        SUMMARY["text"],
    ]:
        assert text in result.output
    run_dir = next((out / "runs").iterdir())
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["query"] == (
        "who will leave?"
    )
    log = json.loads((run_dir / "agent_log.json").read_text(encoding="utf-8"))
    best = json.loads((run_dir / "rounds" / f"round_{log['best_round']}.json").read_text("utf-8"))
    saved = json.loads((run_dir / "pipeline_plan.json").read_text(encoding="utf-8"))
    assert saved["models"] == best["plan"]["models"]  # the best round's plan is used
    report = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "How the plan was made" in report and "LLM: fake, fake-model" in report
    assert "How the agent improved the plan" in report and "In short" in report

    calls = invoke("llm-calls", "--run", run_dir.name)
    assert calls.exit_code == 0, calls.output
    for purpose in ["understand_task", "plan_cleaning", "review_results", "explain_results"]:
        assert purpose in calls.output
    assert f"{len(fake.requests)} calls" in calls.output
    logged = read_calls(cli.get_settings().database_path, run_id=run_dir.name)
    assert all(c["status"] == "ok" for c in logged)  # reviews and summary: never the cache
    rounds = read_rounds(cli.get_settings().database_path, run_dir.name)
    assert [r["round_number"] for r in rounds] == [r["number"] for r in log["rounds"]]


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


def test_a_command_to_copy_is_never_wrapped_even_with_a_long_path(tmp_path, fake):
    """Bug found on Linux CI: a long path made Rich wrap the command onto two lines."""
    out = tmp_path / ("a_long_folder_name_" * 6) / "out"
    csv = churn_csv(tmp_path)
    result = invoke("run", csv, "--query", "who will leave?", "--out", str(out), input="n\n")
    assert result.exit_code == 0, result.output
    command = (
        f'run {csv} --target y --query "who will leave?" --out {out} --problem-type binary '
        "--split stratified --metric roc_auc --positive-label left"
    )
    assert len(command) > 120  # longer than the console width
    assert any(command in line for line in result.output.splitlines())


def test_print_command_keeps_one_line_on_a_narrow_console():
    from rich.console import Console

    console = Console(width=20, record=True)
    cli.print_command(console, ["run", "data.csv", "--target", "y", "--metric", "roc_auc"])
    assert console.export_text().splitlines() == ["  run data.csv --target y --metric roc_auc"]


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


@pytest.mark.slow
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
    assert "Round 0 (your plan):" in result.output and "LLM_PROVIDER=none" in result.output
    assert "Summary (standard text" in result.output
    assert read_calls(tmp_path / "calls.db") == []  # nothing was sent anywhere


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


@pytest.mark.slow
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


def test_text_the_terminal_cannot_show_never_crashes_the_cli(monkeypatch):
    """Bug: a non-breaking hyphen in an LLM diagnosis crashed `run` on Windows (cp1252)
    after the run had finished."""
    import io

    from rich.console import Console
    from rich.text import Text

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr("sys.stdout", stream)
    cli.main()
    Console(file=stream).print(Text("a non‑breaking hyphen"))
    stream.flush()
    assert b"a non?breaking hyphen" in raw.getvalue()


def test_the_confirmation_shows_the_goal_words_that_ask_for_the_metric(tmp_path, monkeypatch):
    goal = "find as many leavers as possible"
    task = TASK | {"metric": "f1", "metric_quote": goal}
    backend = FakeBackend([answer_for(task)] * 4)
    monkeypatch.setattr(cli, "make_client", lambda *a, **k: LLMClient([backend]))
    csv, out = churn_csv(tmp_path), str(tmp_path / "out")
    result = invoke("run", csv, "--query", goal, "--out", out, input="n\n")
    assert result.exit_code == 0, result.output
    assert "F1 (f1)" in result.output
    assert "Metric asked for by" in result.output
    assert f'the goal: "{goal}"' in result.output
    mine = invoke("run", csv, "--query", goal, "--metric", "accuracy", "--out", out, input="n\n")
    assert "Accuracy (accuracy)" in mine.output or "accuracy (accuracy)" in mine.output
    assert "Metric asked for by" not in mine.output


# ---------- "Did you mean ...?" (prompt version 3) ----------

UNSURE = {
    "supported": True,
    "problem_type": "regression",
    "target": "monthly",
    "metric": "rmse",
    "split": "random",
    "confidence": 0.5,
    "reason": "Both charge columns could be meant.",
    "alternatives": ["total"],
}


def charges_csv(tmp_path) -> str:
    rng = np.random.default_rng(4)
    monthly = rng.uniform(20, 100, 200).round(2)
    frame = pd.DataFrame(
        {
            "tenure": rng.integers(1, 70, 200),
            "monthly": monthly,
            "total": (monthly * rng.integers(1, 70, 200)).round(2),
        }
    )
    path = tmp_path / "charges.csv"
    frame.to_csv(path, index=False)
    return str(path)


def unsure_run(tmp_path, monkeypatch, input: str):
    backend = FakeBackend([answer_for(UNSURE)])
    monkeypatch.setattr(cli, "make_client", lambda *a, **k: LLMClient([backend]))
    csv, out = charges_csv(tmp_path), tmp_path / "out"
    result = invoke("run", csv, "--query", "predict the charges", "--out", str(out), input=input)
    return result, csv, out


def test_alternatives_are_shown_and_asked_about(tmp_path, monkeypatch):
    result, csv, out = unsure_run(tmp_path, monkeypatch, input="\nn\n")  # Enter keeps it
    assert result.exit_code == 0, result.output
    assert "Other possible targets" in result.output
    assert "Did you mean monthly or total?" in result.output
    assert f'run {csv} --target monthly --query "predict the charges"' in result.output
    assert not (out / "runs").exists()


def test_choosing_an_alternative_builds_the_task_for_that_column(tmp_path, monkeypatch):
    result, csv, _ = unsure_run(tmp_path, monkeypatch, input="total\nn\n")
    assert result.exit_code == 0, result.output
    assert "Understood task (decided by you)" in result.output
    assert "You chose 'total' instead of 'monthly'." in result.output
    assert f'run {csv} --target total --query "predict the charges"' in result.output
    assert "--problem-type regression" in result.output and "--metric rmse" in result.output


def test_a_column_that_was_not_offered_is_asked_again(tmp_path, monkeypatch):
    result, csv, _ = unsure_run(tmp_path, monkeypatch, input="tenure\ntotal\nn\n")
    assert result.exit_code == 0, result.output
    assert "Choose one of: monthly, total" in result.output
    assert f"run {csv} --target total" in result.output


def test_with_yes_the_question_is_shown_and_the_llm_target_kept(tmp_path):
    from rich.console import Console

    from automl_agent.agent.planner import Planner
    from automl_agent.schemas import TaskSpec

    console = Console(record=True, width=200)
    task = TaskSpec.model_validate(UNSURE | {"alternatives": ["total", "tenure"]})
    planner = Planner(LLMClient([]), "predict the charges", 5000)
    kept = cli._choose_target(console, planner, task, None, None, {}, yes=True)
    assert kept == task and planner.decisions == []
    text = console.export_text()
    assert "Did you mean monthly, total or tenure?" in text
    assert "Using 'monthly' (--yes)" in text
