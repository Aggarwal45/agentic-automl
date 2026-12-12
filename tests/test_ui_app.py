"""Phase 10: the screens, with Streamlit's AppTest and the fake LLM.

The app gets a DemoClient on a temporary database (ui.common.TEST_CLIENT), so the real
.env is never read. Run parts are worked on in this process (runs.work_on), as in the
fast Phase 9 tests.
"""

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from automl_agent.agent.fake_llm import FakeBackend
from automl_agent.schemas import PipelinePlan
from automl_agent.services import db, demo, runs
from automl_agent.ui import about, common
from automl_agent.ui.client import DemoClient
from automl_agent.ui.results import cleaning_rows
from automl_agent.ui.samples import SAMPLES
from tests import run_helpers
from tests.run_helpers import UNSURE_TASK, churn_csv, settings_for

APP_FILE = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
WORKER = "1-00000001"
EVIL = "**bold** <b>x</b> ![i](http://e.x/a.png) $z$ :red[r]"
FAST = {"plan": PipelinePlan(models=["linear"], rationale="a fast test plan"), "n_trials": 1}


@pytest.fixture
def settings(tmp_path):
    return settings_for(tmp_path)


@pytest.fixture
def client(settings):
    common.TEST_CLIENT = DemoClient(settings)
    yield common.TEST_CLIENT
    common.TEST_CLIENT = None


def open_app(run_id: str | None = None, page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    if run_id:
        at.query_params["run"] = run_id
    if page:
        at.query_params["page"] = page
    return at.run()


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def selectbox(at: AppTest, label: str):
    return next(s for s in at.selectbox if s.label == label)


def texts(at: AppTest) -> str:
    return "\n".join(t.value for t in at.text)


def markdown_like(at: AppTest) -> list[str]:
    """Everything that Streamlit reads as Markdown: dataset text must never be here."""
    found = [e.value for e in [*at.markdown, *at.caption, *at.title, *at.subheader]]
    found += [e.value for e in [*at.info, *at.warning, *at.error, *at.success]]
    found += [w.label for w in [*at.selectbox, *at.radio, *at.button, *at.text_input]]
    found += [str(option) for r in at.radio for option in r.options]
    return found


def new_run(client, tmp_path, csv: Path | None = None, query="who will leave?") -> str:
    data = io.BytesIO((csv or churn_csv(tmp_path / "data")).read_bytes())
    return client.create_run("my churn.csv", data, query, 5.0)["id"]


def work(settings, run_id: str, make_client=run_helpers.fake_client, options=None) -> None:
    runs.claim_next(settings, WORKER)
    runs.work_on(settings, run_id, make_client, options)


def answering(task: dict):
    """A fake LLM client factory that proposes this task."""

    def make(settings, *, run_id, seed, use_cache):
        backend = FakeBackend([lambda m: run_helpers.reply(m, task)] * 20)
        return run_helpers._client(settings, run_id, backend)

    return make


# ---------- Start ----------


def test_start_shows_the_privacy_note_and_the_samples(client):
    at = open_app()
    assert at.title[0].value == "Agentic AutoML"
    assert "nothing leaves this computer" in at.info[0].value  # LLM_PROVIDER=none
    assert at.file_uploader[0].allowed_type == [".csv"] or "csv" in str(
        at.file_uploader[0].allowed_type
    )
    at.radio[0].set_value("A sample dataset").run()
    sample = selectbox(at, "Sample")
    assert sample.options == [s.title for s in SAMPLES.values()]
    assert "made-up demo data" in at.warning[0].value
    sample.set_value("wine").run()
    assert any("CC BY 4.0" in c.value and "10.24432/C5PC7J" in c.value for c in at.caption)
    assert not at.warning  # Wine is real data


def test_start_names_the_ai_service_in_the_privacy_note(tmp_path):
    common.TEST_CLIENT = DemoClient(settings_for(tmp_path, llm_provider="groq"))
    try:
        at = open_app()
    finally:
        common.TEST_CLIENT = None
    assert "groq" in at.info[0].value and "Do not upload personal" in at.info[0].value


def test_the_privacy_note_counts_the_fallback_service_too(tmp_path):
    """Bug found in the live check: with LLM_PROVIDER=none but LLM_FALLBACK=gemini, runs
    still send data to Gemini, so the note must not say that nothing leaves the computer."""
    settings = settings_for(tmp_path, llm_provider="none", llm_fallback="gemini")
    common.TEST_CLIENT = DemoClient(settings)
    try:
        at = open_app()
    finally:
        common.TEST_CLIENT = None
    assert "gemini" in at.info[0].value
    assert "nothing leaves this computer" not in at.info[0].value


def test_an_uploaded_file_starts_a_run_kept_in_the_page_address(client, settings, tmp_path):
    at = open_app()
    content = churn_csv(tmp_path / "data").read_bytes()
    at.file_uploader[0].set_value(("customers 2026.csv", content, "text/csv"))
    at.text_area[0].set_value("Predict y: who will leave?")
    button(at.run(), "Start").click().run()
    run_id = at.query_params["run"]
    assert run_id  # the run is in the page address
    assert runs.get_run(settings, run_id).shown_name == "customers 2026.csv"
    assert at.title[0].value == "Working on it"
    assert "customers 2026.csv" in texts(at)


def test_a_sample_starts_a_run(client, settings):
    at = open_app()
    at.radio[0].set_value("A sample dataset").run()
    selectbox(at, "Sample").set_value("delivery").run()
    button(at, "Start").click().run()
    run = runs.get_run(settings, at.query_params["run"])
    assert run.shown_name == "made_up_delivery_times.csv"
    assert run.query == SAMPLES["delivery"].goal


def test_a_wrong_file_gets_a_simple_message_and_what_to_do(client, settings):
    at = open_app()
    at.file_uploader[0].set_value(("data.csv", b"PK\x03\x04\x00\x00 a ZIP file", "text/csv"))
    at.text_area[0].set_value("predict y")
    button(at.run(), "Start").click().run()
    assert at.error[0].value == "This file is not a CSV text file."
    assert any("CSV UTF-8" in m.value for m in at.markdown)
    assert "run" not in at.query_params
    assert list(runs.uploads_folder(settings).glob("*")) == []  # nothing kept


def test_start_without_a_file_or_a_goal_says_what_is_missing(client, tmp_path):
    at = open_app()
    button(at, "Start").click().run()
    assert "Choose a CSV file first" in at.error[0].value
    content = churn_csv(tmp_path / "data").read_bytes()
    at.file_uploader[0].set_value(("churn.csv", content, "text/csv")).run()
    button(at, "Start").click().run()
    assert "Write what you want to predict" in at.error[0].value


def test_an_unknown_run_in_the_address_says_what_to_do(client):
    at = open_app(run_id="0" * 32)
    assert at.error[0].value == "This run does not exist (or the link is wrong)."
    assert any("Start a new run" in m.value for m in at.markdown)


# ---------- Confirm ----------


def test_confirm_shows_did_you_mean_and_sends_the_chosen_column(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    work(settings, run_id)
    at = open_app(run_id)
    assert at.title[0].value == "Is this what you want?"
    assert "more than one column" in at.warning[0].value
    assert "Did you mean renewed or y?" in texts(at)
    column = selectbox(at, "Column to predict")
    assert column.value == "renewed" and column.options[:2] == ["renewed", "y"]
    assert any("roc auc" in t.value.lower() for t in at.text)  # the metric, in one line
    column.set_value("y").run()
    button(at, "Yes, start training").click().run()
    row = db.read_run(settings.database_path, run_id)
    assert row["status"] == "queued"
    assert json.loads(row["answer_json"]) == {"target": "y"}
    assert at.title[0].value == "Working on it"


def test_confirm_asks_for_the_positive_class_when_it_is_unclear(client, settings, tmp_path):
    frame = pd.read_csv(churn_csv(tmp_path / "data"))
    frame["team"] = ["red" if i % 3 else "blue" for i in range(len(frame))]
    path = tmp_path / "teams.csv"
    frame.to_csv(path, index=False)
    task = UNSURE_TASK | {"target": "team", "alternatives": [], "confidence": 0.9}
    run_id = new_run(client, tmp_path, csv=path, query="predict the team")
    work(settings, run_id, answering(task))
    at = open_app(run_id)
    to_find = selectbox(at, "The answer to find")
    assert sorted(to_find.options) == ["blue", "red"] and to_find.value is None
    button(at, "Yes, start training").click().run()
    assert "Choose which answer" in at.error[0].value
    assert db.read_run(settings.database_path, run_id)["status"] == "awaiting_confirmation"
    selectbox(at, "The answer to find").set_value("red").run()
    button(at, "Yes, start training").click().run()
    answer = json.loads(db.read_run(settings.database_path, run_id)["answer_json"])
    assert answer == {"positive_label": "red"}


def test_confirm_says_when_built_in_rules_guessed_instead_of_an_ai(client, settings, tmp_path):
    run_id = new_run(client, tmp_path, query="predict y")
    runs.claim_next(settings, WORKER)
    runs.work_on(settings, run_id)  # LLM_PROVIDER=none: no LLM at all
    at = open_app(run_id)
    assert any("built-in rules" in i.value and "No AI" in i.value for i in at.info)


def test_dataset_text_is_never_read_as_markdown_or_html(client, settings, tmp_path):
    frame = pd.read_csv(churn_csv(tmp_path / "data")).rename(columns={"y": EVIL})
    path = tmp_path / "evil.csv"
    frame.to_csv(path, index=False)
    task = UNSURE_TASK | {"target": EVIL, "alternatives": ["renewed"], "reason": EVIL}
    run_id = new_run(client, tmp_path, csv=path, query="predict it")
    work(settings, run_id, answering(task))
    at = open_app(run_id)
    assert EVIL in texts(at)  # shown, as plain text
    assert EVIL in selectbox(at, "Column to predict").options
    for value in markdown_like(at):
        assert "<b>x</b>" not in value and "![i]" not in value and ":red[" not in value


# ---------- Leak decision ----------


def leak_question(settings, run_id: str) -> None:
    question = {
        "kind": "leak_decision",
        "columns": {"score_after": ["Alone it predicts the answer almost perfectly."]},
        "message": "These columns may give away the answer.",
    }
    changes = {"status": "awaiting_leak_decision", "question_json": json.dumps(question)}
    db.update_run(settings.database_path, run_id, changes)


def test_leak_decision_drops_by_default_and_queues_the_run(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    leak_question(settings, run_id)
    at = open_app(run_id)
    assert at.title[0].value == "Some columns may give away the answer"
    assert "score_after" in texts(at) and "almost perfectly" in texts(at)
    assert at.radio[0].value == "drop"
    button(at, "Continue training").click().run()
    row = db.read_run(settings.database_path, run_id)
    assert row["status"] == "queued"
    assert json.loads(row["state_json"])["drop"] == ["score_after"]


def test_leak_decision_can_keep_a_column(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    leak_question(settings, run_id)
    at = open_app(run_id)
    at.radio[0].set_value("keep").run()
    button(at, "Continue training").click().run()
    assert json.loads(db.read_run(settings.database_path, run_id)["state_json"])["keep"] == [
        "score_after"
    ]


# ---------- Progress ----------


def test_progress_shows_the_stage_the_log_and_the_round_scores(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    task = {"metric": "roc_auc"}
    db.update_run(
        settings.database_path, run_id, {"status": "training", "task_json": json.dumps(task)}
    )
    db.add_round(settings.database_path, run_id, 0, "{}", [0.80, 0.84], True)
    db.add_round(settings.database_path, run_id, 1, "{}", [0.79, 0.81], False)
    db.add_event(settings.database_path, run_id, "training", "Round 0 (default plan): fine.", None)
    at = open_app(run_id)
    assert at.title[0].value == "Working on it"
    assert any("Training and comparing methods" in s.value for s in at.subheader)
    rounds, log = at.dataframe[0].value, at.dataframe[1].value
    assert list(rounds["round"]) == [0, 1]
    assert list(rounds["score while training (CV)"]) == [0.82, 0.8]  # from the rounds table
    assert list(rounds["result"]) == ["starting point", "rejected: not better"]
    assert list(rounds["made by"]) == ["built-in default plan", "AI suggestion"]
    assert "Round 0 (default plan): fine." in list(log["what happened"])
    assert any("built-in default plan" in i.value for i in at.info)  # no AI set up


def test_progress_asks_if_the_worker_runs_when_nothing_happens(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    with db.open_runs(settings.database_path) as connection:
        connection.execute(
            "UPDATE runs SET updated_at = '2020-01-01T00:00:00+00:00' WHERE id = ?", [run_id]
        )
    at = open_app(run_id)
    assert any("uv run automl worker" in w.value for w in at.warning)


def test_cancel_on_the_progress_screen_ends_the_run(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    at = open_app(run_id)
    button(at, "Cancel this run").click().run()
    assert runs.get_run(settings, run_id).status == "cancelled"
    assert at.title[0].value == "The run was cancelled"


# ---------- runs that ended without a model ----------


def test_an_unsupported_goal_says_why_and_what_works(client, settings, tmp_path):
    task = {
        "supported": False,
        "reason": "Clustering is not supported.",
        "problem_type": None,
        "target": None,
        "metric": None,
        "confidence": 0.9,
    }
    run_id = new_run(client, tmp_path, query="put customers in groups")
    work(settings, run_id, answering(task))
    at = open_app(run_id)
    assert at.title[0].value == "This goal is not supported"
    assert "Clustering is not supported." in texts(at)
    assert any("predict which customers will leave" in m.value for m in at.markdown)
    button(at, "Start a new run").click().run()
    assert "run" not in at.query_params


def test_a_failed_run_shows_the_reason_and_the_next_step(client, settings, tmp_path):
    run_id = new_run(client, tmp_path)
    message = "The run reached its time limit of 5 minutes, so its process was stopped."
    db.update_run(settings.database_path, run_id, {"status": "failed", "error": message})
    at = open_app(run_id)
    assert at.title[0].value == "The run stopped"
    assert message in texts(at)
    assert any("longer time limit" in m.value for m in at.markdown)


# ---------- About ----------


def test_about_shows_the_benchmark_and_the_llm_evaluation(client):
    at = open_app(page="about")
    assert at.title[0].value == "About Agentic AutoML"
    benchmark, evaluation = at.dataframe[0].value, at.dataframe[1].value
    assert "this app" in benchmark.columns and "titanic" in list(benchmark["dataset"])
    assert "Model ID" in evaluation.columns and len(evaluation) >= 1
    assert any("CC BY 4.0" in c.value for c in at.caption)


def test_about_without_result_files_says_no_results_yet(client, monkeypatch, tmp_path):
    monkeypatch.setattr(about, "BENCHMARK_FILE", tmp_path / "none.csv")
    monkeypatch.setattr(about, "EVAL_RESULTS_FILE", tmp_path / "none.jsonl")
    at = open_app(page="about")
    assert [i.value for i in at.info][:2] == [
        "No benchmark results yet.",
        "No LLM evaluation results yet.",
    ]


# ---------- Results and Predict (slow: trains a real model) ----------


def finished_run(client, settings, tmp_path) -> str:
    run_id = new_run(client, tmp_path)
    work(settings, run_id, options=FAST)
    client.confirm(run_id, {"target": "y"})
    work(settings, run_id, options=FAST)
    client.decide_leaks(run_id, [], ["score_after"])
    work(settings, run_id, options=FAST)
    assert runs.get_run(settings, run_id).status == "done"
    return run_id


@pytest.mark.slow
def test_results_and_predict_screens(client, settings, tmp_path):
    run_id = finished_run(client, settings, tmp_path)
    at = open_app(run_id)
    assert at.title[0].value == "Results"
    assert "my churn.csv" in texts(at)  # the original file name
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Best method"]
    assert "Score on new data (ROC AUC)" in metrics and "A simple guess would score" in metrics
    labels = [d.label for d in at.get("download_button")]
    assert labels[:3] == ["Report (HTML)", "Model (ZIP)", "Predictions on the test rows (CSV)"]
    assert any("Round 0" in m.value for m in at.markdown)
    assert any(t.value.startswith("Why it stopped:") for t in at.text)
    assert "Dropped by your choice: score_after" in texts(at)
    assert at.image  # the report's charts

    # The tuned winner shows its score before and after tuning (fix 1).
    compared = next(d.value for d in at.dataframe if "method" in d.value.columns)
    winner = compared[compared["note"] == "winner"].iloc[0]
    assert pd.notna(winner["score after tuning (CV)"])
    assert pd.notna(winner["score before tuning (CV)"])
    # Yes/no: the threshold table, from the out-of-fold file the report also uses (fix 2).
    assert any(s.value == "When does the model say yes?" for s in at.subheader)
    table = next(d.value for d in at.dataframe if "threshold" in d.value.columns)
    assert "used by the model" in list(table[""])
    saved = json.loads(
        (runs.runs_folder(settings) / run_id / "threshold_table.json").read_text(encoding="utf-8")
    )
    assert len(table) == len(saved)
    assert any("out-of-fold" in c.value for c in at.caption)

    new = pd.read_csv(churn_csv(tmp_path / "new")).drop(columns=["y"]).iloc[:7][::-1]
    at.file_uploader[0].set_value(("new.csv", new.to_csv(index=False).encode(), "text/csv"))
    button(at.run(), "Predict").click().run()
    predicted = next(d.value for d in at.dataframe if "prediction" in d.value.columns)
    assert list(predicted["customer_id"]) == list(new["customer_id"])  # same order

    numbers = [n for n in at.number_input]
    for n in numbers:
        n.set_value(0.5)
    texts_in = [t for t in at.text_input]
    for t in texts_in:
        t.set_value("Pune")
    next(b for b in at.button if b.label == "Predict this row").click().run()
    predicted = next(d.value for d in at.dataframe if "prediction" in d.value.columns)
    assert len(predicted) == 1


@pytest.mark.slow
def test_results_work_through_the_api_too(settings, tmp_path):
    """The Results data is valid JSON, and the test predictions are a CSV file."""
    from fastapi.testclient import TestClient

    from automl_agent.api.main import api_settings, app
    from automl_agent.ui.client import LocalClient

    run_id = finished_run(DemoClient(settings), settings, tmp_path)
    app.dependency_overrides[api_settings] = lambda: settings
    try:
        local = LocalClient(settings, http=TestClient(app))
        found = local.results(run_id)
        predictions = pd.read_csv(io.StringIO(local.test_predictions(run_id)))
        rounds = local.rounds(run_id)
    finally:
        app.dependency_overrides.clear()
    assert found["winner_name"] and found["charts"]["comparison"]
    assert found["columns"]["input_columns"]
    assert {"row", "actual", "predicted", "chance of yes"} <= set(predictions.columns)
    assert rounds[0]["number"] == 0 and rounds[0]["made_by"] == "default plan"


@pytest.mark.slow
@pytest.mark.parametrize("key", list(SAMPLES))
def test_every_sample_finishes_without_an_ai_and_without_a_leak(key, client, settings):
    """Built-in rules only (LLM_PROVIDER=none). No sample asks a leak question."""
    sample = SAMPLES[key]
    run_id = client.create_run(sample.file_name, sample.file(), sample.goal, 5.0)["id"]
    work(settings, run_id, make_client=None, options=FAST)
    run = runs.get_run(settings, run_id)
    assert run.status == "awaiting_confirmation", run.question
    client.confirm(run_id, {})
    work(settings, run_id, make_client=None, options=FAST)
    run = runs.get_run(settings, run_id)
    assert run.status == "done", run.error or run.question
    if key == "churn":  # the messy values were cleaned, and the app says so
        found = client.results(run_id)
        rows = cleaning_rows(found["cleaning_plan"], found["cleaning_log"])
        what = {row["column"]: row["what was done"] for row in rows}
        assert "m → male" in what["gender"]
        assert "₹" in what["monthly_fee"] and "months_as_customer" not in what


# ---------- public demo (Phase 11) ----------

EXAMPLE = {
    "id": "a" * 32,
    "title": SAMPLES["churn"].title,
    "goal": SAMPLES["churn"].goal,
    "credit": None,
}


def demo_app(settings, examples=()) -> AppTest:
    common.TEST_CLIENT = DemoClient(demo.demo_settings(settings), list(examples))
    try:
        return open_app()
    finally:
        common.TEST_CLIENT = None


def test_demo_start_shows_the_examples_the_limits_and_the_storage_warning(settings):
    at = demo_app(settings, [EXAMPLE])
    assert any(b.label == EXAMPLE["title"] for b in at.button)
    assert any("Download your report, model and predictions" in w.value for w in at.warning)
    assert any("10 MB" in c.value and "20,000 rows" in c.value for c in at.caption)
    assert any("open at once" in m.value for m in at.markdown)


def test_local_start_shows_no_examples(client):
    at = open_app()
    assert not any("Finished examples" in m.value for m in at.markdown)


def test_a_busy_demo_says_why_and_what_to_do(settings, tmp_path):
    common.TEST_CLIENT = DemoClient(demo.demo_settings(settings))
    try:
        data = io.BytesIO(churn_csv(tmp_path / "data").read_bytes())
        common.TEST_CLIENT.create_run("other.csv", data, "predict y", 1.0)  # another visitor
        at = open_app()
        at.radio[0].set_value("A sample dataset").run()
        button(at, "Start").click().run()
    finally:
        common.TEST_CLIENT = None
    assert "cannot start your run right now" in at.error[0].value
    assert "one at a time" in texts(at)
    assert "run" not in at.query_params


def test_root_level_secrets_become_environment_variables(client, monkeypatch):
    """Streamlit Community Cloud keeps the keys in the app's secrets settings."""
    monkeypatch.delenv("AUTOML_TEST_SECRET", raising=False)
    monkeypatch.setenv("AUTOML_TEST_KEPT", "from the environment")
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.secrets["automl_test_secret"] = "from secrets"
    at.secrets["AUTOML_TEST_KEPT"] = "from secrets"
    at.secrets["section"] = {"inner": "x"}
    at.run()
    import os

    assert os.environ["AUTOML_TEST_SECRET"] == "from secrets"
    assert os.environ["AUTOML_TEST_KEPT"] == "from the environment"
    assert "SECTION" not in os.environ
    monkeypatch.delenv("AUTOML_TEST_SECRET")
