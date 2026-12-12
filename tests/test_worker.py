"""Phase 9: the worker and the run stages. Fake LLM only; the real .env is never read.

Fast tests call services/runs.py in this process. The slow tests start real child
processes (spawn), exactly as `uv run automl worker` does, and give them the fake LLM
from tests/run_helpers.py.
"""

import io
import json
import shutil
import threading
import time
import zipfile
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from automl_agent.api.main import api_settings, app
from automl_agent.ml.evaluator import OPENED_FILE
from automl_agent.schemas import PipelinePlan
from automl_agent.services import db, runs
from automl_agent.services.worker import Worker, owner_alive
from tests import run_helpers
from tests.run_helpers import MARKER, SLOW_SECONDS, churn_csv, settings_for

FAST = {"plan": PipelinePlan(models=["linear"], rationale="a fast test plan"), "n_trials": 1}


@pytest.fixture
def settings(tmp_path):
    return settings_for(tmp_path)


def new_run(settings, tmp_path, query="who will leave?", **options) -> str:
    folder = runs.uploads_folder(settings)
    folder.mkdir(parents=True, exist_ok=True)
    upload = folder / "0123abcd.csv"
    shutil.copy(churn_csv(tmp_path / "data"), upload)
    return runs.create_run(settings, upload, "churn.csv", query, **options).id


def row(settings, run_id) -> dict:
    return db.read_run(settings.database_path, run_id)


def messages(settings, run_id) -> str:
    return "\n".join(e["message"] for e in db.read_events(settings.database_path, run_id))


def old_heartbeat(settings, run_id, worker_id, status="training") -> None:
    long_ago = (datetime.now(UTC) - timedelta(minutes=10)).isoformat(timespec="seconds")
    changes = {"status": status, "worker_id": worker_id, "heartbeat_at": long_ago}
    db.update_run(settings.database_path, run_id, changes)


# ---------- SQLite ----------


def test_the_database_uses_wal_mode_and_a_busy_timeout(settings):
    with closing(db.connect(settings.database_path)) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 10_000


def test_two_workers_never_take_the_same_run(settings, tmp_path):
    ids = [new_run(settings, tmp_path) for _ in range(5)]
    taken, barrier = [], threading.Barrier(8)

    def take(number: int) -> None:
        barrier.wait()  # all 8 workers try at the same moment
        while (found := runs.claim_next(settings, f"{number}-0000000{number}")) is not None:
            taken.append(found["id"])

    threads = [threading.Thread(target=take, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(taken) == sorted(ids)  # every run taken exactly once
    assert {row(settings, i)["status"] for i in ids} == {"profiling"}


# ---------- heartbeats and restarts ----------


def test_after_a_restart_a_run_of_a_dead_worker_is_marked_failed(settings, tmp_path):
    run_id = new_run(settings, tmp_path)
    old_heartbeat(settings, run_id, "999-deadbeef")  # that worker has ended
    fresh = new_run(settings, tmp_path)
    db.update_run(
        settings.database_path, fresh, {"status": "training", "heartbeat_at": db.now_text()}
    )
    worker = Worker(settings)  # the restarted worker
    try:
        assert worker.work_once() is None  # nothing queued; it only checks old runs
    finally:
        worker.close()
    found = row(settings, run_id)
    assert found["status"] == "failed"
    assert "The worker stopped during stage 'training'" in found["error"]
    assert "Start a new run" in found["error"]
    assert row(settings, fresh)["status"] == "training"  # its heartbeat is fresh
    assert not runs.uploads_folder(settings).joinpath("0123abcd.csv").exists()


def test_a_worker_never_marks_its_own_active_run_as_stale(settings, tmp_path):
    """A laptop wakes up: the heartbeat is 10 minutes old, but the worker still lives."""
    run_id = new_run(settings, tmp_path)
    owner, other = Worker(settings), Worker(settings)
    try:
        old_heartbeat(settings, run_id, owner.worker_id)
        assert runs.fail_stale(settings, owner.alive, 60) == []  # the owner itself
        assert other.work_once() is None  # another worker: the owner holds its lock
        assert row(settings, run_id)["status"] == "training"
        assert owner_alive(settings, owner.worker_id)
    finally:
        owner.close()  # now the owner is really gone
    try:
        other.work_once()
        assert row(settings, run_id)["status"] == "failed"
    finally:
        other.close()


def test_a_lock_file_left_behind_does_not_count_as_a_living_worker(settings):
    folder = settings.artifacts_dir / "workers"
    folder.mkdir(parents=True)
    (folder / "123-abcdef12.lock").write_text("")
    assert not owner_alive(settings, "123-abcdef12")
    assert not (folder / "123-abcdef12.lock").exists()
    assert not owner_alive(settings, "../../evil")  # never a path from the database


# ---------- one part of a run, in this process ----------


def test_part_a_proposes_a_task_and_waits_for_the_user(settings, tmp_path):
    run_id = new_run(settings, tmp_path)
    runs.claim_next(settings, "1-00000001")
    runs.work_on(settings, run_id, run_helpers.fake_client)
    found = runs.get_run(settings, run_id)
    assert found.status == "awaiting_confirmation"
    question = found.question
    assert question["did_you_mean"] == "Did you mean renewed or y?"
    assert question["choices"] == ["renewed", "y"]
    assert question["decided_by"] == "fake (fake-model)"
    assert "renewed" in question["message"] and question["can_accept"]
    assert found.task["target"] == "renewed" and found.task["confidence"] < 0.7
    log = messages(settings, run_id)
    assert "300 rows and 6 columns" in log and "Did you mean renewed or y?" in log


def test_without_an_llm_the_rules_propose_and_the_user_must_still_confirm(settings, tmp_path):
    from automl_agent.agent.providers import make_client

    run_id = new_run(settings, tmp_path, query="predict y")
    runs.claim_next(settings, "1-00000001")
    runs.work_on(settings, run_id, make_client)  # LLM_PROVIDER=none: no LLM at all
    found = runs.get_run(settings, run_id)
    assert found.status == "awaiting_confirmation"
    assert found.task["target"] == "y" and found.question["decided_by"] == "built-in rules"
    assert "built-in rules decide" in messages(settings, run_id)


def test_with_no_target_found_the_question_asks_for_one(settings, tmp_path):
    from automl_agent.agent.providers import make_client

    run_id = new_run(settings, tmp_path, query="tell me something")
    runs.claim_next(settings, "1-00000001")
    runs.work_on(settings, run_id, make_client)
    found = runs.get_run(settings, run_id)
    assert found.status == "awaiting_confirmation" and found.task is None
    assert found.question["message"].startswith("Which column should be predicted?")
    assert not found.question["can_accept"]


def test_an_unsupported_goal_ends_the_run(settings, tmp_path):
    from automl_agent.agent.fake_llm import FakeBackend

    answer = {"supported": False, "confidence": 0.9, "reason": "Clustering is not supported."}

    def make(settings, *, run_id, seed, use_cache):
        return run_helpers._client(settings, run_id, FakeBackend([json.dumps(answer)]))

    run_id = new_run(settings, tmp_path, query="put customers in groups")
    runs.claim_next(settings, "1-00000001")
    runs.work_on(settings, run_id, make)
    found = runs.get_run(settings, run_id)
    assert found.status == "not_supported"
    assert "Clustering is not supported." in messages(settings, run_id)


def confirmed_run(settings, tmp_path) -> str:
    """A run whose task was confirmed (target y), ready for part B."""
    run_id = new_run(settings, tmp_path)
    task = run_helpers.UNSURE_TASK | {"target": "y", "alternatives": [], "confidence": 0.9}
    changes = {"task_json": json.dumps(task), "answer_json": "{}", "next_stage": "cleaning"}
    db.update_run(settings.database_path, run_id, changes)
    runs.claim_next(settings, "1-00000001")
    return run_id


def test_a_run_folder_whose_test_set_was_opened_is_never_deleted(settings, tmp_path):
    run_id = confirmed_run(settings, tmp_path)
    folder = runs.runs_folder(settings) / run_id
    (folder / OPENED_FILE).parent.mkdir(parents=True)
    (folder / OPENED_FILE).write_text("{}")
    runs.work_on(settings, run_id, run_helpers.fake_client)
    found = row(settings, run_id)
    assert found["status"] == "failed"
    assert "test set of this run was already opened" in found["error"]
    assert (folder / OPENED_FILE).is_file()  # kept


def test_the_report_gets_the_original_file_name_not_the_random_one(settings, tmp_path, monkeypatch):
    seen = {}

    def spy(path, target, **options):
        seen.update(options, path=path)
        raise runs.RunError("stopped by the test")

    monkeypatch.setattr(runs, "run_file", spy)
    run_id = confirmed_run(settings, tmp_path)
    runs.work_on(settings, run_id, run_helpers.fake_client)
    assert str(seen["path"]).endswith("0123abcd.csv")  # the data comes from the upload
    assert seen["shown_name"] == "churn.csv"  # the report shows the name the user gave
    assert runs.get_run(settings, run_id).shown_name == "churn.csv"


def test_a_wrong_confirmation_is_asked_again_with_the_problems(settings, tmp_path):
    run_id = confirmed_run(settings, tmp_path)
    answer = {"target": "x", "problem_type": "binary"}  # x is a number with many values
    db.update_run(settings.database_path, run_id, {"answer_json": json.dumps(answer)})
    runs.work_on(settings, run_id, run_helpers.fake_client)
    found = runs.get_run(settings, run_id)
    assert found.status == "awaiting_confirmation"
    assert found.question["problems"] and "Problems:" in found.question["message"]
    assert not (runs.runs_folder(settings) / run_id).exists()  # nothing was split


# ---------- complete runs with real child processes (slow) ----------


@pytest.fixture
def api(settings):
    app.dependency_overrides[api_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def post_run(api, tmp_path, name="churn.csv", **form) -> str:
    content = churn_csv(tmp_path / "data").read_bytes()
    data = {"query": "who will leave?"} | form
    response = api.post("/runs", files={"file": (name, content)}, data=data)
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.mark.slow
def test_a_full_run_through_the_api(api, settings, tmp_path):
    worker = Worker(settings, make_client=run_helpers.fake_client, run_options=FAST)
    try:
        run_id = post_run(api, tmp_path, name="my churn data.csv")
        random_name = Path(row(settings, run_id)["upload_path"]).name
        worker.work_until_idle()
        run = api.get(f"/runs/{run_id}").json()
        assert run["status"] == "awaiting_confirmation", run
        assert run["question"]["did_you_mean"] == "Did you mean renewed or y?"
        assert run["shown_name"] == "my churn data.csv"

        # The user chooses the other column. The worker splits and finds a leak.
        assert api.post(f"/runs/{run_id}/confirm", json={"target": "y"}).status_code == 200
        worker.work_until_idle()
        run = api.get(f"/runs/{run_id}").json()
        assert run["status"] == "awaiting_leak_decision", run
        assert list(run["question"]["columns"]) == ["score_after"]
        assert run["task"]["target"] == "y"

        response = api.post(f"/runs/{run_id}/leak-decision", json={"drop": ["score_after"]})
        assert response.status_code == 200
        worker.work_until_idle()
        run = api.get(f"/runs/{run_id}").json()
    finally:
        worker.close()
    assert run["status"] == "done", run
    assert run["best_model"] == "linear" and run["metric"] == "roc_auc"
    assert 0.5 < run["cv_score"] <= 1 and 0.5 < run["test_score"] <= 1

    events = api.get(f"/runs/{run_id}/events").json()
    log = "\n".join(e["message"] for e in events)
    stages = [e["stage"] for e in events]
    for stage in ("profiling", "understanding", "cleaning", "splitting", "exploring"):
        assert stage in stages
    for stage in ("training", "reviewing", "tuning", "testing", "reporting", "done"):
        assert stage in stages
    assert "Round 0 (default plan):" in log  # the Phase 7 decision log, live
    assert "Stopped: " in log and "first attempt was removed" in log
    assert "You confirmed the task with: target = y." in log
    newer = api.get(f"/runs/{run_id}/events", params={"after": events[-2]["id"]}).json()
    assert [e["id"] for e in newer] == [events[-1]["id"]]

    report = api.get(f"/runs/{run_id}/report")
    assert report.status_code == 200 and report.headers["content-type"].startswith("text/html")
    assert "default-src 'none'" in report.headers["content-security-policy"]
    assert "File my churn data.csv" in report.text  # the name the user gave
    assert random_name not in report.text and random_name.removesuffix(".csv") not in report.text
    assert api.get(f"/runs/{run_id}").json()["shown_name"] == "my churn data.csv"

    archive = zipfile.ZipFile(io.BytesIO(api.get(f"/runs/{run_id}/model").content))
    names = {name.split("/", 1)[1] for name in archive.namelist()}
    assert {"model.joblib", "winner.json", "cleaning_plan.json", "report.html"} <= names
    assert not any(name.endswith(".parquet") for name in names)  # no data rows

    new = pd.read_csv(churn_csv(tmp_path / "new")).drop(columns=["y"]).iloc[:30][::-1]
    new.loc[new.index[0], "city"] = "  goa "  # cleaned with the saved plan, not refused
    files = {"file": ("new.csv", new.to_csv(index=False).encode())}
    response = api.post(f"/runs/{run_id}/predict", files=files)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    predicted = pd.read_csv(io.StringIO(response.text))
    assert list(predicted["customer_id"]) == list(new["customer_id"])  # same order
    assert set(predicted["prediction"]) <= {"yes", "no"}
    assert list(runs.uploads_folder(settings).iterdir()) == []  # uploads deleted
    assert db.read_calls(settings.database_path, run_id)  # LLM calls traced


@pytest.mark.slow
def test_auto_confirm_accepts_the_task_and_drops_leaks_by_itself(api, settings, tmp_path):
    worker = Worker(settings, make_client=run_helpers.sure_client, run_options=FAST)
    try:
        run_id = post_run(api, tmp_path, auto_confirm="true")
        worker.work_until_idle()
    finally:
        worker.close()
    run = api.get(f"/runs/{run_id}").json()
    assert run["status"] == "done", run
    log = "\n".join(e["message"] for e in api.get(f"/runs/{run_id}/events").json())
    assert "accepted automatically (auto_confirm)" in log
    assert "Suspicious columns dropped automatically (auto_confirm): score_after." in log
    decisions = json.loads(
        (runs.runs_folder(settings) / run_id / "leak_decisions.json").read_text(encoding="utf-8")
    )
    assert decisions["drop"] == ["score_after"]
    assert decisions["decided_by"] == "auto_confirm: ask columns dropped automatically"


def marker_appears(settings, started: float) -> bool:
    """Wait until the slow fake would have written its marker, then look for it."""
    time.sleep(max(0.0, started + SLOW_SECONDS + 10 - time.monotonic()))
    return (settings.artifacts_dir / MARKER).exists()


@pytest.mark.slow
def test_cancel_really_stops_the_process(api, settings, tmp_path):
    worker = Worker(settings, make_client=run_helpers.slow_client)
    run_id = post_run(api, tmp_path)
    started = time.monotonic()
    thread = threading.Thread(target=worker.work_once)
    thread.start()
    try:
        deadline = time.monotonic() + 60
        while api.get(f"/runs/{run_id}").json()["status"] != "understanding":
            assert time.monotonic() < deadline, "the child never started"
            time.sleep(0.2)
        assert api.post(f"/runs/{run_id}/cancel").status_code == 200
        thread.join(30)
        assert not thread.is_alive()
    finally:
        worker.close()
    run = api.get(f"/runs/{run_id}").json()
    assert run["status"] == "cancelled"
    assert "Its process was stopped" in api.get(f"/runs/{run_id}/events").json()[-1]["message"]
    assert not marker_appears(settings, started)  # the slow answer never came


@pytest.mark.slow
def test_the_time_limit_really_stops_the_process(api, settings, tmp_path):
    worker = Worker(settings, make_client=run_helpers.slow_client)
    run_id = post_run(api, tmp_path, max_minutes="0.15")  # 9 seconds; the fake needs 20
    started = time.monotonic()
    try:
        assert worker.work_once() == "time limit"
    finally:
        worker.close()
    assert time.monotonic() - started < 40
    run = api.get(f"/runs/{run_id}").json()
    assert run["status"] == "failed"
    assert "time limit of 0.15 minutes" in run["error"]
    assert run["worked_minutes"] >= 0.15
    assert not marker_appears(settings, started)
