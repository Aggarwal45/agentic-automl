"""Phase 11: the public demo (services/demo.py). Fake LLM only, never a real one."""

import io
import json
import shutil
import threading
import time
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from automl_agent.agent.llm_client import LLMClient
from automl_agent.schemas import PipelinePlan
from automl_agent.services import db, demo, runs
from automl_agent.services.uploads import save_upload
from automl_agent.services.worker import Worker
from automl_agent.ui.client import AppError, DemoClient
from automl_agent.ui.samples import SAMPLES
from tests import run_helpers
from tests.run_helpers import churn_csv, settings_for

FAST = {"plan": PipelinePlan(models=["linear"], rationale="a fast test plan"), "n_trials": 1}
SAMPLE_NAME = SAMPLES["churn"].file_name  # a shareable sample: it may become an example


def demo_settings(folder):
    return demo.demo_settings(settings_for(folder))


def upload(settings, folder, name: str = SAMPLE_NAME):
    data = io.BytesIO(churn_csv(folder / "data").read_bytes())
    return save_upload(runs.uploads_folder(settings), name, data, settings.max_upload_mb)


def queued_run(settings, folder, **options) -> str:
    path = upload(settings, folder)
    return runs.create_run(settings, path, SAMPLE_NAME, "predict y", **options).id


def set_times(settings, run_id: str, **times: str) -> None:
    """Move created_at or updated_at back in time (update_run always sets updated_at)."""
    sets = ", ".join(f"{name} = :{name}" for name in times)
    with closing(db.open_runs(settings.database_path)) as connection, connection:
        connection.execute(f"UPDATE runs SET {sets} WHERE id = :id", times | {"id": run_id})


def add_sent_calls(settings, count: int) -> None:
    rows = [("x", db.now_text(), "check", "gemini", "m", "v", 1, "ok")] * count
    with closing(db.connect(settings.database_path)) as connection, connection:
        connection.execute(db.LLM_CALLS_TABLE)
        connection.executemany(
            "INSERT INTO llm_calls (run_id, time, purpose, provider, model, prompt_version, "
            "attempt, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def work_all(settings, make_client=run_helpers.sure_client) -> None:
    worker = Worker(settings, make_client=make_client, run_options=FAST)
    try:
        worker.work_until_idle()
    finally:
        worker.close()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One finished demo run of a shareable sample, made once for this file."""
    folder = tmp_path_factory.mktemp("demo_built")
    settings = demo_settings(folder)
    run_id = queued_run(settings, folder, auto_confirm=True)
    work_all(settings)
    assert runs.get_run(settings, run_id).status == "done"
    return folder, run_id


@pytest.fixture
def done(built, tmp_path):
    """A copy of the finished run, so each test may change it."""
    folder, run_id = built
    shutil.copytree(folder, tmp_path / "copy")
    return demo_settings(tmp_path / "copy"), run_id


def no_llm_allowed(monkeypatch) -> None:
    def refuse(*args, **options):
        raise AssertionError("an LLM client was made")

    monkeypatch.setattr(runs, "real_make_client", refuse)
    monkeypatch.setattr(demo, "real_make_client", refuse)


def everything_opens(settings, run_id: str, folder) -> None:
    """Results, report, model ZIP, test predictions and Predict all work."""
    found = runs.results(settings, run_id)
    assert found["winner_name"]
    assert runs.report_path(settings, run_id).is_file()
    assert runs.model_zip(settings, run_id)
    assert "predicted" in runs.test_predictions(settings, run_id)
    new = pd.read_csv(churn_csv(folder / "new")).drop(columns=["y"]).head(5)
    path = runs.uploads_folder(settings) / "new.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    text, count = runs.predict(settings, run_id, path)
    assert count == 5 and "prediction" in text


# ---------- limits ----------


def test_demo_settings_cap_the_limits_and_keep_lower_ones(tmp_path):
    capped = demo.demo_settings(settings_for(tmp_path, max_upload_mb=200, max_rows=500_000))
    assert capped.app_mode == "demo"
    assert (capped.max_upload_mb, capped.max_rows, capped.run_max_minutes) == (10, 20_000, 3)
    lower = demo.demo_settings(settings_for(tmp_path, max_upload_mb=5, run_max_minutes=2))
    assert (lower.max_upload_mb, lower.run_max_minutes) == (5, 2)


def test_only_one_run_at_a_time(tmp_path):
    settings = demo_settings(tmp_path)
    queued_run(settings, tmp_path)
    with pytest.raises(demo.DemoBusy, match="one at a time"):
        demo.check_can_start(settings)
    client = DemoClient(settings)
    with pytest.raises(AppError) as found:
        client.create_run(SAMPLE_NAME, io.BytesIO(b"a,b\n1,2\n"), "predict b", 1.0)
    assert found.value.kind == "busy"
    assert len(list(runs.uploads_folder(settings).iterdir())) == 1  # nothing new was saved


def test_a_local_client_has_no_demo_limits(tmp_path):
    settings = settings_for(tmp_path)  # APP_MODE=local
    queued_run(settings, tmp_path)
    run = DemoClient(settings).create_run(SAMPLE_NAME, io.BytesIO(b"a,b\n1,2\n"), "b", 1.0)
    assert run["status"] == "queued"


def test_at_most_20_runs_a_day_and_examples_do_not_count(tmp_path):
    settings = demo_settings(tmp_path)
    ids = []
    for _ in range(demo.RUNS_PER_DAY):
        ids.append(queued_run(settings, tmp_path))
        db.update_run(settings.database_path, ids[-1], {"status": "done"})
    with pytest.raises(demo.DemoBusy, match="20 runs today"):
        demo.check_can_start(settings)
    demo.check_can_start(settings, examples=(ids[0],))  # one of them is an example
    set_times(settings, ids[1], created_at=demo.hours_ago(48))
    set_times(settings, ids[2], created_at=demo.hours_ago(48))
    demo.check_can_start(settings)  # yesterday's runs do not count


# ---------- the daily LLM limit ----------


def test_the_daily_budget_stops_calls_at_300_a_day(tmp_path):
    settings = demo_settings(tmp_path)
    budget = demo.DailyBudget(15, 60_000, database=str(settings.database_path))
    add_sent_calls(settings, demo.LLM_CALLS_PER_DAY - 1)
    assert budget.problem(100) is None
    add_sent_calls(settings, 1)
    assert "300 LLM calls a day" in budget.problem(100)


def test_calls_that_were_never_sent_do_not_count(tmp_path):
    settings = demo_settings(tmp_path)
    add_sent_calls(settings, 3)
    with closing(db.connect(settings.database_path)) as connection, connection:
        connection.execute("UPDATE llm_calls SET status = 'budget' WHERE id = 1")
    assert demo.llm_calls_today(settings) == 2


def test_at_the_daily_llm_limit_a_run_uses_the_default_plan_and_says_so(tmp_path):
    settings = demo_settings(tmp_path)
    add_sent_calls(settings, demo.LLM_CALLS_PER_DAY)
    run_id = queued_run(settings, tmp_path, auto_confirm=True)
    work_all(settings, make_client=run_helpers.capped_sure_client)
    run = runs.get_run(settings, run_id)
    assert run.status == "done", run.error
    log = " ".join(e["message"] for e in runs.list_events(settings, run_id))
    assert "300 LLM calls for today" in log and "default plan" in log
    assert demo.llm_calls_today(settings) == demo.LLM_CALLS_PER_DAY  # nothing more was sent
    state = json.loads(db.read_run(settings.database_path, run_id)["state_json"])
    assert all(d["source"] == "default" for d in state["decisions"])
    assert any("300 LLM calls a day" in " ".join(d["problems"]) for d in state["decisions"])


def test_below_the_limit_the_capped_client_still_asks_the_llm(tmp_path):
    settings = demo_settings(tmp_path)
    client = run_helpers.capped_sure_client(settings, run_id="r", seed=0, use_cache=False)
    assert isinstance(client, LLMClient) and isinstance(client.budget, demo.DailyBudget)
    assert client.budget.problem(100) is None


# ---------- tidying ----------


def test_a_run_waiting_too_long_is_cancelled_and_its_upload_deleted(tmp_path):
    settings = demo_settings(tmp_path)
    run_id = queued_run(settings, tmp_path)
    row = db.read_run(settings.database_path, run_id)
    db.update_run(settings.database_path, run_id, {"status": "awaiting_confirmation"})
    assert demo.expire_waiting(settings) == []  # it only just started waiting
    set_times(settings, run_id, updated_at=demo.hours_ago(1))
    assert demo.expire_waiting(settings) == [run_id]
    assert runs.get_run(settings, run_id).status == "cancelled"
    assert not Path(row["upload_path"]).exists()
    assert "waited more than 30 minutes" in runs.list_events(settings, run_id)[-1]["message"]


def test_orphan_uploads_are_removed_at_start(tmp_path):
    settings = demo_settings(tmp_path)
    run_id = queued_run(settings, tmp_path)
    used = Path(db.read_run(settings.database_path, run_id)["upload_path"])
    orphan = upload(settings, tmp_path)
    demo.remove_orphan_uploads(settings)
    assert used.exists() and not orphan.exists()


def test_an_ended_run_loses_its_data_rows_but_everything_still_opens(done, monkeypatch):
    settings, run_id = done
    folder = runs.runs_folder(settings) / run_id
    assert all((folder / name).exists() for name in demo.DATA_ROW_FILES)
    demo.remove_data_rows(settings)
    assert not any((folder / name).exists() for name in demo.DATA_ROW_FILES)
    no_llm_allowed(monkeypatch)
    everything_opens(settings, run_id, settings.artifacts_dir)


def test_data_rows_of_a_kept_example_stay(done):
    settings, run_id = done
    demo.remove_data_rows(settings, keep=(run_id,))
    folder = runs.runs_folder(settings) / run_id
    assert all((folder / name).exists() for name in demo.DATA_ROW_FILES)


def test_a_working_or_waiting_run_keeps_its_data_rows(done):
    settings, run_id = done
    db.update_run(settings.database_path, run_id, {"status": "awaiting_leak_decision"})
    demo.remove_data_rows(settings)
    assert (runs.runs_folder(settings) / run_id / "train.parquet").exists()


def test_visitor_runs_older_than_24_hours_are_deleted_but_examples_never(done):
    settings, run_id = done
    folder = runs.runs_folder(settings) / run_id
    assert demo.remove_old_runs(settings) == []  # made just now
    set_times(settings, run_id, created_at=demo.hours_ago(25))
    assert demo.remove_old_runs(settings, keep=(run_id,)) == []  # an example
    assert folder.exists()
    assert demo.remove_old_runs(settings) == [run_id]
    assert not folder.exists() and db.read_run(settings.database_path, run_id) is None
    with pytest.raises(runs.RunNotFound):
        runs.get_run(settings, run_id)


def test_an_old_run_that_still_works_is_not_deleted(done):
    settings, run_id = done
    db.update_run(settings.database_path, run_id, {"status": "training"})
    set_times(settings, run_id, created_at=demo.hours_ago(25))
    assert demo.remove_old_runs(settings) == []


# ---------- finished examples ----------


def test_an_example_is_exported_without_data_rows_or_private_fields(done, tmp_path):
    settings, run_id = done
    target = demo.export_example(settings, run_id, tmp_path / "demo_runs")
    assert target.name == "churn"
    files = target / "files"
    assert (files / "model.joblib").is_file() and (files / "report.html").is_file()
    assert not any((files / name).exists() for name in demo.DATA_ROW_FILES)
    example = json.loads((target / demo.EXAMPLE_FILE).read_text(encoding="utf-8"))
    assert example["title"] == SAMPLES["churn"].title
    for hidden in ("upload_path", "run_dir", "worker_id", "heartbeat_at"):
        assert example["run"][hidden] is None


def test_only_the_shareable_samples_can_become_examples(done, tmp_path):
    settings, run_id = done
    db.update_run(settings.database_path, run_id, {"file_name": "titanic.csv"})
    with pytest.raises(runs.BadAnswer, match="shareable samples"):
        demo.export_example(settings, run_id, tmp_path / "demo_runs")
    assert not (tmp_path / "demo_runs").exists()


def test_installed_examples_open_without_any_llm_call(done, tmp_path, monkeypatch):
    settings, run_id = done
    out = demo.export_example(settings, run_id, tmp_path / "demo_runs").parent
    fresh = demo_settings(tmp_path / "fresh")
    installed = demo.install_examples(fresh, out)
    assert [e["id"] for e in installed] == [run_id]
    assert installed[0]["title"] == SAMPLES["churn"].title
    assert demo.install_examples(fresh, out) == installed  # a second start changes nothing
    assert len(db.runs_in(fresh.database_path, ("done",))) == 1
    no_llm_allowed(monkeypatch)
    assert runs.get_run(fresh, run_id).status == "done"
    assert runs.list_events(fresh, run_id) and runs.rounds(fresh, run_id)
    everything_opens(fresh, run_id, tmp_path)


def test_without_a_demo_runs_folder_there_are_no_examples(tmp_path):
    assert demo.install_examples(demo_settings(tmp_path), tmp_path / "missing") == []


# ---------- the one worker ----------


@pytest.mark.slow
def test_the_demo_worker_finishes_a_run_removes_its_data_rows_and_stops(tmp_path):
    settings = demo_settings(tmp_path)
    started = demo.start(
        settings,
        tmp_path / "no_examples",
        make_client=run_helpers.sure_client,
        run_options=FAST,
    )
    run_id = queued_run(settings, tmp_path, auto_confirm=True)
    folder = runs.runs_folder(settings) / run_id
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        status = runs.get_run(settings, run_id).status
        if status in runs.ENDED and not (folder / "train.parquet").exists():
            break
        time.sleep(0.5)
    started.stop.set()
    started.thread.join(30)
    assert not started.thread.is_alive()
    assert runs.get_run(settings, run_id).status == "done"
    assert not (folder / "train.parquet").exists() and (folder / "model.joblib").exists()
    assert not list(runs.uploads_folder(settings).iterdir())  # the upload is deleted


@pytest.mark.slow
def test_build_examples_measures_and_exports_a_sample(tmp_path):
    out = tmp_path / "demo_runs"
    built = demo.build_examples(
        settings_for(tmp_path),
        out,
        samples=("delivery",),
        make_client=run_helpers.offline_client,
        run_options=FAST,
    )
    (one,) = built
    assert one.status == "done" and not one.problems, one.problems
    assert 0 < one.minutes < demo.MAX_MINUTES and one.peak_gb > 0
    assert (out / "delivery" / demo.EXAMPLE_FILE).is_file()


def test_peak_memory_sees_a_large_allocation():
    with demo.PeakMemory(every_seconds=0.05) as peak:
        block = bytearray(80 * 1024 * 1024)
        block[::4096] = b"x" * len(block[::4096])  # really use the memory
        time.sleep(0.3)
    assert peak.peak_bytes > 80 * 1024 * 1024
    del block


def test_demo_start_runs_exactly_one_worker_thread(tmp_path):
    settings = demo_settings(tmp_path)
    before = {t.name for t in threading.enumerate()}
    started = demo.start(settings, tmp_path / "no_examples")
    try:
        names = [t.name for t in threading.enumerate() if t.name == "automl-demo-worker"]
        assert len(names) == 1 and "automl-demo-worker" not in before
    finally:
        started.stop.set()
        started.thread.join(30)
