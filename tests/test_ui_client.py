"""Phase 10: the one small client interface. The same tests run against both clients:
DemoClient (services/runs.py directly) and LocalClient (the API, here in-process through
FastAPI's TestClient). Fake LLM only; the real .env is never read.
"""

import io
import json

import pytest
from fastapi.testclient import TestClient

from automl_agent.api.main import api_settings, app
from automl_agent.services import db, runs
from automl_agent.ui.client import AppError, DemoClient, LocalClient, make_client
from tests import run_helpers
from tests.run_helpers import churn_csv, settings_for

UNKNOWN = "0" * 32


@pytest.fixture
def settings(tmp_path):
    return settings_for(tmp_path, max_upload_mb=1)


@pytest.fixture(params=["demo", "local"])
def client(request, settings):
    if request.param == "demo":
        yield DemoClient(settings)
        return
    app.dependency_overrides[api_settings] = lambda: settings
    yield LocalClient(settings, http=TestClient(app))
    app.dependency_overrides.clear()


def start(client, tmp_path, name="my churn.csv") -> dict:
    data = io.BytesIO(churn_csv(tmp_path / "data").read_bytes())
    return client.create_run(name, data, "who will leave?", 5.0)


def waiting(settings, run_id) -> None:
    """Part A in this process: the run waits for a confirmation."""
    runs.claim_next(settings, "1-00000001")
    runs.work_on(settings, run_id, run_helpers.fake_client)


def test_a_run_is_created_and_read_with_the_original_file_name(client, tmp_path):
    run = start(client, tmp_path)
    assert run["status"] == "queued" and len(run["id"]) == 32
    assert run["shown_name"] == "my churn.csv"
    assert run["time_limit_minutes"] == 5.0
    assert client.get_run(run["id"])["shown_name"] == "my churn.csv"
    events = client.events(run["id"])
    assert "Run created" in events[0]["message"]
    assert client.events(run["id"], events[-1]["id"]) == []  # only newer events
    assert client.rounds(run["id"]) == []


@pytest.mark.parametrize(
    ("name", "content"),
    [("data.xlsx", b"PK\x03\x04 Excel"), ("data.csv", b"PK\x03\x04\x00\x00 a ZIP renamed")],
)
def test_a_wrong_file_gives_not_csv(client, name, content):
    with pytest.raises(AppError) as found:
        client.create_run(name, io.BytesIO(content), "who will leave?", None)
    assert found.value.kind == "not_csv"


def test_a_too_large_file_gives_too_large(client):
    big = io.BytesIO(b"a,b\n" + b"1,2\n" * 600_000)  # 2.4 MB, the limit is 1 MB
    with pytest.raises(AppError) as found:
        client.create_run("big.csv", big, "who will leave?", None)
    assert found.value.kind == "too_large"


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get_run(UNKNOWN),
        lambda c: c.events(UNKNOWN),
        lambda c: c.rounds(UNKNOWN),
        lambda c: c.confirm(UNKNOWN, {}),
        lambda c: c.decide_leaks(UNKNOWN, [], []),
        lambda c: c.cancel(UNKNOWN),
        lambda c: c.results(UNKNOWN),
        lambda c: c.report(UNKNOWN),
        lambda c: c.model_zip(UNKNOWN),
        lambda c: c.test_predictions(UNKNOWN),
        lambda c: c.predict(UNKNOWN, "new.csv", io.BytesIO(b"a\n1\n")),
        lambda c: c.get_run("not-a-run-id"),
    ],
)
def test_an_unknown_run_gives_not_found(client, call):
    with pytest.raises(AppError) as found:
        call(client)
    assert found.value.kind == "not_found"


def test_a_run_in_the_wrong_stage_gives_conflict(client, tmp_path):
    run = start(client, tmp_path)
    with pytest.raises(AppError) as found:
        client.confirm(run["id"], {})
    assert found.value.kind == "conflict"
    with pytest.raises(AppError) as found:
        client.results(run["id"])
    assert found.value.kind == "conflict"


def test_confirm_checks_the_answer_and_queues_the_run(client, settings, tmp_path):
    run = start(client, tmp_path)
    waiting(settings, run["id"])
    assert client.get_run(run["id"])["question"]["did_you_mean"] == "Did you mean renewed or y?"
    for answer in ({"target": "nope"}, {"colour": "red"}):
        with pytest.raises(AppError) as found:
            client.confirm(run["id"], answer)
        assert found.value.kind == "bad_answer" and found.value.message
    assert client.confirm(run["id"], {"target": "y"})["status"] == "queued"
    row = db.read_run(settings.database_path, run["id"])
    assert json.loads(row["answer_json"]) == {"target": "y"}


def test_cancel_ends_a_queued_run(client, tmp_path):
    run = start(client, tmp_path)
    assert client.cancel(run["id"])["status"] == "cancelled"


def test_the_local_client_says_when_the_api_is_not_running(tmp_path):
    settings = settings_for(tmp_path, api_url="http://127.0.0.1:9")  # nothing listens there
    with pytest.raises(AppError) as found:
        LocalClient(settings).get_run(UNKNOWN)
    assert found.value.kind == "offline"
    assert "127.0.0.1:9" in found.value.message


def test_app_mode_chooses_the_client(tmp_path):
    assert isinstance(make_client(settings_for(tmp_path, app_mode="demo")), DemoClient)
    assert isinstance(make_client(settings_for(tmp_path, app_mode="local")), LocalClient)


def test_the_app_command_listens_on_this_computer_only(monkeypatch, tmp_path):
    import subprocess

    from typer.testing import CliRunner

    from automl_agent import cli

    seen = []
    monkeypatch.setattr(cli, "get_settings", lambda: settings_for(tmp_path, max_upload_mb=7))
    monkeypatch.setattr(subprocess, "run", lambda args, **options: seen.append(args))
    result = CliRunner().invoke(cli.app, ["app", "--port", "8600"])
    assert result.exit_code == 0, result.output
    (args,) = seen
    assert args[1:4] == ["-m", "streamlit", "run"]
    assert args[4].endswith("streamlit_app.py") and cli.APP_FILE.is_file()
    options = dict(zip(args[5::2], args[6::2], strict=True))
    assert options == {
        "--server.address": "127.0.0.1",
        "--server.port": "8600",
        "--server.maxUploadSize": "7",
        "--browser.gatherUsageStats": "false",
        "--client.toolbarMode": "minimal",
    }
    assert "uv run automl api" in result.output and "uv run automl worker" in result.output


def test_the_streamlit_config_matches_the_app_command():
    import tomllib
    from pathlib import Path

    config_file = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    # Phase 11: no address or port, so Streamlit Community Cloud can choose its own. On
    # this computer `uv run automl app` passes 127.0.0.1 (tested above).
    assert "address" not in config["server"] and "port" not in config["server"]
    assert config["server"]["maxUploadSize"] == 10  # the public demo's limit
    assert config["browser"]["gatherUsageStats"] is False
    assert config["client"]["toolbarMode"] == "minimal"  # no toolbar, no Deploy button


def test_info_never_contains_a_key(tmp_path):
    settings = settings_for(tmp_path, gemini_api_key="secret-key-123", llm_provider="gemini")
    assert "secret-key-123" not in json.dumps(DemoClient(settings).info())


def test_the_app_command_says_that_demo_mode_starts_its_own_worker(tmp_path, monkeypatch):
    """Phase 11: demo mode needs no worker command (it was asked for in Phase 10)."""
    import subprocess

    from typer.testing import CliRunner

    from automl_agent import cli

    monkeypatch.setattr(cli, "get_settings", lambda: settings_for(tmp_path, app_mode="demo"))
    monkeypatch.setattr(subprocess, "run", lambda args, **options: None)
    result = CliRunner().invoke(cli.app, ["app"])
    assert result.exit_code == 0, result.output
    assert "starts its own single worker" in result.output
    assert "uv run automl worker" not in result.output
