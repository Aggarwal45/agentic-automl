"""Phase 9: the API, without the worker. Uploads, unknown IDs, answers and cancel.

No LLM is called here, and the real .env is never read.
"""

import io
import json

import pytest
from fastapi.testclient import TestClient

from automl_agent import cli
from automl_agent.api.main import api_settings, app
from automl_agent.services import db, runs
from automl_agent.services.uploads import NotCsv, TooLarge, save_upload
from tests.run_helpers import churn_csv, settings_for

UNKNOWN = "0" * 32


@pytest.fixture
def settings(tmp_path):
    values = settings_for(tmp_path, max_upload_mb=1)
    app.dependency_overrides[api_settings] = lambda: values
    yield values
    app.dependency_overrides.clear()


@pytest.fixture
def client(settings) -> TestClient:
    return TestClient(app)


def uploads(settings) -> list:
    folder = runs.uploads_folder(settings)
    return sorted(folder.iterdir()) if folder.exists() else []


def start(client, tmp_path, name="churn.csv", **form) -> dict:
    content = churn_csv(tmp_path / "data").read_bytes()
    data = {"query": "who will leave?"} | form
    response = client.post("/runs", files={"file": (name, content, "text/csv")}, data=data)
    assert response.status_code == 201, response.text
    return response.json()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_a_new_run_is_queued_with_a_random_id_and_a_random_file_name(client, settings, tmp_path):
    run = start(client, tmp_path, name="../../my data.csv")
    assert run["status"] == "queued" and len(run["id"]) == 32
    int(run["id"], 16)  # hex only
    assert run["shown_name"] == "my data.csv"  # shown only, never used as a path
    assert "file_name" not in run
    (saved,) = uploads(settings)
    assert saved.parent == runs.uploads_folder(settings)
    assert "my data" not in saved.name and saved.suffix == ".csv"
    events = client.get(f"/runs/{run['id']}/events").json()
    assert "Run created" in events[0]["message"]


def test_two_runs_never_get_the_same_id(client, tmp_path):
    assert start(client, tmp_path)["id"] != start(client, tmp_path)["id"]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("data.xlsx", b"PK\x03\x04 an Excel file"),
        ("model.joblib", b"\x80\x04\x95 a saved model"),
        ("data.csv", b"PK\x03\x04\x00\x00 a ZIP file renamed to .csv"),
        ("empty.csv", b""),
    ],
)
def test_only_csv_files_are_accepted(client, settings, name, content):
    response = client.post("/runs", files={"file": (name, content)}, data={"query": "x"})
    assert response.status_code == 415
    assert "CSV" in response.json()["detail"] or "empty" in response.json()["detail"]
    assert uploads(settings) == []


def test_a_utf16_csv_with_a_bom_is_accepted(client):
    content = "x,y\n1,a\n".encode("utf-16")
    response = client.post("/runs", files={"file": ("u.csv", content)}, data={"query": "y"})
    assert response.status_code == 201


def test_a_too_large_file_is_refused_and_nothing_is_kept(client, settings):
    big = b"x,y\n" + b"1,2\n" * 600_000  # 2.4 MB, the limit is 1 MB
    response = client.post("/runs", files={"file": ("big.csv", big)}, data={"query": "y"})
    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]
    assert uploads(settings) == []


def test_a_file_just_over_the_limit_is_stopped_while_it_is_copied(client, settings):
    """The body fits the request limit (file + 1 MB for the form), the file does not."""
    big = b"x,y\n" + b"1,2\n" * 300_000  # 1.2 MB
    response = client.post("/runs", files={"file": ("big.csv", big)}, data={"query": "y"})
    assert response.status_code == 413
    assert uploads(settings) == []


def test_a_body_without_content_length_is_counted_while_it_arrives(client, settings):
    def chunks():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.csv"\r\n\r\n'
        for _ in range(40):
            yield b"1,2\n" * 25_000  # 100 KB at a time, 4 MB in all

    headers = {"content-type": "multipart/form-data; boundary=b"}
    response = client.post("/runs", content=chunks(), headers=headers)
    assert response.status_code == 413
    assert uploads(settings) == []


def test_bad_form_values_are_refused_and_the_upload_is_deleted(client, settings, tmp_path):
    content = churn_csv(tmp_path).read_bytes()
    for data in ({"query": "  "}, {"query": "y", "max_minutes": "999"}):
        response = client.post("/runs", files={"file": ("c.csv", content)}, data=data)
        assert response.status_code == 422, data
    assert uploads(settings) == []


@pytest.mark.parametrize("run_id", [UNKNOWN, "abc", "..%2F..%2Fetc", "A" * 32])
def test_an_unknown_run_id_gives_404_everywhere(client, run_id):
    for method, path, body in [
        ("get", "", None),
        ("get", "/events", None),
        ("post", "/confirm", {}),
        ("post", "/leak-decision", {}),
        ("post", "/cancel", None),
        ("get", "/report", None),
        ("get", "/model", None),
    ]:
        response = client.request(method.upper(), f"/runs/{run_id}{path}", json=body)
        assert response.status_code == 404, (path, response.text)
        # "../../etc" matches no route at all, so the router itself answers 404
        expected = "Not Found" if "%2F" in run_id else "No run with this ID."
        assert response.json()["detail"] == expected
    response = client.post(f"/runs/{run_id}/predict", files={"file": ("n.csv", b"x\n1\n")})
    assert response.status_code == 404


def test_answers_in_the_wrong_stage_give_409(client, tmp_path):
    run_id = start(client, tmp_path)["id"]
    assert client.post(f"/runs/{run_id}/confirm", json={}).status_code == 409
    assert client.post(f"/runs/{run_id}/leak-decision", json={}).status_code == 409
    assert client.get(f"/runs/{run_id}/report").status_code == 409
    assert client.get(f"/runs/{run_id}/model").status_code == 409
    response = client.post(f"/runs/{run_id}/predict", files={"file": ("n.csv", b"x\n1\n")})
    assert response.status_code == 409


def test_predict_never_accepts_a_model_file(client, tmp_path):
    run_id = start(client, tmp_path)["id"]
    response = client.post(
        f"/runs/{run_id}/predict", files={"file": ("model.joblib", b"\x80\x04\x95\x00")}
    )
    assert response.status_code == 415


def waiting(settings, run_id, status, question) -> None:
    """Put a run in a waiting stage, as the worker would."""
    changes = {"status": status, "question_json": json.dumps(question)}
    db.update_run(settings.database_path, run_id, changes)


CONFIRM = {
    "kind": "confirm",
    "proposal": {"target": "renewed"},
    "columns": ["x", "renewed", "y", "status"],
    "positive_classes": ["left", "stayed"],
}


def test_confirm_checks_the_answer_then_queues_the_run(client, settings, tmp_path):
    run_id = start(client, tmp_path)["id"]
    waiting(settings, run_id, "awaiting_confirmation", CONFIRM)
    for body, words in [
        ({"target": "nope"}, "'nope' is not a column"),
        ({"positive_label": "maybe"}, "must be one of the classes"),
        ({}, "Choose the positive class"),
        ({"metric": "accuracy_score"}, ""),  # not a metric name: Pydantic refuses it
        ({"colour": "red"}, ""),  # unknown field
    ]:
        response = client.post(f"/runs/{run_id}/confirm", json=body)
        assert response.status_code == 422, body
        assert words in json.dumps(response.json())
    response = client.post(f"/runs/{run_id}/confirm", json={"target": "y"})
    assert response.status_code == 200
    run = response.json()
    assert run["status"] == "queued" and run["question"] is None
    row = db.read_run(settings.database_path, run_id)
    assert row["next_stage"] == "cleaning" and json.loads(row["answer_json"]) == {"target": "y"}
    events = client.get(f"/runs/{run_id}/events").json()
    assert "target = y" in events[-1]["message"]


def test_the_positive_class_of_the_proposal_can_be_given(client, settings, tmp_path):
    run_id = start(client, tmp_path)["id"]
    waiting(settings, run_id, "awaiting_confirmation", CONFIRM)
    response = client.post(f"/runs/{run_id}/confirm", json={"positive_label": "left"})
    assert response.status_code == 200


def test_a_leak_decision_needs_every_suspicious_column_once(client, settings, tmp_path):
    run_id = start(client, tmp_path)["id"]
    question = {"kind": "leak_decision", "columns": {"a": ["why"], "b": ["why"]}}
    waiting(settings, run_id, "awaiting_leak_decision", question)
    for body, words in [
        ({"keep": ["a"]}, "Missing: b"),
        ({"keep": ["a", "b"], "drop": ["b"]}, "same time: b"),
        ({"keep": ["a"], "drop": ["b", "c"]}, "Not a suspicious column: c"),
    ]:
        response = client.post(f"/runs/{run_id}/leak-decision", json=body)
        assert response.status_code == 422, body
        assert words in response.json()["detail"]
    response = client.post(f"/runs/{run_id}/leak-decision", json={"keep": ["a"], "drop": ["b"]})
    assert response.json()["status"] == "queued"
    state = json.loads(db.read_run(settings.database_path, run_id)["state_json"])
    assert state["keep"] == ["a"] and state["drop"] == ["b"]


def test_cancel_a_queued_run_at_once_and_delete_its_upload(client, settings, tmp_path):
    run_id = start(client, tmp_path)["id"]
    assert len(uploads(settings)) == 1
    assert client.post(f"/runs/{run_id}/cancel").json()["status"] == "cancelled"
    assert uploads(settings) == []
    assert client.post(f"/runs/{run_id}/cancel").status_code == 409  # already ended


def test_cancel_a_working_run_asks_the_worker(client, settings, tmp_path):
    run_id = start(client, tmp_path)["id"]
    db.update_run(settings.database_path, run_id, {"status": "training"})
    run = client.post(f"/runs/{run_id}/cancel").json()
    assert run["status"] == "training" and run["cancel_requested"] is True


def test_the_api_command_listens_on_this_computer_only(monkeypatch):
    import uvicorn
    from typer.testing import CliRunner

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: seen.update(options))
    result = CliRunner().invoke(cli.app, ["api", "--port", "8123"])
    assert result.exit_code == 0, result.output
    assert seen == {"host": "127.0.0.1", "port": 8123}
    assert "--host" not in CliRunner().invoke(cli.app, ["api", "--help"]).output


@pytest.mark.parametrize("name", ["", "data", "../", "data.csv.exe", "folder.csv/x"])
def test_a_file_name_without_csv_at_the_end_is_refused(tmp_path, name):
    with pytest.raises(NotCsv):
        save_upload(tmp_path, name, io.BytesIO(b"x,y\n1,2\n"), max_mb=1)
    assert list(tmp_path.iterdir()) == []


def test_save_upload_stops_at_the_limit_while_copying(tmp_path):
    class Endless(io.RawIOBase):
        reads = 0

        def read(self, size=-1):
            self.reads += 1
            return b"1,2\n" * 1000  # never ends

    source = Endless()
    with pytest.raises(TooLarge):
        save_upload(tmp_path, "a.csv", source, max_mb=1)
    assert source.reads < 300  # it stopped soon after 1 MB, not at the end of the stream
    assert list(tmp_path.iterdir()) == []
