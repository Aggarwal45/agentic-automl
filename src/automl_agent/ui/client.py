"""One small interface between the screens and the runs.

- LocalClient (APP_MODE=local) calls the API (uv run automl api) over HTTP.
- DemoClient (APP_MODE=demo) calls services/runs.py directly, without an API.

Both have the same methods, return the same plain dicts and raise only AppError, so the
screens never know which one they use. The work itself is always done by a worker.
"""

from typing import BinaryIO

import httpx
from pydantic import ValidationError

from automl_agent.agent.providers import chosen_providers
from automl_agent.config import Settings
from automl_agent.services import demo, runs
from automl_agent.services.uploads import NotCsv, TooLarge, save_upload

TIMEOUT_SECONDS = 60  # an upload of a big file can take a while
# AppError.kind for each HTTP status code of the API
KIND_FOR_STATUS = {404: "not_found", 409: "conflict", 413: "too_large", 415: "not_csv"}
KIND_FOR_ERROR = {
    runs.RunNotFound: "not_found",
    runs.RunConflict: "conflict",
    TooLarge: "too_large",
    NotCsv: "not_csv",
    runs.BadAnswer: "bad_answer",
    demo.DemoBusy: "busy",
}


class AppError(Exception):
    """Something the user can act on. kind: not_found, conflict, too_large, not_csv,
    bad_answer, busy (demo), offline or error. The message is the server's own explanation."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def info(settings: Settings) -> dict:
    """What the screens may show about the setup. Never a key.

    provider: every AI service a run may really send data to: LLM_PROVIDER and
    LLM_FALLBACK (the fallback is used even when LLM_PROVIDER=none). "none" if neither.
    """
    used = chosen_providers(settings)
    return {
        "mode": settings.app_mode,
        "provider": " and ".join(used) if used else "none",
        "max_upload_mb": settings.max_upload_mb,
        "max_minutes": settings.run_max_minutes,
        "max_rows": settings.max_rows,
        "runs_per_day": demo.RUNS_PER_DAY if settings.app_mode == "demo" else None,
    }


class DemoClient:
    """Calls services/runs.py in this process (no API).

    With APP_MODE=demo (Phase 11) a new run is refused while another one works or after
    20 runs today (services/demo.py). examples: the finished example runs (id, title,
    goal, credit) that the Start screen offers.
    """

    def __init__(self, settings: Settings, examples: list[dict] | None = None):
        self.settings = settings
        self.example_runs = examples or []

    def info(self) -> dict:
        return info(self.settings)

    def examples(self) -> list[dict]:
        return self.example_runs

    def create_run(self, name: str, data: BinaryIO, query: str, max_minutes: float | None):
        def create():
            if self.settings.app_mode == "demo":
                ids = tuple(e["id"] for e in self.example_runs)
                demo.check_can_start(self.settings, ids)  # before the upload is saved
            folder = runs.uploads_folder(self.settings)
            path = save_upload(folder, name, data, self.settings.max_upload_mb)
            view = runs.create_run(self.settings, path, name, query, max_minutes=max_minutes)
            return view.model_dump()

        return self._call(create)

    def get_run(self, run_id: str) -> dict:
        return self._call(lambda: runs.get_run(self.settings, run_id).model_dump())

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        return self._call(lambda: runs.list_events(self.settings, run_id, after))

    def rounds(self, run_id: str) -> list[dict]:
        return self._call(lambda: runs.rounds(self.settings, run_id))

    def confirm(self, run_id: str, answer: dict) -> dict:
        def send():
            checked = runs.TaskAnswer.model_validate(answer)
            return runs.confirm(self.settings, run_id, checked).model_dump()

        return self._call(send)

    def decide_leaks(self, run_id: str, keep: list[str], drop: list[str]) -> dict:
        answer = runs.LeakAnswer(keep=keep, drop=drop)
        return self._call(lambda: runs.decide_leaks(self.settings, run_id, answer).model_dump())

    def cancel(self, run_id: str) -> dict:
        return self._call(lambda: runs.cancel(self.settings, run_id).model_dump())

    def results(self, run_id: str) -> dict:
        return self._call(lambda: runs.results(self.settings, run_id))

    def report(self, run_id: str) -> bytes:
        return self._call(lambda: runs.report_path(self.settings, run_id).read_bytes())

    def model_zip(self, run_id: str) -> bytes:
        return self._call(lambda: runs.model_zip(self.settings, run_id))

    def test_predictions(self, run_id: str) -> str:
        return self._call(lambda: runs.test_predictions(self.settings, run_id))

    def predict(self, run_id: str, name: str, data: BinaryIO) -> str:
        def send():
            runs.get_run(self.settings, run_id)  # an unknown run: nothing is saved
            folder = runs.uploads_folder(self.settings)
            path = save_upload(folder, name, data, self.settings.max_upload_mb)
            return runs.predict(self.settings, run_id, path)[0]

        return self._call(send)

    @staticmethod
    def _call(action):
        try:
            return action()
        except ValidationError as error:
            raise AppError("bad_answer", _validation_text(error.errors())) from None
        except tuple(KIND_FOR_ERROR) as error:
            kind = next(k for e, k in KIND_FOR_ERROR.items() if isinstance(error, e))
            raise AppError(kind, str(error)) from None


class LocalClient:
    """Calls the API. http: an httpx.Client (tests pass FastAPI's TestClient)."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.settings = settings
        self.http = http or httpx.Client(base_url=settings.api_url, timeout=TIMEOUT_SECONDS)

    def info(self) -> dict:
        return info(self.settings)

    def examples(self) -> list[dict]:
        return []  # the finished examples are part of the public demo only

    def create_run(self, name: str, data: BinaryIO, query: str, max_minutes: float | None):
        form = {"query": query}
        if max_minutes is not None:
            form["max_minutes"] = str(max_minutes)
        files = {"file": (name, data, "text/csv")}
        return self._send("POST", "/runs", files=files, data=form).json()

    def get_run(self, run_id: str) -> dict:
        return self._send("GET", f"/runs/{run_id}").json()

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        return self._send("GET", f"/runs/{run_id}/events", params={"after": after}).json()

    def rounds(self, run_id: str) -> list[dict]:
        return self._send("GET", f"/runs/{run_id}/rounds").json()

    def confirm(self, run_id: str, answer: dict) -> dict:
        return self._send("POST", f"/runs/{run_id}/confirm", json=answer).json()

    def decide_leaks(self, run_id: str, keep: list[str], drop: list[str]) -> dict:
        body = {"keep": keep, "drop": drop}
        return self._send("POST", f"/runs/{run_id}/leak-decision", json=body).json()

    def cancel(self, run_id: str) -> dict:
        return self._send("POST", f"/runs/{run_id}/cancel").json()

    def results(self, run_id: str) -> dict:
        return self._send("GET", f"/runs/{run_id}/results").json()

    def report(self, run_id: str) -> bytes:
        return self._send("GET", f"/runs/{run_id}/report").content

    def model_zip(self, run_id: str) -> bytes:
        return self._send("GET", f"/runs/{run_id}/model").content

    def test_predictions(self, run_id: str) -> str:
        return self._send("GET", f"/runs/{run_id}/test-predictions").text

    def predict(self, run_id: str, name: str, data: BinaryIO) -> str:
        files = {"file": (name, data, "text/csv")}
        return self._send("POST", f"/runs/{run_id}/predict", files=files).text

    def _send(self, method: str, path: str, **options) -> httpx.Response:
        try:
            response = self.http.request(method, path, **options)
        except httpx.TransportError:
            raise AppError(
                "offline", f"The app cannot reach the API at {self.settings.api_url}."
            ) from None
        if response.status_code < 400:
            return response
        kind = KIND_FOR_STATUS.get(response.status_code, "bad_answer")
        if response.status_code >= 500:
            kind = "error"
        raise AppError(kind, _detail(response))


def make_client(settings: Settings) -> LocalClient | DemoClient:
    return DemoClient(settings) if settings.app_mode == "demo" else LocalClient(settings)


def _detail(response: httpx.Response) -> str:
    """The API's own explanation: {"detail": text} or FastAPI's list of field errors."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return f"The API answered with code {response.status_code}."
    if isinstance(detail, list):
        return _validation_text(detail)
    return str(detail)


def _validation_text(errors: list[dict]) -> str:
    parts = []
    for e in errors:
        where = ".".join(str(p) for p in e.get("loc", []) if p != "body")
        parts.append(f"{where}: {e.get('msg', '')}" if where else str(e.get("msg", "")))
    return "; ".join(parts)
