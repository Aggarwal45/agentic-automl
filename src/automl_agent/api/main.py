"""The HTTP API (Phase 9). Start it with: uv run automl api, then open
http://127.0.0.1:8000/docs

The API only calls services/runs.py; the work itself is done by the worker
(uv run automl worker). The API listens on 127.0.0.1 only. It has no login, so never
open it to the internet.
"""

from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from automl_agent import __version__
from automl_agent.config import Settings, get_settings
from automl_agent.services import runs
from automl_agent.services.runs import LeakAnswer, RunView, TaskAnswer
from automl_agent.services.uploads import NotCsv, TooLarge, save_upload

FORM_EXTRA_BYTES = 1024 * 1024  # the query and the form's own lines, next to the file
# The report embeds its charts, so it needs nothing from outside, and no script may run.
REPORT_POLICY = "default-src 'none'; img-src data:; style-src 'unsafe-inline'"

app = FastAPI(
    title="Agentic AutoML API",
    version=__version__,
    description=(
        "Upload a CSV and a goal, confirm the task, follow the decision log, then get the "
        "report, the model and predictions. Start the worker too: `uv run automl worker`."
    ),
)


def api_settings() -> Settings:
    """The settings (tests replace this with app.dependency_overrides)."""
    return get_settings()


SettingsDep = Annotated[Settings, Depends(api_settings)]


class Event(BaseModel):
    id: int
    run_id: str
    time: str
    stage: str
    message: str
    details: dict | list | None


# ---------- errors in plain words ----------

ERROR_CODES = {
    runs.RunNotFound: 404,
    runs.RunConflict: 409,
    TooLarge: 413,
    NotCsv: 415,
    runs.BadAnswer: 422,
}


def _error_response(request: Request, error: Exception) -> JSONResponse:
    code = next(code for kind, code in ERROR_CODES.items() if isinstance(error, kind))
    return JSONResponse({"detail": str(error)}, status_code=code)


for _error in ERROR_CODES:
    app.add_exception_handler(_error, _error_response)


# ---------- a size limit while the upload arrives ----------


class UploadLimit:
    """Stops a POST whose body is larger than MAX_UPLOAD_MB, while it arrives.

    The form parser would otherwise first save the whole upload to a temporary file.
    A too-large Content-Length is refused before anything is read. Without one, the
    bytes are counted as they arrive, and the request stops at the limit.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        settings = scope["app"].dependency_overrides.get(api_settings, api_settings)()
        limit = int(settings.max_upload_mb * 1024 * 1024) + FORM_EXTRA_BYTES
        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            await _too_large(send, settings.max_upload_mb)
            return
        received, over, started = 0, False, False

        async def counted_receive():
            nonlocal received, over
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    over = True
                    raise TooLarge("The upload is too large.")
            return message

        async def guarded_send(message):
            nonlocal started
            if over:  # whatever the app answers, the client gets 413
                if message["type"] == "http.response.start" and not started:
                    started = True
                    await _too_large(send, settings.max_upload_mb)
                return
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counted_receive, guarded_send)
        except TooLarge:
            if not started:
                await _too_large(send, settings.max_upload_mb)


async def _too_large(send, max_mb: float) -> None:
    body = f'{{"detail": "The file is larger than the limit of {max_mb:g} MB."}}'.encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": 413, "headers": headers})
    await send({"type": "http.response.body", "body": body})


app.add_middleware(UploadLimit)


# ---------- endpoints ----------


@app.get("/health")
def health() -> dict:
    """A simple check that the API answers."""
    return {"status": "ok"}


@app.post("/runs", status_code=201)
def create_run(
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="A CSV file")],
    query: Annotated[str, Form(description="Your goal, e.g. 'predict who will leave'")],
    max_minutes: Annotated[
        float | None, Form(description="Optional: a shorter time limit than RUN_MAX_MINUTES")
    ] = None,
    auto_confirm: Annotated[
        bool,
        Form(description="Accept the proposed task and drop suspicious columns by itself"),
    ] = False,
) -> RunView:
    """Upload a CSV and a goal. Returns the run with its `id`."""
    folder = runs.uploads_folder(settings)
    path = save_upload(folder, file.filename or "", file.file, settings.max_upload_mb)
    return runs.create_run(
        settings,
        path,
        file.filename or "",
        query,
        max_minutes=max_minutes,
        auto_confirm=auto_confirm,
    )


@app.get("/runs/{run_id}")
def get_run(run_id: str, settings: SettingsDep) -> RunView:
    """Status, current stage, the question it waits for, and the scores."""
    return runs.get_run(settings, run_id)


@app.get("/runs/{run_id}/events")
def get_events(
    run_id: str,
    settings: SettingsDep,
    after: Annotated[int, Query(ge=0, description="Only events after this event id")] = 0,
) -> list[Event]:
    """The decision log, oldest first. Ask again with `after` for new lines only."""
    return runs.list_events(settings, run_id, after)


@app.post("/runs/{run_id}/confirm")
def confirm(run_id: str, answer: TaskAnswer, settings: SettingsDep) -> RunView:
    """Confirm the task with `{}`, or change any field (for example another target)."""
    return runs.confirm(settings, run_id, answer)


@app.post("/runs/{run_id}/leak-decision")
def leak_decision(run_id: str, answer: LeakAnswer, settings: SettingsDep) -> RunView:
    """Put every suspicious column in `keep` or `drop`."""
    return runs.decide_leaks(settings, run_id, answer)


@app.post("/runs/{run_id}/cancel")
def cancel(run_id: str, settings: SettingsDep) -> RunView:
    """Stop a run. A working run's process is stopped by the worker within a second."""
    return runs.cancel(settings, run_id)


@app.get("/runs/{run_id}/rounds")
def get_rounds(run_id: str, settings: SettingsDep) -> list[dict]:
    """The agent's rounds so far: CV score and whether each round was kept."""
    return runs.rounds(settings, run_id)


@app.get("/runs/{run_id}/results")
def get_results(run_id: str, settings: SettingsDep) -> dict:
    """Everything the app's Results screen shows (the report's values and charts)."""
    return runs.results(settings, run_id)


@app.get("/runs/{run_id}/test-predictions", response_class=Response)
def test_predictions(run_id: str, settings: SettingsDep) -> Response:
    """The test rows' true answers next to the model's answers, as a CSV file."""
    text = runs.test_predictions(settings, run_id)
    name = f"test_predictions_{run_id[:8]}.csv"
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return Response(text, media_type="text/csv", headers=headers)


@app.get("/runs/{run_id}/report", response_class=FileResponse)
def report(run_id: str, settings: SettingsDep) -> FileResponse:
    """The HTML report of a finished run."""
    path = runs.report_path(settings, run_id)
    headers = {"Content-Security-Policy": REPORT_POLICY}
    return FileResponse(path, media_type="text/html", headers=headers)


@app.get("/runs/{run_id}/model", response_class=Response)
def model(run_id: str, settings: SettingsDep) -> Response:
    """The model folder as a ZIP file (what predicting needs and the report, no data)."""
    content = runs.model_zip(settings, run_id)
    headers = {"Content-Disposition": f'attachment; filename="model_{run_id[:8]}.zip"'}
    return Response(content, media_type="application/zip", headers=headers)


@app.post("/runs/{run_id}/predict", response_class=Response)
def predict(
    run_id: str,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="A CSV file with new rows")],
) -> Response:
    """Predictions for every row of a new CSV file, in the same order, as a CSV file.
    Only this run's own saved model is used; a model file is never accepted."""
    runs.get_run(settings, run_id)  # an unknown run: 404 before the upload is saved
    folder = runs.uploads_folder(settings)
    path = save_upload(folder, file.filename or "", file.file, settings.max_upload_mb)
    text, _ = runs.predict(settings, run_id, path)
    headers = {"Content-Disposition": f'attachment; filename="predictions_{run_id[:8]}.csv"'}
    return Response(text, media_type="text/csv", headers=headers)
