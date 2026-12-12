"""All run logic of Phase 9. No FastAPI code: the API (api/main.py), the worker
(services/worker.py) and Phase 11's demo mode all call these functions.

A run is one row of the runs table. Its status is the stage of section 5 it is in now:

    queued -> profiling -> understanding -> awaiting_confirmation        (part A)
    queued -> cleaning -> splitting -> exploring -> [awaiting_leak_decision]
           -> training <-> reviewing -> tuning -> testing -> reporting -> done   (part B)
    any stage can also end in: failed, cancelled, not_supported

The worker takes a queued run and works on ONE part in a child process (work_on). When
the run needs the user, it is saved in a waiting stage and the child ends, so the worker
is free. The user's answer (confirm or decide_leaks) queues the run again, and part B
starts. After a leak decision, part B starts again from the beginning with the user's
choices: the same seed gives exactly the same split. The cleaning plan and the LLM's
decisions of the first attempt are saved in state_json, so no LLM call is repeated.
"""

import io
import json
import math
import re
import secrets
import shutil
import time
import zipfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from automl_agent.agent.default_plan import (
    cleaned_target,
    did_you_mean,
    task_for_column,
    with_user_choices,
)
from automl_agent.agent.loop import Agent
from automl_agent.agent.planner import Decision, Planner, PlanningError
from automl_agent.agent.providers import make_client as real_make_client
from automl_agent.agent.reporter import explainer
from automl_agent.agent.validator import check_task_against_data
from automl_agent.config import Settings
from automl_agent.data.cleaner import CleaningError
from automl_agent.data.explore import ExploreError
from automl_agent.data.loader import LoadError, load_csv
from automl_agent.data.profiler import DatasetProfile, profile_dataframe
from automl_agent.data.safe_csv import safe_table
from automl_agent.data.splitter import SplitError
from automl_agent.ml.evaluator import OPENED_FILE
from automl_agent.ml.export import ModelFileError
from automl_agent.ml.final_test import PREDICTIONS_FILE, FinalTestError
from automl_agent.ml.metrics import NAMES, shown
from automl_agent.ml.predict import PredictError, predict_file
from automl_agent.ml.report import app_view
from automl_agent.ml.run import SCORES_FILE, RunError, RunResult, run_file
from automl_agent.ml.target import PositiveLabelNeeded, TargetError, encode_target
from automl_agent.ml.train_run import DecisionsNeeded, TrainError
from automl_agent.ml.tuner import TuningError
from automl_agent.schemas import (
    ALLOWED_METRICS,
    CleaningPlan,
    Metric,
    ProblemType,
    SplitType,
    TaskSpec,
)
from automl_agent.services import db
from automl_agent.services.uploads import shown_name

STAGE_TEXT = {
    "queued": "Waiting for a worker.",
    "profiling": "Reading the file: column types, missing values and duplicates.",
    "understanding": "Working out the task from your goal: target, problem type and metric.",
    "awaiting_confirmation": "Waiting for you: confirm or change the task.",
    "cleaning": "Planning the cleaning of the data.",
    "splitting": "Cleaning the data, splitting the rows and locking the test set away.",
    "exploring": "EDA and leakage checks, on the training rows only.",
    "awaiting_leak_decision": "Waiting for you: keep or drop each suspicious column.",
    "training": "Training the models with cross-validation, on the same folds.",
    "reviewing": "The LLM reviews the results and may suggest changes.",
    "tuning": "Tuning the best 2 models on the same folds.",
    "testing": "Testing the winner once on the locked test set.",
    "reporting": "Writing the report and the explanation.",
    "done": "Finished.",
    "failed": "Stopped with an error.",
    "cancelled": "Cancelled.",
    "not_supported": "This goal is not supported.",
}
WORKING = (
    "profiling",
    "understanding",
    "cleaning",
    "splitting",
    "exploring",
    "training",
    "reviewing",
    "tuning",
    "testing",
    "reporting",
)
WAITING = ("awaiting_confirmation", "awaiting_leak_decision")
ENDED = ("done", "failed", "cancelled", "not_supported")
RUN_ID = re.compile(r"[0-9a-f]{32}")
MAX_QUERY_LENGTH = 2000
MAX_MESSAGE_LENGTH = 500
TIME_SHARE_FOR_RUN = 0.9  # the run's own firm budget; the worker kills the child at 100%
# Only what predicting needs, and the report. Never the data rows (train, test, oof).
MODEL_FILES = (
    "model.joblib",
    "winner.json",
    "columns.json",
    "target_mapping.json",
    "cleaning_plan.json",
    "task.json",
    "pipeline_plan.json",
    "versions.json",
    "report.html",
)
KNOWN_ERRORS = (
    LoadError,
    CleaningError,
    SplitError,
    ExploreError,
    TrainError,
    TuningError,
    TargetError,
    FinalTestError,
    ModelFileError,
    PlanningError,
)


class RunNotFound(LookupError):
    """No run with this ID."""


class RunConflict(ValueError):
    """The run is not in a stage where this action is possible."""


class BadAnswer(ValueError):
    """The user's request or answer cannot be used. The message says why."""


# ---------- what the user sends and sees ----------


class TaskAnswer(BaseModel):
    """The confirmation. Every field is optional: {} accepts the proposal as it is."""

    model_config = ConfigDict(extra="forbid")
    target: str | None = None
    problem_type: ProblemType | None = None
    metric: Metric | None = None
    positive_label: str | None = None
    split: SplitType | None = None
    split_column: str | None = None


class LeakAnswer(BaseModel):
    """Every suspicious column must be in exactly one of the two lists."""

    model_config = ConfigDict(extra="forbid")
    keep: list[str] = []
    drop: list[str] = []


class RunView(BaseModel):
    id: str
    status: str
    stage_text: str
    created_at: str
    updated_at: str
    shown_name: str  # the name the user gave; the upload itself has a random name
    query: str
    auto_confirm: bool
    time_limit_minutes: float
    worked_minutes: float
    question: dict | None  # what the run waits for, in awaiting_* stages
    task: dict | None  # the proposal while waiting for confirmation, then the task
    best_model: str | None
    metric: str | None
    cv_score: float | None
    test_score: float | None
    error: str | None
    cancel_requested: bool


def new_run_id() -> str:
    """128 random bits: a run ID cannot be guessed."""
    return secrets.token_hex(16)


def uploads_folder(settings: Settings) -> Path:
    return Path(settings.artifacts_dir) / "uploads"


def runs_folder(settings: Settings) -> Path:
    return Path(settings.artifacts_dir) / "runs"


# ---------- actions of the API (and of demo mode) ----------


def create_run(
    settings: Settings,
    upload: Path,
    original_name: str,
    query: str,
    *,
    max_minutes: float | None = None,
    auto_confirm: bool = False,
) -> RunView:
    """A new queued run for an uploaded file (saved with services/uploads.py)."""
    query = query.strip()
    problems = []
    if not query:
        problems.append("Write your goal in the query, for example 'predict who will leave'.")
    if len(query) > MAX_QUERY_LENGTH:
        problems.append(f"The query is too long: at most {MAX_QUERY_LENGTH} characters.")
    limit = settings.run_max_minutes
    if max_minutes is not None and not 0 < max_minutes <= limit:
        problems.append(f"max_minutes must be more than 0 and at most {limit} (RUN_MAX_MINUTES).")
    if problems:
        upload.unlink(missing_ok=True)
        raise BadAnswer(" ".join(problems))
    run_id = new_run_id()
    db.insert_run(
        settings.database_path,
        {
            "id": run_id,
            "status": "queued",
            "next_stage": "profiling",
            "query": query,
            "file_name": shown_name(original_name),
            "upload_path": str(upload),
            "seed": settings.random_seed,
            "auto_confirm": int(auto_confirm),
            "time_limit_seconds": 60 * (max_minutes or limit),
        },
    )
    auto = " The proposal will be accepted automatically (auto_confirm)." if auto_confirm else ""
    _event(
        settings, run_id, "queued", f"Run created for the file '{shown_name(original_name)}'.{auto}"
    )
    return get_run(settings, run_id)


def get_run(settings: Settings, run_id: str) -> RunView:
    row = _row(settings, run_id)
    return RunView(
        id=row["id"],
        status=row["status"],
        stage_text=STAGE_TEXT.get(row["status"], ""),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        shown_name=row["file_name"],
        query=row["query"],
        auto_confirm=bool(row["auto_confirm"]),
        time_limit_minutes=round(row["time_limit_seconds"] / 60, 2),
        worked_minutes=round(row["worked_seconds"] / 60, 2),
        question=_json(row["question_json"]),
        task=_json(row["task_json"]),
        best_model=row["best_model"],
        metric=row["metric"],
        cv_score=row["cv_score"],
        test_score=row["test_score"],
        error=row["error"],
        cancel_requested=bool(row["cancel_requested"]),
    )


def list_events(settings: Settings, run_id: str, after: int = 0) -> list[dict]:
    """The decision log, oldest first. after: only events newer than this event id."""
    _row(settings, run_id)
    return db.read_events(settings.database_path, run_id, after)


def confirm(settings: Settings, run_id: str, answer: TaskAnswer) -> RunView:
    """Confirm or change the task. Cheap checks here; the data checks run in the worker,
    which asks again (awaiting_confirmation, with the problems) if they fail."""
    row = _row(settings, run_id)
    _require(row, "awaiting_confirmation", "a confirmation")
    question = _json(row["question_json"]) or {}
    proposal = question.get("proposal") or {}
    problems = []
    for name in (answer.target, answer.split_column):
        if name is not None and name not in question.get("columns", []):
            problems.append(f"'{name}' is not a column of the file.")
    target = answer.target or proposal.get("target")
    if target is None:
        problems.append("Choose the column to predict: give 'target'.")
    classes = question.get("positive_classes")
    if classes and target == proposal.get("target"):
        if answer.positive_label is None:
            listed = ", ".join(f"'{c}'" for c in classes)
            problems.append(f"Choose the positive class with 'positive_label': one of {listed}.")
        elif answer.positive_label not in classes:
            problems.append(f"positive_label must be one of the classes: {', '.join(classes)}.")
    if problems:
        raise BadAnswer(" ".join(problems))
    given = answer.model_dump(exclude_none=True)
    changes = ", ".join(f"{k} = {v}" for k, v in given.items())
    message = f"You confirmed the task with: {changes}." if given else "You accepted the task."
    _queue_again(settings, row, "awaiting_confirmation", {"answer_json": json.dumps(given)})
    _event(settings, run_id, "awaiting_confirmation", message, given)
    return get_run(settings, run_id)


def decide_leaks(settings: Settings, run_id: str, answer: LeakAnswer) -> RunView:
    row = _row(settings, run_id)
    _require(row, "awaiting_leak_decision", "a leak decision")
    asked = set((_json(row["question_json"]) or {}).get("columns", {}))
    keep, drop = set(answer.keep), set(answer.drop)
    problems = []
    if keep & drop:
        problems.append(f"Kept and dropped at the same time: {', '.join(sorted(keep & drop))}.")
    if (keep | drop) - asked:
        problems.append(f"Not a suspicious column: {', '.join(sorted((keep | drop) - asked))}.")
    if asked - (keep | drop):
        missing = ", ".join(sorted(asked - (keep | drop)))
        problems.append(f"Decide for every suspicious column. Missing: {missing}.")
    if problems:
        raise BadAnswer(" ".join(problems))
    state = _json(row["state_json"]) | {"keep": sorted(keep), "drop": sorted(drop)}
    _queue_again(settings, row, "awaiting_leak_decision", {"state_json": json.dumps(state)})
    message = f"You chose: keep {sorted(keep) or 'none'}, drop {sorted(drop) or 'none'}."
    _event(settings, run_id, "awaiting_leak_decision", message, answer.model_dump())
    return get_run(settings, run_id)


def cancel(settings: Settings, run_id: str) -> RunView:
    """A queued or waiting run ends at once. A working run: the worker stops its process."""
    row = _row(settings, run_id)
    status = row["status"]
    if status in ENDED:
        raise RunConflict(f"The run has already ended ({status}).")
    if status in WORKING:
        db.update_run(settings.database_path, run_id, {"cancel_requested": 1}, only_if=WORKING)
        _event(settings, run_id, status, "Cancel asked: the worker stops the run's process.")
    elif db.update_run(
        settings.database_path,
        run_id,
        {"status": "cancelled", "question_json": None},
        only_if=("queued", *WAITING),
    ):
        _event(settings, run_id, "cancelled", "Cancelled by you. Nothing more will run.")
        delete_upload(row)
    return get_run(settings, run_id)


def report_path(settings: Settings, run_id: str) -> Path:
    row = _row(settings, run_id)
    path = _run_dir(settings, row) / "report.html"
    if row["status"] != "done" or not path.is_file():
        raise RunConflict(f"The report is not ready: the run is '{row['status']}'.")
    return path


def model_zip(settings: Settings, run_id: str) -> bytes:
    """The model folder as a ZIP: what predicting needs and the report, no data rows."""
    row = _row(settings, run_id)
    if row["status"] != "done":
        raise RunConflict(f"The model is not ready: the run is '{row['status']}'.")
    folder = _run_dir(settings, row)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in MODEL_FILES:
            if (folder / name).is_file():
                archive.write(folder / name, f"{run_id}/{name}")
    return buffer.getvalue()


def predict(settings: Settings, run_id: str, upload: Path) -> tuple[str, int]:
    """Predict every row of an uploaded CSV with this run's own saved model.

    The model is loaded only from the run folder this app wrote (its SHA-256 is checked).
    New rows are cleaned with the saved cleaning plan and keep their order. Returns
    (CSV text in which no cell can run as a spreadsheet formula, number of rows).
    """
    try:
        row = _row(settings, run_id)
        if row["status"] != "done":
            raise RunConflict(f"The model is not ready: the run is '{row['status']}'.")
        result = predict_file(
            _run_dir(settings, row),
            upload,
            max_mb=settings.max_upload_mb,
            max_rows=settings.max_rows,
        )
    except (LoadError, CleaningError, PredictError) as error:
        raise BadAnswer(str(error)) from None
    finally:
        upload.unlink(missing_ok=True)
    return safe_table(result.table).to_csv(index=False), len(result.table)


def results(settings: Settings, run_id: str) -> dict:
    """Phase 10: everything the Results screen shows, from the saved run files only.

    The same values and charts as the report (ml/report.py), plus the columns the model
    needs (for the Predict form). NaN becomes None, so the result is valid JSON.
    """
    row = _row(settings, run_id)
    if row["status"] != "done":
        raise RunConflict(f"The results are not ready: the run is '{row['status']}'.")
    folder = _run_dir(settings, row)
    view = app_view(folder)
    for key, name in (
        ("columns", "columns.json"),
        ("cleaning_plan", "cleaning_plan.json"),
        ("cleaning_log", "cleaning_log.json"),
    ):
        path = folder / name
        view[key] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return _json_safe(view)


def rounds(settings: Settings, run_id: str) -> list[dict]:
    """The agent's rounds so far, from the rounds table (Phase 7): one dict per round with
    its CV score as people read it and whether it was kept. Round 0 is the default plan."""
    row = _row(settings, run_id)
    task = _json(row["task_json"]) or {}
    metric = task.get("metric")
    found = []
    for r in db.read_rounds(settings.database_path, run_id):
        folds = json.loads(r["fold_scores_json"])
        score = shown(metric, sum(folds) / len(folds)) if folds and metric else None
        found.append(
            {
                "number": r["round_number"],
                "made_by": "default plan" if r["round_number"] == 0 else "LLM",
                "score": score,
                "kept": bool(r["accepted"]),
                "trained": bool(folds),
            }
        )
    return found


def test_predictions(settings: Settings, run_id: str) -> str:
    """The test rows' true answers next to the model's answers, as safe CSV text.

    Read from the predictions saved at the one test: the test set is not opened again.
    """
    row = _row(settings, run_id)
    if row["status"] != "done":
        raise RunConflict(f"The predictions are not ready: the run is '{row['status']}'.")
    folder = _run_dir(settings, row)
    saved = pd.read_parquet(folder / PREDICTIONS_FILE)
    classes = json.loads((folder / "target_mapping.json").read_text(encoding="utf-8"))["classes"]
    table = saved[["actual", "predicted"]].copy()
    for code, label in enumerate(classes):
        if f"p{code}" in saved.columns:
            table[f"chance of {label}"] = saved[f"p{code}"].round(4)
    table.insert(0, "row", saved.index)
    return safe_table(table).to_csv(index=False)


# ---------- for the worker ----------


def claim_next(settings: Settings, worker_id: str) -> dict | None:
    """Take the oldest queued run (one transaction: two workers never take the same run)."""
    row = db.claim_run(settings.database_path, worker_id)
    if row is not None:
        _event(settings, row["id"], row["status"], "A worker started on this run.")
    return row


def heartbeat(settings: Settings, run_id: str, worker_id: str) -> None:
    query = "UPDATE runs SET heartbeat_at = ? WHERE id = ? AND worker_id = ?"
    with closing(db.open_runs(settings.database_path)) as connection, connection:
        connection.execute(query, [db.now_text(), run_id, worker_id])


def add_worked(settings: Settings, run_id: str, seconds: float) -> None:
    query = "UPDATE runs SET worked_seconds = worked_seconds + ? WHERE id = ?"
    with closing(db.open_runs(settings.database_path)) as connection, connection:
        connection.execute(query, [seconds, run_id])


def stop_run(settings: Settings, run_id: str, status: str, message: str) -> bool:
    """The worker ended a working run (cancel, time limit, crash). False if it had
    already ended or started waiting by itself."""
    changes = {"status": status, "error": message if status == "failed" else None}
    if not db.update_run(settings.database_path, run_id, changes, only_if=WORKING):
        return False
    _event(settings, run_id, status, message)
    delete_upload(_row(settings, run_id))
    return True


def fail_stale(settings: Settings, owner_alive, max_age_seconds: float) -> list[str]:
    """Mark as failed the working runs whose worker is gone.

    A run counts as stale only if BOTH its heartbeat is old AND its worker is not alive
    (owner_alive(worker_id) is False). A worker that was asleep (a laptop that wakes up)
    still holds its lock, so its runs are never touched.
    """
    failed = []
    for row in db.runs_in(settings.database_path, WORKING):
        if _age_seconds(row["heartbeat_at"]) <= max_age_seconds or owner_alive(row["worker_id"]):
            continue
        message = (
            f"The worker stopped during stage '{row['status']}' (last sign of life at "
            f"{row['heartbeat_at']}). The run cannot go on. Start a new run."
        )
        if stop_run(settings, row["id"], "failed", message):
            failed.append(row["id"])
    return failed


def work_on(settings: Settings, run_id: str, make_client=None, run_options=None) -> None:
    """The child process: one part of one run. Never raises: an error fails the run."""
    job = Job(settings, run_id, make_client or real_make_client, run_options or {})
    try:
        if job.row["status"] == "profiling":
            job.understand()
        else:
            job.build_and_train()
    except KNOWN_ERRORS as error:
        job.end("failed", _short(f"The run stopped: {error}"))
    except Exception as error:  # the worker must always learn how the run ended
        job.end("failed", _short(f"Unexpected error ({type(error).__name__}): {error}"))


class Job:
    """One part of one run, in the child process."""

    def __init__(self, settings: Settings, run_id: str, make_client, run_options: dict):
        self.settings = settings
        self.run_id = run_id
        self.row = _row(settings, run_id)
        self.state = _json(self.row["state_json"]) or {}
        self.run_options = run_options
        self.started = time.monotonic()
        self.client = make_client(settings, run_id=run_id, seed=self.row["seed"], use_cache=True)
        # The LLM limits count for the whole run, over both parts.
        self.client.budget.calls = self.state.get("llm_calls", 0)
        self.client.budget.tokens = self.state.get("llm_tokens", 0)
        self.planner = Planner(self.client, self.row["query"], settings.llm_max_input_tokens)
        self.planner.decisions = [Decision(**d) for d in self.state.get("decisions", [])]
        self.data = None
        self.profile: DatasetProfile | None = None

    # ---------- part A: profiling and understanding ----------

    def understand(self) -> None:
        self.load()
        self.stage("understanding")
        if not self.client.enabled:
            self.event("No LLM is used (LLM_PROVIDER=none): built-in rules decide.")
        try:
            task = self.planner.understand(self.profile, self.data)
        except PlanningError as error:
            task = None
            self.event(_short(str(error).replace("--target COLUMN", "'target'")))
        self.save_state()
        if task is not None and not task.supported:
            self.update(task_json=task.model_dump_json())
            self.end(
                "not_supported",
                "This goal is not supported. Version 1 predicts one column of a table: two "
                f"classes, more classes, or a number. Nothing was trained. Reason: {task.reason}",
            )
            return
        self.update(task_json=task.model_dump_json() if task else None)
        question = self.task_question(task, [])
        if self.row["auto_confirm"] and question["can_accept"]:
            self.event("The proposal was accepted automatically (auto_confirm).", question)
            self.update(answer_json="{}")
            self.build_and_train()
            return
        if self.row["auto_confirm"]:
            self.event("auto_confirm cannot accept this alone: your answer is needed.")
        self.wait("awaiting_confirmation", question)

    def load(self, stage: bool = True) -> None:
        """Read and profile the uploaded file (again in part B: nothing is kept in memory
        while the run waits for the user)."""
        if stage:
            self.stage("profiling")
        loaded = load_csv(
            self.row["upload_path"],
            max_mb=self.settings.max_upload_mb,
            max_rows=self.settings.max_rows,
        )
        self.data = loaded.data
        self.profile = profile_dataframe(
            loaded.data, encoding=loaded.encoding, separator=loaded.separator, notes=loaded.notes
        )
        if stage:
            self.event(f"{self.profile.rows:,} rows and {self.profile.n_columns} columns.")

    def task_question(self, task: TaskSpec | None, problems: list[str]) -> dict:
        """What the user sees in awaiting_confirmation."""
        columns = [c.name for c in self.profile.columns]
        classes = self.positive_classes(task) if task else None
        question = {
            "kind": "confirm",
            "proposal": task.model_dump() if task else None,
            "decided_by": self.who_decided(),
            "did_you_mean": did_you_mean(task) if task and task.alternatives else None,
            "choices": [task.target, *task.alternatives] if task and task.alternatives else None,
            "positive_classes": classes,
            "columns": columns,
            "problems": problems,
            "can_accept": task is not None and not classes and not problems,
        }
        question["message"] = _confirm_text(task, question)
        return question

    def positive_classes(self, task: TaskSpec) -> list[str] | None:
        """The classes to choose from, if the positive class is not clear yet."""
        if task.problem_type != "binary" or task.positive_label is not None:
            return None
        try:
            encode_target(cleaned_target(task.target, self.profile, self.data), "binary")
        except PositiveLabelNeeded as needed:
            return needed.classes
        except TargetError:
            return None  # the data check names the problem
        return None

    def who_decided(self) -> str:
        found = [d for d in self.planner.decisions if d.step == "understand_task"]
        if not found:
            return "nobody yet"
        last = found[-1]
        if last.source in {"default", "user"}:
            return {"default": "built-in rules", "user": "you"}[last.source]
        return f"{last.source} ({last.model})"

    # ---------- part B: from cleaning to the report ----------

    def build_and_train(self) -> None:
        if self.data is None:
            self.load(stage=False)
        self.stage("cleaning")
        task = self.final_task()
        if task is None:
            return
        plan = self.cleaning_plan(task.target)
        self.remove_first_attempt()
        self.update(run_dir=str(self.run_dir()))
        state = self.state
        agent = Agent(
            self.client,
            self.row["query"],
            self.settings.llm_max_input_tokens,
            self.settings.agent_max_llm_rounds,
            database=self.settings.database_path,
            on_start=self.planner.save,
            on_event=self.agent_event,
        )
        options = {name: getattr(task, name) for name in _TASK_FIELDS}
        try:
            result = run_file(
                self.row["upload_path"],
                task.target,
                seed=self.row["seed"],
                max_mb=self.settings.max_upload_mb,
                max_rows=self.settings.max_rows,
                time_limit_seconds=max(TIME_SHARE_FOR_RUN * self.seconds_left(), 1.0),
                artifacts_dir=self.settings.artifacts_dir,
                run_id=self.run_id,
                query=self.row["query"],
                shown_name=self.row["file_name"],
                cleaning_plan=plan,
                improve=agent.improve,
                explainer=explainer(self.client, self.row["query"]),
                on_stage=self.stage,
                keep=state.get("keep", []),
                drop=state.get("drop", []),
                auto_drop_asked=bool(self.row["auto_confirm"]),
                auto_drop_by="auto_confirm",
                task_reason=task.reason,
                task_confidence=task.confidence,
                **options,
                **self.run_options,
            )
        except DecisionsNeeded as needed:
            self.save_state()
            self.needs_decisions(task, needed)
            return
        self.save_state()
        self.finished(result)

    def final_task(self) -> TaskSpec | None:
        """The proposal with the user's answer. None: the user is asked again."""
        text = self.row["task_json"]
        proposal = TaskSpec.model_validate_json(text) if text else None
        answer = TaskAnswer.model_validate(_json(self.row["answer_json"]) or {})
        try:
            task = self.apply_answer(proposal, answer)
        except ValueError as error:
            self.ask_again(proposal, [str(error)])
            return None
        problems = check_task_against_data(task, self.profile, self.data)
        if problems or self.positive_classes(task):
            self.ask_again(task, problems)
            return None
        self.update(task_json=task.model_dump_json(), answer_json="{}")
        self.event(f"Task: predict '{task.target}' ({task.problem_type}), metric {task.metric}.")
        return task

    def apply_answer(self, proposal: TaskSpec | None, answer: TaskAnswer) -> TaskSpec:
        """The same rules as the command line: another target gets the usual settings
        for that column, then the user's own choices win."""
        target = answer.target or (proposal.target if proposal else None)
        if target is None:
            raise ValueError("Choose the column to predict: give 'target'.")
        task = proposal
        if proposal is None or target != proposal.target:
            was = f" instead of '{proposal.target}'" if proposal else ""
            reason = f"You chose '{target}'{was}."
            task = task_for_column(target, self.profile, self.data, 1.0, reason)
            if proposal and proposal.metric_quote:
                if proposal.metric in ALLOWED_METRICS[task.problem_type]:
                    quote = proposal.metric_quote
                    task = task.model_copy(
                        update={"metric": proposal.metric, "metric_quote": quote}
                    )
            self.planner.user_task()
        return with_user_choices(task, answer.model_dump(exclude={"target"}))

    def ask_again(self, task: TaskSpec | None, problems: list[str]) -> None:
        self.update(task_json=task.model_dump_json() if task else None, answer_json=None)
        question = self.task_question(task, problems)
        self.wait("awaiting_confirmation", question)

    def cleaning_plan(self, target: str) -> CleaningPlan:
        """Saved after the first attempt, so a second attempt asks the LLM nothing new."""
        if self.state.get("cleaning_target") == target:
            return CleaningPlan.model_validate(self.state["cleaning_plan"])
        plan = self.planner.cleaning_plan(self.profile, self.data, target)
        self.state |= {"cleaning_target": target, "cleaning_plan": plan.model_dump()}
        self.save_state()
        last = self.planner.decisions[-1]
        who = "built-in default" if last.source == "default" else f"{last.source} ({last.model})"
        self.event(f"Cleaning plan made by: {who}.", {"steps": len(plan.steps)})
        return plan

    def remove_first_attempt(self) -> None:
        """After a leak decision, part B runs again in a clean folder with the same seed,
        which gives exactly the same split. A folder whose test set was opened is never
        deleted: the run stops instead."""
        folder = self.run_dir()
        if not folder.exists():
            return
        if (folder / OPENED_FILE).exists():
            raise RunError(
                "The test set of this run was already opened, so its folder is kept and "
                "the run cannot start again. Start a new run."
            )
        shutil.rmtree(folder)
        self.event(
            "The folder of the first attempt was removed (its test set was never opened). "
            "The split is made again with the same seed, so it is exactly the same."
        )

    def needs_decisions(self, task: TaskSpec, needed: DecisionsNeeded) -> None:
        if needed.positive_classes:
            self.ask_again(task, ["Choose the positive class (positive_label)."])
            return
        columns = needed.leak_columns
        question = {
            "kind": "leak_decision",
            "columns": columns,
            "message": "These columns may give away the answer. Put each one in 'keep' or "
            "'drop'. Drop a column that is only known after the event you predict.",
        }
        self.wait("awaiting_leak_decision", question)

    def finished(self, result: RunResult) -> None:
        metric = result.trained.task.metric
        winner = json.loads((result.run_dir / "winner.json").read_text(encoding="utf-8"))
        scores_file = result.run_dir / SCORES_FILE
        scores = (
            json.loads(scores_file.read_text(encoding="utf-8")) if scores_file.is_file() else {}
        )
        cv = shown(metric, winner["cv_mean_final"])
        self.update(
            best_model=result.winner.model,
            metric=metric,
            cv_score=cv,
            test_score=scores.get("shown"),
        )
        if result.trained.dropped and self.row["auto_confirm"]:
            names = ", ".join(result.trained.dropped)
            self.event(f"Suspicious columns dropped automatically (auto_confirm): {names}.")
        for problem in result.problems:
            self.event(f"Problem: {problem}")
        test = scores.get("shown")
        test_text = f", test {test:.4f}" if test is not None else ""
        self.end(
            "done",
            f"Done. Winner: {result.winner.model}. {NAMES[metric]}: CV {cv:.4f}{test_text}.",
        )

    # ---------- small helpers ----------

    def run_dir(self) -> Path:
        return runs_folder(self.settings) / self.run_id

    def seconds_left(self) -> float:
        used = self.row["worked_seconds"] + time.monotonic() - self.started
        return self.row["time_limit_seconds"] - used

    def stage(self, name: str) -> None:
        """A new stage starts: shown in the status and in the decision log."""
        db.update_run(self.settings.database_path, self.run_id, {"status": name}, only_if=WORKING)
        self.event(STAGE_TEXT[name], stage=name)

    def agent_event(self, stage: str, message: str) -> None:
        db.update_run(self.settings.database_path, self.run_id, {"status": stage}, only_if=WORKING)
        self.event(message, stage=stage)

    def event(self, message: str, details: dict | None = None, stage: str | None = None) -> None:
        stage = stage or db.read_run(self.settings.database_path, self.run_id)["status"]
        _event(self.settings, self.run_id, stage, message, details)

    def update(self, **changes) -> None:
        db.update_run(self.settings.database_path, self.run_id, changes)
        self.row |= changes

    def save_state(self) -> None:
        self.state |= {
            "decisions": [d.model_dump() for d in self.planner.decisions],
            "llm_calls": self.client.budget.calls,
            "llm_tokens": self.client.budget.tokens,
        }
        self.update(state_json=json.dumps(self.state))

    def wait(self, status: str, question: dict) -> None:
        """Save the question and end this part: the worker is free until the user answers."""
        changes = {"status": status, "question_json": json.dumps(question)}
        if db.update_run(self.settings.database_path, self.run_id, changes, only_if=WORKING):
            self.event(question["message"], question, stage=status)

    def end(self, status: str, message: str) -> None:
        changes = {
            "status": status,
            "question_json": None,
            "error": message if status == "failed" else None,
        }
        if db.update_run(self.settings.database_path, self.run_id, changes, only_if=WORKING):
            self.event(message, stage=status)
            delete_upload(self.row)


_TASK_FIELDS = ("problem_type", "split", "split_column", "metric", "positive_label")


def _confirm_text(task: TaskSpec | None, question: dict) -> str:
    if task is None:
        return 'Which column should be predicted? Confirm with {"target": "<column>"}.'
    text = (
        f"I think you want to predict '{task.target}' ({task.problem_type}), measured with "
        f"{NAMES[task.metric]}. Send {{}} to accept, or change any field."
    )
    if question["did_you_mean"]:
        text = f"{question['did_you_mean']} {text}"
    if question["positive_classes"]:
        listed = ", ".join(f"'{c}'" for c in question["positive_classes"])
        text += f" Also choose the positive class (positive_label): {listed}."
    if question["problems"]:
        text += " Problems: " + " ".join(question["problems"])
    return text


def delete_upload(row: dict) -> None:
    """The uploaded copy is not needed once the run has ended (the run folder keeps
    what the model needs)."""
    if row.get("upload_path"):
        Path(row["upload_path"]).unlink(missing_ok=True)


def _row(settings: Settings, run_id: str) -> dict:
    """The run, or RunNotFound. A malformed ID is treated like an unknown one."""
    row = db.read_run(settings.database_path, run_id) if RUN_ID.fullmatch(run_id) else None
    if row is None:
        raise RunNotFound("No run with this ID.")
    return row


def _require(row: dict, status: str, what: str) -> None:
    if row["status"] != status:
        raise RunConflict(f"The run is '{row['status']}': it is not waiting for {what}.")


def _queue_again(settings: Settings, row: dict, waiting: str, changes: dict) -> None:
    changes |= {"status": "queued", "next_stage": "cleaning", "question_json": None}
    if not db.update_run(settings.database_path, row["id"], changes, only_if=(waiting,)):
        raise RunConflict("The run changed in the meantime. Read it again.")


def _run_dir(settings: Settings, row: dict) -> Path:
    """The run folder, always made from the ID in the database, never from the request."""
    return runs_folder(settings) / row["id"]


def _event(settings: Settings, run_id: str, stage: str, message: str, details=None) -> None:
    db.add_event(settings.database_path, run_id, stage, message, details)


def _json(text: str | None):
    return json.loads(text) if text else None


def _json_safe(value):
    """NaN and infinity are not valid JSON: they become None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return value


def _short(text: str) -> str:
    return text if len(text) <= MAX_MESSAGE_LENGTH else text[: MAX_MESSAGE_LENGTH - 3] + "..."


def _age_seconds(time_text: str | None) -> float:
    if not time_text:
        return float("inf")
    return (datetime.now(UTC) - datetime.fromisoformat(time_text)).total_seconds()
