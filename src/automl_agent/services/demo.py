"""Demo mode (Phase 11): the public app on Streamlit Community Cloud. APP_MODE=demo.

Community Cloud runs only one Streamlit app, so there is no API: the screens call
services/runs.py directly (ui/client.DemoClient). Streamlit starts exactly ONE worker for
all visitors (start, called once by ui/common.py). Each run still works in its own child
process, so the 3-minute limit really stops it.

Limits that keep the free app alive: 10 MB files, 20,000 rows, 3 minutes per run, one run
at a time, 20 runs a day and 300 LLM calls a day for all visitors together. When the LLM
calls are used up, runs use the built-in default plan and say so.

Privacy: the app may lose its files at any restart, and visitors are told to download
their results. Uploads are deleted when a run ends. Then the data rows (train, test and
out-of-fold files) are deleted too; only what the results, report, model ZIP and Predict
need is kept. Visitor runs older than 24 hours are deleted. The finished examples in
demo_runs/ are never deleted.
"""

import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psutil

from automl_agent.agent.limits import RunBudget
from automl_agent.agent.providers import make_client as real_make_client
from automl_agent.config import Settings
from automl_agent.data.splitter import ROW_FILES
from automl_agent.ml.run import OOF_FILE
from automl_agent.services import db, runs
from automl_agent.services.uploads import save_upload
from automl_agent.services.worker import Worker
from automl_agent.ui.samples import SAMPLES

MAX_UPLOAD_MB = 10
MAX_ROWS = 20_000
MAX_MINUTES = 3
RUNS_PER_DAY = 20
LLM_CALLS_PER_DAY = 300
WAITING_MAX_MINUTES = 30  # a run waiting longer for the visitor's answer is cancelled
KEEP_RUNS_HOURS = 24
MAX_PEAK_GB = 2.0  # make-demo-runs fails above this (Community Cloud allows about 2.7 GB)

EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "demo_runs"
EXAMPLE_FILE = "example.json"
# Only these samples may become examples: made-up data, and Wine (CC BY 4.0)
SHAREABLE_FILES = {sample.file_name: key for key, sample in SAMPLES.items()}
# The rows of the data. Not needed once a run has ended.
DATA_ROW_FILES = (*ROW_FILES, OOF_FILE)  # train and test (splitter.py), out-of-fold


class DemoBusy(RuntimeError):
    """The demo cannot start a run now. The message says why and what to do."""


def demo_settings(settings: Settings) -> Settings:
    """The settings with the demo limits. A lower limit from the settings stays."""
    return settings.model_copy(
        update={
            "app_mode": "demo",
            "max_upload_mb": min(settings.max_upload_mb, MAX_UPLOAD_MB),
            "max_rows": min(settings.max_rows, MAX_ROWS),
            "run_max_minutes": min(settings.run_max_minutes, MAX_MINUTES),
        }
    )


def today_start() -> str:
    """Midnight (UTC) of today, written like db.now_text()."""
    midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.isoformat(timespec="seconds")


# ---------- before a run starts ----------


def check_can_start(settings: Settings, examples: tuple[str, ...] = ()) -> None:
    """One run at a time and 20 runs a day. Raises DemoBusy otherwise."""
    if db.runs_in(settings.database_path, ("queued", *runs.WORKING)):
        raise DemoBusy(
            f"Another visitor's run is working right now. The demo runs one at a time, "
            f"each for at most {MAX_MINUTES} minutes. Try again in a few minutes."
        )
    if db.count_runs_since(settings.database_path, today_start(), examples) >= RUNS_PER_DAY:
        raise DemoBusy(
            f"The demo has reached its limit of {RUNS_PER_DAY} runs today. It starts again "
            "after midnight (UTC)."
        )


# ---------- the daily LLM limit ----------


def llm_calls_today(settings: Settings) -> int:
    return db.count_llm_calls_since(settings.database_path, today_start())


@dataclass
class DailyBudget(RunBudget):
    """The usual limits of one run, plus the demo's limit of LLM calls a day for all
    visitors together (counted in the llm_calls table)."""

    database: str = ""
    per_day: int = LLM_CALLS_PER_DAY

    def problem(self, reserved_tokens: int) -> str | None:
        if db.count_llm_calls_since(self.database, today_start()) >= self.per_day:
            return (
                f"the demo's limit of {self.per_day} LLM calls a day for all visitors "
                "(it starts again after midnight UTC)"
            )
        return super().problem(reserved_tokens)


def with_daily_cap(client, settings: Settings, run_id: str):
    """Give the client the daily limit. If it is already reached, the run says so."""
    client.budget = DailyBudget(
        client.budget.max_calls, client.budget.max_tokens, database=str(settings.database_path)
    )
    if client.enabled and llm_calls_today(settings) >= LLM_CALLS_PER_DAY:
        row = db.read_run(settings.database_path, run_id)
        db.add_event(
            settings.database_path,
            run_id,
            row["status"] if row else "queued",
            f"The demo has used its {LLM_CALLS_PER_DAY} LLM calls for today, so this run "
            "uses the built-in default plan and rules instead of the AI.",
        )
    return client


def capped_client(settings: Settings, *, run_id: str, seed: int, use_cache: bool):
    """The worker's LLM client in demo mode (runs in the run's child process)."""
    client = real_make_client(settings, run_id=run_id, seed=seed, use_cache=use_cache)
    return with_daily_cap(client, settings, run_id)


# ---------- tidying: uploads, data rows and old runs ----------


def expire_waiting(settings: Settings, max_minutes: float = WAITING_MAX_MINUTES) -> list[str]:
    """Cancel runs that waited too long for the visitor's answer, and delete their upload."""
    expired = []
    for row in db.runs_in(settings.database_path, runs.WAITING):
        if _age_seconds(row["updated_at"]) <= 60 * max_minutes:
            continue
        changes = {"status": "cancelled", "question_json": None}
        if db.update_run(settings.database_path, row["id"], changes, only_if=runs.WAITING):
            db.add_event(
                settings.database_path,
                row["id"],
                "cancelled",
                f"The run waited more than {max_minutes:g} minutes for an answer, so the demo "
                "cancelled it and deleted the uploaded file.",
            )
            runs.delete_upload(row)
            expired.append(row["id"])
    return expired


def remove_data_rows(settings: Settings, keep: tuple[str, ...] = ()) -> None:
    """Delete the data rows of every ended visitor run. The results stay."""
    for row in db.runs_in(settings.database_path, runs.ENDED):
        if row["id"] in keep:
            continue
        runs.delete_upload(row)
        folder = runs.runs_folder(settings) / row["id"]
        for name in DATA_ROW_FILES:
            (folder / name).unlink(missing_ok=True)


def remove_old_runs(
    settings: Settings, keep: tuple[str, ...] = (), max_hours: float = KEEP_RUNS_HOURS
) -> list[str]:
    """Delete visitor runs (folder, upload and database rows) older than max_hours.
    A run that is still working or waiting is never deleted."""
    removed = []
    for row in db.runs_in(settings.database_path, runs.ENDED):
        if row["id"] in keep or _age_seconds(row["created_at"]) <= 3600 * max_hours:
            continue
        shutil.rmtree(runs.runs_folder(settings) / row["id"], ignore_errors=True)
        runs.delete_upload(row)
        db.delete_run(settings.database_path, row["id"])
        removed.append(row["id"])
    return removed


def remove_orphan_uploads(settings: Settings) -> None:
    """At start only: delete uploads that no living run uses (left by a crash)."""
    folder = runs.uploads_folder(settings)
    if not folder.is_dir():
        return
    living = db.runs_in(settings.database_path, ("queued", *runs.WORKING, *runs.WAITING))
    used = {Path(r["upload_path"]).resolve() for r in living if r["upload_path"]}
    for path in folder.iterdir():
        if path.is_file() and path.resolve() not in used:
            path.unlink(missing_ok=True)


def tidy(settings: Settings, keep: tuple[str, ...] = ()) -> None:
    expire_waiting(settings)
    remove_data_rows(settings, keep)
    remove_old_runs(settings, keep)


# ---------- the one worker ----------


def run_worker(
    settings: Settings,
    stop: threading.Event,
    keep: tuple[str, ...] = (),
    make_client=capped_client,
    run_options: dict | None = None,
) -> None:
    """The demo's worker loop: tidy up, then work on one queued run (if any)."""
    worker = Worker(settings, make_client=make_client, run_options=run_options)
    try:
        while not stop.is_set():
            tidy(settings, keep)
            if worker.work_once() is None:
                stop.wait(worker.poll_seconds)
        tidy(settings, keep)
    finally:
        worker.close()


@dataclass
class Demo:
    examples: list[dict]
    stop: threading.Event
    thread: threading.Thread


def start(settings: Settings, examples_dir: Path = EXAMPLES_DIR, **worker_options) -> Demo:
    """Install the examples and start the one worker thread. Call it once per server."""
    examples = install_examples(settings, examples_dir)
    remove_orphan_uploads(settings)
    stop = threading.Event()
    keep = tuple(e["id"] for e in examples)
    thread = threading.Thread(
        target=run_worker,
        args=(settings, stop, keep),
        kwargs=worker_options,
        name="automl-demo-worker",
        daemon=True,  # ends with the app
    )
    thread.start()
    return Demo(examples, stop, thread)


# ---------- finished examples ----------


def read_examples(folder: Path = EXAMPLES_DIR) -> list[dict]:
    """The examples in demo_runs/, as saved by export_example."""
    if not folder.is_dir():
        return []
    found = []
    for path in sorted(folder.glob(f"*/{EXAMPLE_FILE}")):
        found.append(json.loads(path.read_text(encoding="utf-8")) | {"folder": path.parent})
    return found


def install_examples(settings: Settings, folder: Path = EXAMPLES_DIR) -> list[dict]:
    """Copy each example into the run folders and the database. Safe to call twice.
    Returns id, title, goal and credit of each one, for the Start screen."""
    installed = []
    for example in read_examples(folder):
        run = example["run"]
        if not runs.RUN_ID.fullmatch(run["id"]):
            continue
        target = runs.runs_folder(settings) / run["id"]
        if not target.exists():
            shutil.copytree(example["folder"] / "files", target)
        events = _read_list(example["folder"] / "events.json")
        rounds = _read_list(example["folder"] / "rounds.json")
        db.insert_example(settings.database_path, run, events, rounds)
        installed.append(
            {
                "id": run["id"],
                "title": example["title"],
                "goal": run["query"],
                "credit": example.get("credit"),
            }
        )
    return installed


def export_example(settings: Settings, run_id: str, out: Path = EXAMPLES_DIR) -> Path:
    """Save a finished run of a shareable sample as an example: demo_runs/<sample>/."""
    row = db.read_run(settings.database_path, run_id) if runs.RUN_ID.fullmatch(run_id) else None
    if row is None:
        raise runs.RunNotFound("No run with this ID.")
    if row["status"] != "done":
        raise runs.RunConflict(f"Only a finished run can be an example: it is '{row['status']}'.")
    key = SHAREABLE_FILES.get(row["file_name"])
    if key is None:
        raise runs.BadAnswer(
            f"'{row['file_name']}' is not one of the shareable samples "
            f"({', '.join(SHAREABLE_FILES)}). Other data never goes into Git."
        )
    target = Path(out) / key
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(runs.runs_folder(settings) / run_id, target / "files")
    for name in DATA_ROW_FILES:
        (target / "files" / name).unlink(missing_ok=True)
    hidden = ("upload_path", "run_dir", "worker_id", "heartbeat_at")
    run = row | {name: None for name in hidden}
    sample = SAMPLES[key]
    example = {"title": sample.title, "credit": sample.credit, "sample": key, "run": run}
    _write(target / EXAMPLE_FILE, example)
    _write(target / "events.json", db.read_events(settings.database_path, run_id))
    _write(target / "rounds.json", db.read_rounds(settings.database_path, run_id))
    return target


# ---------- peak memory (make-demo-runs) ----------


@dataclass
class PeakMemory:
    """Measures the memory of this process and all its child processes together, every
    half second, and keeps the highest total. Use it as: with PeakMemory() as peak: ..."""

    every_seconds: float = 0.5
    peak_bytes: int = 0
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def __enter__(self) -> "PeakMemory":
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *error) -> None:
        self._stop.set()
        self._thread.join()

    def _watch(self) -> None:
        me = psutil.Process()
        while True:
            self.peak_bytes = max(self.peak_bytes, total_memory(me))
            if self._stop.wait(self.every_seconds):
                return

    @property
    def peak_gb(self) -> float:
        return self.peak_bytes / 1024**3


def total_memory(process: psutil.Process) -> int:
    """Resident memory of a process and all its children (bytes)."""
    total = 0
    for one in [process, *process.children(recursive=True)]:
        try:
            total += one.memory_info().rss
        except psutil.Error:  # a child that just ended
            pass
    return total


# ---------- make-demo-runs: build the examples ----------


@dataclass
class Built:
    sample: str
    run_id: str
    status: str
    minutes: float
    peak_gb: float
    problems: list[str]


def build_examples(
    settings: Settings,
    out: Path = EXAMPLES_DIR,
    samples: tuple[str, ...] = tuple(SAMPLES),
    make_client=capped_client,
    run_options: dict | None = None,
) -> list[Built]:
    """Run each sample in demo settings, one at a time, measuring time and peak memory.
    Only if every run is done, fast enough and small enough are they exported to `out`."""
    settings = demo_settings(settings)
    worker = Worker(settings, make_client=make_client, run_options=run_options)
    try:
        built = [_build_one(settings, worker, key) for key in samples]
    finally:
        worker.close()
    if not any(b.problems for b in built):
        for b in built:
            export_example(settings, b.run_id, out)
    return built


def _build_one(settings: Settings, worker: Worker, key: str) -> Built:
    sample = SAMPLES[key]
    upload = save_upload(
        runs.uploads_folder(settings), sample.file_name, sample.file(), settings.max_upload_mb
    )
    run = runs.create_run(settings, upload, sample.file_name, sample.goal, auto_confirm=True)
    started = time.monotonic()
    with PeakMemory() as peak:
        worker.work_until_idle()
    minutes = (time.monotonic() - started) / 60
    view = runs.get_run(settings, run.id)
    problems = []
    if view.status != "done":
        problems.append(f"the run ended as '{view.status}': {view.error or view.stage_text}")
    if minutes > MAX_MINUTES:
        problems.append(f"it took {minutes:.1f} minutes (the demo allows {MAX_MINUTES})")
    if peak.peak_gb > MAX_PEAK_GB:
        problems.append(f"it used {peak.peak_gb:.2f} GB (keep it below {MAX_PEAK_GB:g} GB)")
    return Built(key, run.id, view.status, minutes, peak.peak_gb, problems)


# ---------- small helpers ----------


def _age_seconds(time_text: str | None) -> float:
    if not time_text:
        return float("inf")
    return (datetime.now(UTC) - datetime.fromisoformat(time_text)).total_seconds()


def _read_list(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def hours_ago(hours: float) -> str:
    """An ISO time `hours` ago, written like db.now_text() (used by the tests)."""
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat(timespec="seconds")
