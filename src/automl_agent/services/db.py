"""SQLite tables (section 6.6): llm_calls (Phase 6), rounds (Phase 7), runs and events
(Phase 9).

llm_calls: one row per LLM call: who, which model, how many tokens, how long and how
it ended. Never an API key, and never the prompt (it contains masked data samples).
rounds: one row per plan the agent trained: the plan, its fold scores, and whether it
became the best plan.
runs: one row per run started through the API or the worker (services/runs.py).
events: the decision log that the user sees, written while the run works.

Every connection uses WAL mode and a busy timeout: the API, the worker and the run's
child process write to the same file at the same time. The file is created on first use.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

MAX_ERROR_LENGTH = 300
BUSY_TIMEOUT_SECONDS = 10  # wait this long for another writer instead of failing at once


def connect(path: str | Path) -> sqlite3.Connection:
    """A connection with WAL mode, a busy timeout and rows as dictionaries.

    Use it as: with closing(connect(path)) as connection, connection: ...
    The second `connection` commits at the end of the block (or rolls back on an error).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")  # readers never block the writer
    connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_SECONDS * 1000}")
    return connection


def now_text() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


LLM_CALLS_TABLE = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    time TEXT NOT NULL,
    purpose TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    seconds REAL,
    status TEXT NOT NULL,
    error TEXT
)
"""


@dataclass
class LLMCall:
    run_id: str
    purpose: str  # understand_task, plan_cleaning, review_results, explain_results or check
    provider: str
    model: str
    prompt_version: str
    attempt: int
    input_tokens: int | None
    output_tokens: int | None
    seconds: float | None
    status: str  # ok, invalid, rate_limited, daily_limit, error, cache or budget
    error: str = ""


class CallLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def add(self, call: LLMCall) -> None:
        row = asdict(call) | {"time": now_text(), "error": call.error[:MAX_ERROR_LENGTH]}
        with closing(connect(self.path)) as connection, connection:
            connection.execute(LLM_CALLS_TABLE)
            _insert(connection, "llm_calls", row)


def read_calls(path: str | Path, run_id: str | None = None, last: int | None = None) -> list[dict]:
    """The logged calls, oldest first. Filtered by run, or only the last ones."""
    path = Path(path)
    if not path.is_file():
        return []
    query = "SELECT * FROM llm_calls"
    values: list = []
    if run_id is not None:
        query += " WHERE run_id = ?"
        values.append(run_id)
    query += " ORDER BY id DESC"
    if last is not None:
        query += " LIMIT ?"
        values.append(last)
    with closing(connect(path)) as connection:
        connection.execute(LLM_CALLS_TABLE)
        rows = [dict(row) for row in connection.execute(query, values)]
    return rows[::-1]


def _insert(connection: sqlite3.Connection, table: str, row: dict) -> int:
    names = ", ".join(row)
    marks = ", ".join(f":{name}" for name in row)
    cursor = connection.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", row)
    return cursor.lastrowid


# ---------- rounds of the agent loop (Phase 7) ----------

ROUNDS_TABLE = """
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    round_number INTEGER NOT NULL,
    plan_json TEXT NOT NULL,
    fold_scores_json TEXT NOT NULL,
    accepted INTEGER NOT NULL
)
"""


def add_round(
    path: str | Path,
    run_id: str,
    number: int,
    plan_json: str,
    fold_scores: list[float],
    accepted: bool,
) -> None:
    """Save one round. accepted: it became the best plan when it was trained."""
    row = {
        "run_id": run_id,
        "round_number": number,
        "plan_json": plan_json,
        "fold_scores_json": json.dumps(fold_scores),
        "accepted": int(accepted),
    }
    with closing(connect(path)) as connection, connection:
        connection.execute(ROUNDS_TABLE)
        _insert(connection, "rounds", row)


def read_rounds(path: str | Path, run_id: str) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    with closing(connect(path)) as connection:
        connection.execute(ROUNDS_TABLE)
        query = "SELECT * FROM rounds WHERE run_id = ? ORDER BY id"
        return [dict(row) for row in connection.execute(query, [run_id])]


# ---------- runs and events (Phase 9) ----------

RUNS_TABLE = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,
    next_stage TEXT,
    query TEXT NOT NULL,
    file_name TEXT NOT NULL,
    upload_path TEXT,
    run_dir TEXT,
    seed INTEGER NOT NULL,
    auto_confirm INTEGER NOT NULL DEFAULT 0,
    time_limit_seconds REAL NOT NULL,
    worked_seconds REAL NOT NULL DEFAULT 0,
    task_json TEXT,
    question_json TEXT,
    answer_json TEXT,
    state_json TEXT NOT NULL DEFAULT '{}',
    best_model TEXT,
    metric TEXT,
    cv_score REAL,
    test_score REAL,
    error TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    heartbeat_at TEXT
)
"""

EVENTS_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    time TEXT NOT NULL,
    stage TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT
)
"""


def run_tables(connection: sqlite3.Connection) -> sqlite3.Connection:
    connection.execute(RUNS_TABLE)
    connection.execute(EVENTS_TABLE)
    return connection


def open_runs(path: str | Path) -> sqlite3.Connection:
    """connect() with the runs and events tables ready."""
    return run_tables(connect(path))


def insert_run(path: str | Path, row: dict) -> None:
    with closing(open_runs(path)) as connection, connection:
        _insert(connection, "runs", row | {"created_at": now_text(), "updated_at": now_text()})


def read_run(path: str | Path, run_id: str) -> dict | None:
    with closing(open_runs(path)) as connection:
        row = connection.execute("SELECT * FROM runs WHERE id = ?", [run_id]).fetchone()
    return dict(row) if row else None


def update_run(
    path: str | Path, run_id: str, changes: dict, only_if: tuple[str, ...] | None = None
) -> bool:
    """Change columns of one run. only_if: change it only while its status is one of
    these (so a run that has just ended is never moved back). True if it was changed."""
    values = changes | {"updated_at": now_text(), "id": run_id}
    sets = ", ".join(f"{name} = :{name}" for name in values if name != "id")
    query = f"UPDATE runs SET {sets} WHERE id = :id"
    if only_if is not None:
        marks = ", ".join(f":status_{i}" for i in range(len(only_if)))
        query += f" AND status IN ({marks})"
        values |= {f"status_{i}": status for i, status in enumerate(only_if)}
    with closing(open_runs(path)) as connection, connection:
        return connection.execute(query, values).rowcount == 1


def add_event(
    path: str | Path, run_id: str, stage: str, message: str, details: dict | None = None
) -> None:
    row = {
        "run_id": run_id,
        "time": now_text(),
        "stage": stage,
        "message": message,
        "details_json": json.dumps(details, default=str) if details is not None else None,
    }
    with closing(open_runs(path)) as connection, connection:
        _insert(connection, "events", row)


def read_events(path: str | Path, run_id: str, after: int = 0) -> list[dict]:
    """The events of one run, oldest first. after: only events with a larger id."""
    query = "SELECT * FROM events WHERE run_id = ? AND id > ? ORDER BY id"
    with closing(open_runs(path)) as connection:
        rows = [dict(row) for row in connection.execute(query, [run_id, after])]
    for row in rows:
        details = row.pop("details_json")
        row["details"] = json.loads(details) if details else None
    return rows


def claim_run(path: str | Path, worker_id: str) -> dict | None:
    """Take the oldest queued run, in ONE transaction, so two workers never take the same
    run. BEGIN IMMEDIATE takes the write lock before reading: a second worker waits here
    and then sees that the run is no longer queued."""
    with closing(open_runs(path)) as connection:
        connection.isolation_level = None  # we write BEGIN and COMMIT ourselves
        connection.execute("BEGIN IMMEDIATE")
        try:
            row = connection.execute(
                "SELECT * FROM runs WHERE status = 'queued' ORDER BY created_at, id LIMIT 1"
            ).fetchone()
            if row is not None:
                connection.execute(
                    "UPDATE runs SET status = ?, worker_id = ?, heartbeat_at = ?, "
                    "cancel_requested = 0, updated_at = ? WHERE id = ?",
                    [row["next_stage"], worker_id, now_text(), now_text(), row["id"]],
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    return None if row is None else dict(row) | {"status": row["next_stage"]}


def runs_in(path: str | Path, statuses: tuple[str, ...]) -> list[dict]:
    marks = ", ".join("?" for _ in statuses)
    with closing(open_runs(path)) as connection:
        query = f"SELECT * FROM runs WHERE status IN ({marks}) ORDER BY created_at"
        return [dict(row) for row in connection.execute(query, list(statuses))]


# ---------- demo mode (Phase 11) ----------


def count_runs_since(path: str | Path, since: str, skip: tuple[str, ...] = ()) -> int:
    """How many runs were created at or after `since` (an ISO time like now_text()).
    skip: run IDs that do not count (the finished examples of the demo)."""
    with closing(open_runs(path)) as connection:
        rows = connection.execute("SELECT id FROM runs WHERE created_at >= ?", [since])
        return sum(1 for row in rows if row["id"] not in skip)


# Calls that were really sent to a provider. "budget" and "cache" calls were not.
SENT_STATUSES = ("ok", "invalid", "rate_limited", "daily_limit", "error")


def count_llm_calls_since(path: str | Path, since: str) -> int:
    path = Path(path)
    if not path.is_file():
        return 0
    marks = ", ".join("?" for _ in SENT_STATUSES)
    query = f"SELECT COUNT(*) FROM llm_calls WHERE time >= ? AND status IN ({marks})"
    with closing(connect(path)) as connection:
        connection.execute(LLM_CALLS_TABLE)
        return connection.execute(query, [since, *SENT_STATUSES]).fetchone()[0]


def insert_example(path: str | Path, run: dict, events: list[dict], rounds: list[dict]) -> bool:
    """Add a finished example run with its events and rounds, as they were saved.
    False (and nothing written) if a run with this ID is already there."""
    with closing(open_runs(path)) as connection, connection:
        connection.execute(ROUNDS_TABLE)
        found = connection.execute("SELECT 1 FROM runs WHERE id = ?", [run["id"]]).fetchone()
        if found:
            return False
        _insert(connection, "runs", run)
        for event in events:
            row = {k: v for k, v in event.items() if k not in ("id", "details")}
            row["details_json"] = (
                json.dumps(event["details"], default=str) if event.get("details") else None
            )
            _insert(connection, "events", row)
        for one in rounds:
            _insert(connection, "rounds", {k: v for k, v in one.items() if k != "id"})
    return True


def delete_run(path: str | Path, run_id: str) -> None:
    """Remove a run, its events and its rounds. The llm_calls log stays (no data in it)."""
    with closing(open_runs(path)) as connection, connection:
        connection.execute(ROUNDS_TABLE)
        for table in ("events", "rounds"):
            connection.execute(f"DELETE FROM {table} WHERE run_id = ?", [run_id])
        connection.execute("DELETE FROM runs WHERE id = ?", [run_id])
