"""SQLite tracing (section 6.6). Phase 6 adds the llm_calls table, Phase 7 rounds.

llm_calls: one row per LLM call: who, which model, how many tokens, how long and how
it ended. Never an API key, and never the prompt (it contains masked data samples).
rounds: one row per plan the agent trained: the plan, its fold scores, and whether it
became the best plan. The file is created on the first row.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

MAX_ERROR_LENGTH = 300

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
        row = asdict(call) | {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "error": call.error[:MAX_ERROR_LENGTH],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(LLM_CALLS_TABLE)
            names = ", ".join(row)
            marks = ", ".join(f":{name}" for name in row)
            connection.execute(f"INSERT INTO llm_calls ({names}) VALUES ({marks})", row)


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
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(LLM_CALLS_TABLE)
        rows = [dict(row) for row in connection.execute(query, values)]
    return rows[::-1]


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(ROUNDS_TABLE)
        names = ", ".join(row)
        marks = ", ".join(f":{name}" for name in row)
        connection.execute(f"INSERT INTO rounds ({names}) VALUES ({marks})", row)


def read_rounds(path: str | Path, run_id: str) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(ROUNDS_TABLE)
        query = "SELECT * FROM rounds WHERE run_id = ? ORDER BY id"
        return [dict(row) for row in connection.execute(query, [run_id])]
