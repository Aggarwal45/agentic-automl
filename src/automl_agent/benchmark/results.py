"""The benchmark results CSV: one row per (dataset, seed, tool), written as soon as a run
ends. A benchmark that stops can therefore continue: finished runs are skipped.

A lock file holding the process ID stops a second benchmark from running at the same
time (they would share the CPU and make the time limits unfair).
"""

import csv
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

RESULTS_FILE = Path("benchmarks/results/results.csv")
LOCK_FILE = Path("artifacts/benchmark/benchmark.lock")

OVER_LIMIT = 1.10  # a run that takes more than its limit plus 10% is flagged
FIRM = "firm"  # ours, second batch: firm limit, clock started before loading the CSV
# ours now: firm limit, clock started after loading, cleaning and the split, like AutoGluon
FIRM_FROM_SPLIT = "firm, from the split"
SOFT_OLD = "soft (old)"  # ours, first batch: tuning could end late, the final fit came on top
AUTOGLUON_OWN = "AutoGluon's own"

COLUMNS = [
    "dataset",
    "seed",
    "tool",
    "status",  # ok, failed, or deferred (planned for a later phase)
    "metric",
    "score",  # higher is better (errors are negative)
    "score_shown",  # the normal value, for example RMSE 0.47
    "dummy_score",
    "dummy_shown",
    "cv_score",  # ours: winner's CV mean. AutoGluon: its own validation score
    "cv_spread",  # ours: standard deviation over the folds
    "time_limit_seconds",
    "seconds",  # the whole row: for AutoGluon also preparing its input files
    "tool_seconds",  # real seconds of the tool itself. Ours: the run. AutoGluon: fit + predict
    "over_limit",  # yes when tool_seconds is more than the limit plus 10%
    "limit_kind",  # how the limit was kept: firm, soft (old), or AutoGluon's own
    "model",  # ours: the winner. AutoGluon: its best model
    "preset",  # AutoGluon's preset ("" for ours)
    "seed_setting",
    "n_train",
    "n_test",
    "train_rows_hash",
    "test_rows_hash",
    "dropped_columns",  # JSON: column -> why. The same for both tools
    "ask_columns_dropped",  # JSON list: leak columns marked "ask", dropped automatically
    "expected_leaks_caught",  # yes, no, or "" when none are expected
    "version",
    "run_dir",
    "error",
    "started_at",
    "finished_at",
]


# Always read as text, also when every cell is empty (pandas would guess "number").
TEXT_COLUMNS = [
    "dataset",
    "tool",
    "status",
    "metric",
    "model",
    "preset",
    "seed_setting",
    "train_rows_hash",
    "test_rows_hash",
    "dropped_columns",
    "ask_columns_dropped",
    "expected_leaks_caught",
    "version",
    "run_dir",
    "error",
    "started_at",
    "finished_at",
    "over_limit",
    "limit_kind",
]


class LockError(RuntimeError):
    """Another benchmark is running."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_results(
    path: str | Path = RESULTS_FILE,
    columns: list[str] = COLUMNS,
    text_columns: list[str] = TEXT_COLUMNS,
) -> pd.DataFrame:
    """All rows, or an empty table with the right columns. Phase 12 passes its own columns."""
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    rows = pd.read_csv(path, dtype=dict.fromkeys(text_columns, str))
    for column in columns:
        if column not in rows:  # a file from before a column was added
            rows[column] = ""
    # Numbers stay numbers (empty = NaN); empty text cells become "".
    for column in rows.columns:
        if not pd.api.types.is_numeric_dtype(rows[column]):
            rows[column] = rows[column].fillna("")
    return rows


def append_row(path: str | Path, row: dict, columns: list[str] = COLUMNS) -> None:
    """Add one row and force it to disk at once, so a crash cannot lose it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unknown = set(row) - set(columns)
    if unknown:
        raise ValueError(f"Unknown result columns: {', '.join(sorted(unknown))}")
    new_file = not path.is_file()
    values = {c: _cell(row.get(c, "")) for c in columns}
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow(values)
        file.flush()
        os.fsync(file.fileno())


def over_limit(tool_seconds, limit) -> str:
    """ "yes" or "no"; "" when the tool's time is not known."""
    if tool_seconds is None or tool_seconds == "" or pd.isna(tool_seconds):
        return ""
    return "yes" if float(tool_seconds) > OVER_LIMIT * float(limit) else "no"


def upgrade_file(path: str | Path = RESULTS_FILE) -> bool:
    """Rewrite a results file from before the time columns once, with every column.

    Old rows keep all their values. Ours: tool_seconds = seconds (the whole row was our
    run) and limit_kind = soft (old). AutoGluon: tool_seconds is read from its files'
    times (spec.json is written just before the fit, the predictions after predict).
    """
    path = Path(path)
    if not path.is_file():
        return False
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        header, rows = reader.fieldnames, list(reader)
    if header == COLUMNS:
        return False
    for row in rows:
        _fill_old_row(row)
    new = path.with_suffix(".upgrade")
    with open(new, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({c: row.get(c, "") for c in COLUMNS} for row in rows)
    os.replace(new, path)
    return True


def _fill_old_row(row: dict) -> None:
    if row.get("limit_kind") or row["status"] == "deferred":
        return
    if row["tool"] == "ours":
        row["limit_kind"], row["tool_seconds"] = SOFT_OLD, row["seconds"]
    else:
        row["limit_kind"] = AUTOGLUON_OWN
        row["tool_seconds"] = autogluon_seconds_from_files(row.get("run_dir", ""))
    row["over_limit"] = over_limit(row["tool_seconds"], row["time_limit_seconds"])


def autogluon_seconds_from_files(run_dir: str) -> float | str:
    """From writing AutoGluon's spec (just before its fit) to its predictions file."""
    folder = Path(run_dir) / "autogluon" if run_dir else None
    if folder is None or not (folder / "predictions.parquet").is_file():
        return ""
    start = (folder / "spec.json").stat().st_mtime
    return round((folder / "predictions.parquet").stat().st_mtime - start, 1)


def _cell(value):
    if isinstance(value, dict | list):
        return json.dumps(value)
    if isinstance(value, float) and pd.isna(value):
        return ""  # a missing number is an empty cell, never the text "nan"
    return value


def latest(rows: pd.DataFrame, dataset: str, seed: int, tool: str) -> dict | None:
    """The newest row for one run, or None."""
    same = (rows["dataset"] == dataset) & (rows["seed"].astype(int) == seed)
    found = rows[same & (rows["tool"] == tool)]
    return None if found.empty else found.iloc[-1].to_dict()


def is_done(rows: pd.DataFrame, dataset: str, seed: int, tool: str, retry_failed: bool) -> bool:
    """A run is done when it has a row. A failed row counts as done unless retry_failed.
    A "deferred" row (our seeds 2 and 3, planned for Phase 12) is never done."""
    row = latest(rows, dataset, seed, tool)
    if row is None or row["status"] == "deferred":
        return False
    return row["status"] == "ok" or not retry_failed


# ---------- one benchmark at a time ----------


class BenchmarkLock:
    """`with BenchmarkLock(path):` holds the lock. A lock left by a dead process is replaced."""

    def __init__(self, path: str | Path = LOCK_FILE):
        self.path = Path(path)

    def __enter__(self) -> "BenchmarkLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_file():
            old = json.loads(self.path.read_text(encoding="utf-8"))
            if process_alive(old["pid"]):
                raise LockError(
                    f"Another benchmark is running (process {old['pid']}, started "
                    f"{old['started_at']}). Wait for it, or stop that process first."
                )
            self.path.unlink()  # left behind by a stopped benchmark
        with open(self.path, "x", encoding="utf-8") as file:
            json.dump({"pid": os.getpid(), "started_at": now()}, file)
        return self

    def __exit__(self, *exc) -> None:
        self.path.unlink(missing_ok=True)


def process_alive(pid: int) -> bool:
    """Is a process with this ID still running? Never sends it a signal."""
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)  # signal 0 only checks; on Unix it does not stop the process
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
