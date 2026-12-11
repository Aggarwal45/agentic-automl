"""Phase 5: the results CSV lets a stopped benchmark continue; only one runs at a time."""

import os
import subprocess
import sys

import pandas as pd
import pytest

from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.estimate import estimate
from automl_agent.benchmark.results import (
    COLUMNS,
    BenchmarkLock,
    LockError,
    append_row,
    is_done,
    latest,
    over_limit,
    process_alive,
    read_results,
    upgrade_file,
)
from automl_agent.benchmark.summarize import markdown, time_table


def test_rows_are_added_and_read_back(tmp_path):
    path = tmp_path / "results.csv"
    assert read_results(path).empty
    append_row(path, {"dataset": "a", "seed": 1, "tool": "ours", "status": "ok", "score": 0.8})
    append_row(path, {"dataset": "a", "seed": 1, "tool": "autogluon", "status": "failed"})
    rows = read_results(path)
    assert len(rows) == 2
    assert latest(rows, "a", 1, "ours")["score"] == 0.8
    failed = latest(rows, "a", 1, "autogluon")
    assert failed["error"] == "" and failed["preset"] == ""  # empty text, not NaN
    assert pd.isna(failed["score"])  # an empty number stays a missing number
    assert failed["model"] == ""  # a text column with only empty cells stays text


def test_lists_and_dicts_are_saved_as_json(tmp_path):
    path = tmp_path / "results.csv"
    append_row(path, {"dataset": "a", "seed": 1, "tool": "ours", "dropped_columns": {"id": "ID"}})
    assert read_results(path)["dropped_columns"].iloc[0] == '{"id": "ID"}'


def test_unknown_column_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        append_row(tmp_path / "r.csv", {"dataset": "a", "made_up": 1})


def test_resume_rules(tmp_path):
    path = tmp_path / "results.csv"
    append_row(path, {"dataset": "a", "seed": 1, "tool": "ours", "status": "ok"})
    append_row(path, {"dataset": "a", "seed": 2, "tool": "ours", "status": "failed"})
    rows = read_results(path)
    assert is_done(rows, "a", 1, "ours", retry_failed=False)
    assert is_done(rows, "a", 1, "ours", retry_failed=True)
    assert is_done(rows, "a", 2, "ours", retry_failed=False)  # failed counts as done...
    assert not is_done(rows, "a", 2, "ours", retry_failed=True)  # ...unless retried
    assert not is_done(rows, "a", 3, "ours", retry_failed=False)  # stopped halfway: no row


def test_lock_refuses_a_second_benchmark(tmp_path):
    lock = tmp_path / "bench.lock"
    with BenchmarkLock(lock):
        with pytest.raises(LockError, match="Another benchmark"):
            with BenchmarkLock(lock):
                pass
    assert not lock.exists()


def test_lock_left_by_a_stopped_benchmark_is_replaced(tmp_path):
    finished = subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert finished.returncode == 0
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    lock = tmp_path / "bench.lock"
    lock.write_text(f'{{"pid": {child.pid}, "started_at": "earlier"}}')
    with BenchmarkLock(lock):
        assert str(os.getpid()) in lock.read_text()


def test_process_alive():
    assert process_alive(os.getpid())


def dataset(name: str) -> Dataset:
    return Dataset(
        name=name,
        source="sklearn",
        ref="fetch_california_housing",
        file="x.csv",
        target="y",
        problem_type="regression",
        metric="rmse",
        split="random",
        what_it_tests="t",
        licence="t",
        batch=1,
    )


def test_estimate_without_and_with_history():
    empty = pd.DataFrame(columns=["dataset", "seed", "tool", "status", "seconds"])

    def found(rows):
        return estimate(
            [dataset("a")], [1], [1, 2], rows, limit_for=lambda d: 300, rows_in=lambda d: 2000
        )

    first = found(empty)
    assert first.runs_left == 3  # ours seed 1, AutoGluon seeds 1 and 2
    # Ours: loading, cleaning and the split (0.7 s per 1,000 rows), then the firm limit.
    # AutoGluon: its limit plus starting, loading and predicting.
    assert first.likely_seconds == pytest.approx((300 + 1.4) + 2 * (300 + 60 + 1))
    assert first.worst_seconds == pytest.approx(301.4 * 1.1 + 2 * (300 + 60 + 1) * 1.5)
    history = pd.DataFrame(
        [
            {
                "dataset": "a",
                "seed": 1,
                "tool": "ours",
                "status": "ok",
                "seconds": 200,
                "time_limit_seconds": 600,
            },
        ]
    )
    second = found(history)
    assert second.runs_left == 2  # ours seed 1 is finished
    # AutoGluon seed 1 gets the limit our seed-1 run had (600), seed 2 the rule (300).
    assert second.likely_seconds == (600 + 60 + 1) + (300 + 60 + 1)
    assert second.worst_seconds >= second.likely_seconds


def test_deferred_runs_are_never_done(tmp_path):
    path = tmp_path / "results.csv"
    append_row(path, {"dataset": "a", "seed": 2, "tool": "ours", "status": "deferred"})
    assert not is_done(read_results(path), "a", 2, "ours", retry_failed=False)


# ---------- real seconds and the over-limit flag ----------


def test_runs_more_than_ten_percent_over_the_limit_are_flagged():
    assert over_limit(660.0, 600) == "no"
    assert over_limit(660.1, 600) == "yes"
    assert over_limit("", 600) == "" and over_limit(float("nan"), 600) == ""


OLD_COLUMNS = [c for c in COLUMNS if c not in ("tool_seconds", "over_limit", "limit_kind")]


def old_results_file(tmp_path):
    """A results file from before the time columns, with one finished run of each tool."""
    ag_dir = tmp_path / "ag_run"
    (ag_dir / "autogluon").mkdir(parents=True)
    for name, when in (("spec.json", 1000.0), ("predictions.parquet", 1650.0)):
        path = ag_dir / "autogluon" / name
        path.write_text("x")
        os.utime(path, (when, when))
    old = [
        {"dataset": "a", "seed": 1, "tool": "ours", "status": "ok", "score": 0.8},
        {"dataset": "a", "seed": 1, "tool": "autogluon", "status": "ok", "score": 0.9},
        {"dataset": "a", "seed": 2, "tool": "ours", "status": "deferred"},
    ]
    old[0].update(time_limit_seconds=600, seconds=855.5, run_dir="ours_run")
    old[1].update(time_limit_seconds=600, seconds=655.0, run_dir=ag_dir.as_posix())
    path = tmp_path / "results.csv"
    pd.DataFrame(old, columns=OLD_COLUMNS).to_csv(path, index=False)
    return path


def test_an_old_results_file_gets_the_time_columns_once(tmp_path):
    path = old_results_file(tmp_path)
    before = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert read_results(path)["limit_kind"].tolist() == ["", "", ""]  # readable before
    assert upgrade_file(path) is True
    assert upgrade_file(path) is False  # nothing to do the second time
    after = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(after.columns) == COLUMNS
    assert after[before.columns].equals(before)  # every old value is kept
    rows = read_results(path)
    ours, ag, deferred = (r for _, r in rows.iterrows())
    assert (ours["limit_kind"], ours["tool_seconds"], ours["over_limit"]) == (
        "soft (old)",
        855.5,
        "yes",
    )
    assert (ag["limit_kind"], ag["tool_seconds"], ag["over_limit"]) == (
        "AutoGluon's own",
        650.0,  # from its spec file to its predictions file
        "no",
    )
    assert deferred["limit_kind"] == "" and deferred["over_limit"] == ""
    append_row(path, {"dataset": "b", "seed": 1, "tool": "ours", "status": "ok"})
    assert len(read_results(path)) == 4  # new rows fit the new header


def test_summary_shows_average_time_per_tool_and_the_soft_limit_note(tmp_path):
    path = old_results_file(tmp_path)
    upgrade_file(path)
    row = {"dataset": "b", "seed": 1, "metric": "roc_auc", "time_limit_seconds": 300}
    append_row(path, {**row, "tool": "ours", "status": "ok", "tool_seconds": 290})
    append_row(path, {**row, "tool": "ours", "status": "ok", "tool_seconds": 280,
                      "seed": 2})  # fmt: skip
    rows = read_results(path)
    rows.loc[rows["dataset"] == "b", "limit_kind"] = "firm"
    rows.loc[rows["dataset"] == "a", "metric"] = "roc_auc"
    table = time_table(rows).set_index("limit")
    assert table.loc["firm", "average real seconds"] == "285"
    assert table.loc["firm", "over limit + 10%"] == 0
    assert table.loc["soft (old)", "over limit + 10%"] == 1
    assert table.loc["AutoGluon's own", "tool"] == "AutoGluon"
    text = markdown(rows)
    assert "a seed 1, ours: 856 s for a 600 s limit (soft (old))" in text
    assert "our runs on a (the first batch) used the old soft time limit" in text
    assert "our runs on b (the second batch) had a firm limit whose clock started" in text
