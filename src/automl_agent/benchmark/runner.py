"""Run the benchmark: for each dataset and seed, our tool, then AutoGluon on the same inputs.

Runs are done one after another, never at the same time, so both tools get the whole
computer during their time limit. Each finished run is written to the results CSV at
once; when the benchmark is started again, finished runs are skipped.
"""

import json
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from automl_agent import __version__
from automl_agent.benchmark import autogluon_side, fair
from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.memory import (
    FreeMemory,
    MemoryTooLow,
    check_memory,
    free_memory_bytes,
)
from automl_agent.benchmark.results import (
    AUTOGLUON_OWN,
    FIRM_FROM_SPLIT,
    RESULTS_FILE,
    BenchmarkLock,
    append_row,
    is_done,
    latest,
    now,
    over_limit,
    read_results,
    upgrade_file,
)
from automl_agent.benchmark.scoring import dummy_on_test, internal, score_predictions
from automl_agent.data.explore import new_run_id
from automl_agent.data.loader import load_csv
from automl_agent.data.splitter import SPLIT_FILE, load_train
from automl_agent.ml.export import WINNER_FILE
from automl_agent.ml.final_test import open_for_other_tool
from automl_agent.ml.metrics import shown
from automl_agent.ml.predict import read_json
from automl_agent.ml.run import SCORES_FILE, run_file
from automl_agent.ml.target import TargetMapping, to_codes
from automl_agent.ml.train_run import DEFAULT_PLAN
from automl_agent.ml.tuner import DEFAULT_TRIALS

ARTIFACTS = Path("artifacts/benchmark")
MAX_ERROR = 300
SECONDS_DECIMALS = 3  # real seconds are kept to the millisecond

Log = Callable[[str], None]


def print_log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


SMALL_ROWS = 20_000  # datasets with fewer labelled rows get the short time limit
SHORT_MINUTES, LONG_MINUTES = 5, 10
DEFERRED_NOTE = "our seed {seed} is planned for Phase 12"


def rule_minutes(n_rows: int) -> float:
    """5 minutes under 20,000 rows, else 10. The same limit for both tools."""
    return SHORT_MINUTES if n_rows < SMALL_ROWS else LONG_MINUTES


def labelled_rows(dataset: Dataset, max_mb: float, max_rows: int) -> int:
    """Rows in the dataset file, before cleaning and splitting."""
    return len(load_csv(dataset.csv, max_mb=max_mb, max_rows=max_rows).data)


@dataclass
class BenchmarkSettings:
    our_seeds: list[int]
    ag_seeds: list[int]
    max_mb: float
    max_rows: int
    minutes: float | None = None  # None: the 5/10 minute rule by dataset size
    preset: str = autogluon_side.PRESET
    retry_failed: bool = False
    n_trials: int = DEFAULT_TRIALS  # our tuning trials per model (the normal Phase 4 value)
    results_file: Path = RESULTS_FILE
    artifacts: Path = ARTIFACTS
    lock_file: Path = field(default_factory=lambda: ARTIFACTS / "benchmark.lock")
    free_memory: FreeMemory = free_memory_bytes  # tests give a fake
    delete_model: bool = False  # Phase 12: delete AutoGluon's model folder after predicting

    def limit_seconds(self, dataset: Dataset) -> float:
        if self.minutes is not None:
            return 60 * self.minutes
        return 60 * rule_minutes(labelled_rows(dataset, self.max_mb, self.max_rows))


def run_benchmark(
    datasets: list[Dataset],
    settings: BenchmarkSettings,
    *,
    step_runner: autogluon_side.StepRunner = autogluon_side.run_step,
    log: Log = print_log,
) -> list[str]:
    """Every dataset x seed x tool that has no row yet. Safe to stop and start again.

    Returns the datasets skipped because free memory was too low (they get no rows, so
    the same command runs them later).
    """
    skipped = []
    with BenchmarkLock(settings.lock_file):
        if upgrade_file(settings.results_file):
            log("The results file got the new time columns (old rows kept).")
        for dataset in datasets:
            try:
                log(check_memory(dataset.name, dataset.csv, settings.free_memory))
            except MemoryTooLow as error:
                log(f"SKIPPED: {error}")
                skipped.append(dataset.name)
                continue
            limit = settings.limit_seconds(dataset)
            for seed in sorted(set(settings.our_seeds) | set(settings.ag_seeds)):
                run_pair(dataset, seed, limit, settings, step_runner, log)
    log("Benchmark finished.")
    if skipped:
        log(f"Skipped for lack of free memory (no rows sampled): {', '.join(skipped)}")
    return skipped


def run_pair(dataset, seed, limit, settings, step_runner, log) -> None:
    rows = read_results(settings.results_file)
    if seed in settings.our_seeds:
        if not is_done(rows, dataset.name, seed, "ours", settings.retry_failed):
            log(f"{dataset.name} seed {seed}: our tool, time limit {limit / 60:g} min")
            row = run_ours(dataset, seed, limit, settings)
            append_row(settings.results_file, row)
            log(f"{dataset.name} seed {seed}: ours {_said(row)}")
    elif latest(rows, dataset.name, seed, "ours") is None:
        append_row(settings.results_file, deferred_row(dataset, seed, limit))
        log(f"{dataset.name} seed {seed}: {DEFERRED_NOTE.format(seed=seed)}")
    rows = read_results(settings.results_file)
    if seed in settings.ag_seeds and not is_done(
        rows, dataset.name, seed, "autogluon", settings.retry_failed
    ):
        ours = latest(rows, dataset.name, seed, "ours")
        if ours is not None and ours["status"] == "ok":
            limit = float(ours["time_limit_seconds"])  # exactly the limit our run had
        log(f"{dataset.name} seed {seed}: AutoGluon {settings.preset}, limit {limit / 60:g} min")
        row = run_autogluon(dataset, seed, ours, limit, settings, step_runner)
        append_row(settings.results_file, row)
        log(f"{dataset.name} seed {seed}: AutoGluon {_said(row)}")


def deferred_row(dataset: Dataset, seed: int, limit: float) -> dict:
    """A marker row: this seed of our tool has not run yet, on purpose."""
    return {
        "dataset": dataset.name,
        "seed": seed,
        "tool": "ours",
        "status": "deferred",
        "metric": dataset.metric,
        "time_limit_seconds": limit,
        "error": DEFERRED_NOTE.format(seed=seed),
        "started_at": now(),
        "finished_at": now(),
    }


def _said(row: dict) -> str:
    if row["status"] != "ok":
        return f"FAILED: {row['error']}"
    score, dummy = row["score_shown"], row["dummy_shown"]
    late = "  MORE THAN 10% OVER THE LIMIT" if row["over_limit"] == "yes" else ""
    return f"{row['metric']} {score:.4f} (dummy {dummy:.4f}), {row['tool_seconds']:.0f} s{late}"


def _finish_row(row: dict, started: float, tool_seconds: float) -> None:
    """Real seconds of the whole row and of the tool itself, and the over-limit flag.

    Measured with time.perf_counter and kept to the millisecond: on Windows,
    time.monotonic only moves every 15.6 ms, and rounding to 0.1 s turned a short
    step into 0.0 seconds."""
    row["seconds"] = round(time.perf_counter() - started, SECONDS_DECIMALS)
    row["tool_seconds"] = round(tool_seconds, SECONDS_DECIMALS)
    row["over_limit"] = over_limit(row["tool_seconds"], row["time_limit_seconds"])
    row["finished_at"] = now()


def _error(error: Exception) -> str:
    return f"{type(error).__name__}: {error}".replace("\n", " ")[:MAX_ERROR]


def _base_row(dataset: Dataset, seed: int, tool: str, limit: float) -> dict:
    return {
        "dataset": dataset.name,
        "seed": seed,
        "tool": tool,
        "status": "failed",
        "metric": dataset.metric,
        "time_limit_seconds": limit,
        "started_at": now(),
    }


# ---------- our tool ----------


def run_ours(dataset: Dataset, seed: int, limit: float, settings: BenchmarkSettings) -> dict:
    row = _base_row(dataset, seed, "ours", limit)
    row.update(seed_setting=f"split and model seed {seed}", version=__version__)
    row["limit_kind"] = FIRM_FROM_SPLIT
    started = time.perf_counter()
    tool_seconds = None
    try:
        result = run_file(
            dataset.csv,
            dataset.target,
            seed=seed,
            max_mb=settings.max_mb,
            max_rows=settings.max_rows,
            time_limit_seconds=limit,
            n_trials=settings.n_trials,
            full_report=False,  # benchmark: no SHAP, error groups, charts or HTML report
            plan=DEFAULT_PLAN,
            problem_type=dataset.problem_type,
            split=dataset.split,
            split_column=dataset.split_column,
            metric=dataset.metric,
            positive_label=dataset.positive_label,
            auto_drop_asked=True,
            artifacts_dir=settings.artifacts / dataset.name / f"seed{seed}" / "ours",
        )
        row.update(_our_results(dataset, result.run_dir, result.trained))
        row["status"] = "ok"
        tool_seconds = result.clock_seconds  # from the split to the test, like AutoGluon
    except Exception as error:  # one failed run must not stop the benchmark
        row["error"] = _error(error)
        _save_traceback(settings, dataset, seed, "ours")
    if tool_seconds is None:  # a failed run: its whole time
        tool_seconds = time.perf_counter() - started
    _finish_row(row, started, tool_seconds)
    return row


def _our_results(dataset: Dataset, run_dir: Path, trained) -> dict:
    scores = read_json(run_dir, SCORES_FILE)
    winner = read_json(run_dir, WINNER_FILE)
    split = read_json(run_dir, SPLIT_FILE)
    columns = fair.save_columns(run_dir, trained)
    metric = dataset.metric
    return {
        "score": scores["score"],
        "score_shown": scores["shown"],
        "dummy_score": internal(metric, scores["dummy_shown"]),
        "dummy_shown": scores["dummy_shown"],
        "cv_score": winner["mean"],
        "cv_spread": winner["std"],
        "model": winner["model"],
        "n_train": split["rows_train"],
        "n_test": split["rows_test"],
        "train_rows_hash": fair.rows_hash(load_train(run_dir).index),
        "test_rows_hash": fair.rows_hash(split["test_rows"]),
        "dropped_columns": columns["dropped"],
        "ask_columns_dropped": columns["ask_dropped"],
        "expected_leaks_caught": leaks_caught(dataset, columns["dropped"]),
        "run_dir": run_dir.as_posix(),
    }


def leaks_caught(dataset: Dataset, dropped: dict[str, str]) -> str:
    """Did the leakage checks find the known leaks BY THEMSELVES? Only a check."""
    if not dataset.expected_leaks:
        return ""
    found = all(c in dropped and "leak" in dropped[c] for c in dataset.expected_leaks)
    return "yes" if found else "no"


# ---------- AutoGluon ----------


def run_autogluon(
    dataset: Dataset,
    seed: int,
    ours: dict | None,
    limit: float,
    settings: BenchmarkSettings,
    step_runner: autogluon_side.StepRunner,
) -> dict:
    """AutoGluon on our run's split and columns. Without a finished run of ours (deferred
    to Phase 12, or failed), the same split and column decisions are made by Phase 2 only."""
    row = _base_row(dataset, seed, "autogluon", limit)
    row.update(preset=settings.preset, limit_kind=AUTOGLUON_OWN)
    started = time.perf_counter()
    timer = StepTimer(step_runner)  # AutoGluon's own time: its fit and predict steps
    try:
        if ours is not None and ours["status"] == "ok":
            reference = Path(ours["run_dir"])
        else:
            shared = settings.artifacts / dataset.name / f"seed{seed}" / "shared"
            reference = fair.prepare_shared(
                dataset, seed, shared, max_mb=settings.max_mb, max_rows=settings.max_rows
            )
        row.update(_autogluon_results(dataset, seed, reference, limit, settings, timer))
        row["status"] = "ok"
    except Exception as error:
        row["error"] = _error(error)
        _save_traceback(settings, dataset, seed, "autogluon")
    _finish_row(row, started, timer.seconds)
    return row


class StepTimer:
    """Runs AutoGluon's steps and adds up their real seconds, also when a step fails."""

    def __init__(self, step_runner: autogluon_side.StepRunner) -> None:
        self.step_runner = step_runner
        self.seconds = 0.0

    def __call__(self, step: str, spec_file: Path, log_file: Path, timeout: float) -> None:
        start = time.perf_counter()
        try:
            self.step_runner(step, spec_file, log_file, timeout)
        finally:
            self.seconds += time.perf_counter() - start


def _autogluon_results(dataset, seed, our_run: Path, limit, settings, timer) -> dict:
    """The fair order: same split -> fit on training rows -> open test -> predict features."""
    autogluon_side_check(timer.step_runner)
    ag_dir = settings.artifacts / dataset.name / f"seed{seed}" / "autogluon" / new_run_id()
    split = fair.make_same_split(
        dataset.csv, our_run, ag_dir, max_mb=settings.max_mb, max_rows=settings.max_rows
    )
    shared = read_json(our_run, fair.COLUMNS_FILE)
    mapping = TargetMapping.model_validate(read_json(our_run, "target_mapping.json"))
    n_classes = len(mapping.classes)
    folder = ag_dir / fair.AG_FOLDER
    folder.mkdir()
    train_file = fair.write_train(folder, split.train, dataset.target, shared["dropped"], mapping)
    columns = fair.feature_columns(split.train, dataset.target, shared["dropped"])
    spec = {
        "train_file": str(train_file.resolve()),
        "target": dataset.target,
        "problem_type": dataset.problem_type,
        "metric": dataset.metric,
        "n_classes": n_classes,
        "time_limit": limit,
        "preset": settings.preset,
        "seed": seed,
        "model_dir": str((folder / "model").resolve()),
        "fit_info_file": str((folder / "fit_info.json").resolve()),
        "test_features_file": str((folder / "test_features.parquet").resolve()),
        "predictions_file": str((folder / "predictions.parquet").resolve()),
    }
    spec_file = folder / "spec.json"
    spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    log_file = folder / "autogluon.log"

    try:
        fit_timeout = autogluon_side.fit_timeout(limit)
        timer("fit", spec_file.resolve(), log_file, fit_timeout)
        if not Path(spec["fit_info_file"]).is_file() or not Path(spec["model_dir"]).is_dir():
            raise autogluon_side.AutoGluonError("AutoGluon finished fitting but saved no model")
        fit_info = json.loads(Path(spec["fit_info_file"]).read_text(encoding="utf-8"))

        # Once, and only after AutoGluon's model is saved. The target stays in this process.
        features, test_target = open_for_other_tool(ag_dir, spec["model_dir"], dataset.target)
        fair.write_test_features(folder, features, columns)
        timer("predict", spec_file.resolve(), log_file, autogluon_side.PREDICT_TIMEOUT)
        pred = pd.read_parquet(spec["predictions_file"])
        if list(pred.index) != list(features.index):
            raise autogluon_side.AutoGluonError(
                "AutoGluon's predictions are not in the test row order"
            )

        y_test = to_codes(test_target, mapping).to_numpy()
        y_train = to_codes(split.train[dataset.target], mapping)
        metric, problem_type = dataset.metric, dataset.problem_type
        score = score_predictions(pred, y_test, metric, problem_type, n_classes)
        dummy = dummy_on_test(y_train, y_test, metric, problem_type, n_classes)
        return {
            "score": score,
            "score_shown": shown(metric, score),
            "dummy_score": dummy,
            "dummy_shown": shown(metric, dummy),
            "cv_score": fit_info["val_score"],
            "model": fit_info["best_model"],
            "seed_setting": fit_info["seed_setting"],
            "version": f"autogluon {fit_info['autogluon_version']}",
            "n_train": len(split.train),
            "n_test": len(features),
            "train_rows_hash": fair.rows_hash(split.train.index),
            "test_rows_hash": fair.rows_hash(features.index),
            "dropped_columns": shared["dropped"],
            "ask_columns_dropped": shared["ask_dropped"],
            "expected_leaks_caught": leaks_caught(dataset, shared["dropped"]),
            "run_dir": ag_dir.as_posix(),
        }
    finally:
        if settings.delete_model:  # Phase 12: scores and predictions are kept, the model is not
            shutil.rmtree(folder / "model", ignore_errors=True)


def autogluon_side_check(step_runner) -> None:
    """The real runner needs the AutoGluon environment. Test fakes do not."""
    if step_runner is autogluon_side.run_step:
        autogluon_side.check_environment()


def _save_traceback(settings, dataset, seed, tool) -> None:
    folder = settings.artifacts / "errors"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset.name}_seed{seed}_{tool}_{new_run_id()}.txt"
    path.write_text(traceback.format_exc(), encoding="utf-8")
