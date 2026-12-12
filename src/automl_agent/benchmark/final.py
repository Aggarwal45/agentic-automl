"""Phase 12: the final benchmark. Variants A, B and C of our tool, and AutoGluon.

For every seed, dataset and variant (in the order of benchmarks/final.yaml):
    C, B, A   our tool with 0, 1 or up to 3 LLM review rounds after the same round 0
    AG        AutoGluon on the same inputs: the Phase 5 row is reused when its rows,
              dropped columns, metric and limit are exactly the same; else it runs again
then AG30     AutoGluon with 30 minutes on its Phase 5 seed-1 inputs

Each finished run is ONE row in final_results.csv, written at once. A run that has a
row is skipped when the command starts again.

The LLM (strict_llm.py) never falls back:
- daily limit: the run is thrown away (no row), the time to continue is saved, and the
  whole benchmark stops.
- any other provider problem: the run is thrown away and tried again from its start
  after a wait. After `llm_tries` tries it is skipped for now (no row): the C and
  AutoGluon runs go on, and the skipped runs are tried again at the end, and again at
  the next start.
Only a daily limit, a changed model or code, or a full disk stop the whole benchmark.
"""

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from automl_agent import __version__
from automl_agent.agent.llm_client import Limits, LLMClient
from automl_agent.agent.loop import AGENT_LOG_FILE, Agent
from automl_agent.agent.providers import CHECK_MESSAGES, secrets_of
from automl_agent.benchmark import autogluon_side, runner
from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.download import SAMPLES_DIR, sample_note
from automl_agent.benchmark.estimate import run_seconds
from automl_agent.benchmark.final_config import (
    MANIFEST_FILE,
    PACKAGE,
    STATE_FILE,
    FinalConfig,
    check_continue_after,
    check_disk,
    check_manifest,
    check_rows_model,
    disk_free,
    load_state,
    save_state,
)
from automl_agent.benchmark.memory import (
    FreeMemory,
    MemoryTooLow,
    check_memory,
    free_memory_bytes,
)
from automl_agent.benchmark.results import (
    COLUMNS,
    FIRM_FROM_SPLIT,
    RESULTS_FILE,
    TEXT_COLUMNS,
    BenchmarkLock,
    append_row,
    latest,
    now,
    read_results,
)
from automl_agent.benchmark.runner import ARTIFACTS, Log, print_log
from automl_agent.benchmark.strict_llm import (
    DailyLimitReached,
    LLMUnavailable,
    StrictBackend,
    calls_today,
    utc_now,
    when_text,
)
from automl_agent.config import Settings
from automl_agent.data.explore import new_run_id
from automl_agent.ml.run import run_file
from automl_agent.services.db import SENT_STATUSES, CallLog, LLMCall, read_calls

FINAL_RESULTS = Path("benchmarks/results/final_results.csv")
FINAL_ARTIFACTS = ARTIFACTS / "final"
AUTOGLUON, AUTOGLUON_LONG = "AG", "AG30"

FINAL_COLUMNS = [
    "variant",  # A, B, C (our tool) or AG, AG30 (AutoGluon)
    *COLUMNS,
    "llm_provider",
    "llm_model",
    "llm_calls",  # calls really sent in this run (retries of invalid answers included)
    "llm_tokens",
    "llm_seconds",
    "rounds_done",  # LLM rounds tried (round 0 not counted)
    "best_round",
    "stop_code",  # why the agent loop stopped
    "trials",  # tuning trials of both tuned models
    "max_trials",
    "inputs_from",  # AutoGluon: the run folder whose split and columns it used
    "reused_from",  # AutoGluon: the Phase 5 row this row was copied from
    "sample",  # hidden datasets: the fixed sample of rows
]
FINAL_TEXT = [
    *TEXT_COLUMNS,
    "variant",
    "llm_provider",
    "llm_model",
    "stop_code",
    "inputs_from",
    "reused_from",
    "sample",
]


@dataclass(frozen=True)
class Job:
    dataset: Dataset
    seed: int
    variant: str

    @property
    def key(self) -> str:
        return f"{self.dataset.name}/seed{self.seed}/{self.variant}"


@dataclass
class FinalSettings:
    config: FinalConfig
    datasets: dict[str, Dataset]  # every dataset of datasets.yaml (Otto is only for AG30)
    max_mb: float
    max_rows: int
    app: Settings  # the LLM limits per minute and per run, from .env
    make_backend: Callable[[], object | None]  # the one real LLM backend (tests: a fake)
    results_file: Path = FINAL_RESULTS
    phase5_file: Path = RESULTS_FILE
    manifest_file: Path = MANIFEST_FILE
    state_file: Path = STATE_FILE
    artifacts: Path = FINAL_ARTIFACTS
    lock_file: Path = ARTIFACTS / "benchmark.lock"  # the Phase 5 lock: never two at once
    samples_dir: Path = SAMPLES_DIR
    database: Path = Path("artifacts/automl.db")
    source_root: Path = PACKAGE
    free_disk: Callable[[], int] = disk_free
    free_memory: FreeMemory = free_memory_bytes
    step_runner: autogluon_side.StepRunner = autogluon_side.run_step
    now: Callable[[], datetime] = utc_now
    sleep: Callable[[float], None] = time.sleep
    log: Log = print_log
    skipped_now: list[Job] = field(default_factory=list)


def plan_jobs(config: FinalConfig, datasets: dict[str, Dataset]) -> list[Job]:
    jobs = []
    for seed in config.seeds:
        for name in config.minutes:
            for variant in [*config.variants, AUTOGLUON]:
                jobs.append(Job(datasets[name], seed, variant))
    long = config.autogluon_long
    jobs += [Job(datasets[name], long.seed, AUTOGLUON_LONG) for name in long.datasets]
    return jobs


def read_final(path: Path) -> pd.DataFrame:
    return read_results(path, FINAL_COLUMNS, FINAL_TEXT)


def newest(rows: pd.DataFrame, dataset: str, seed: int, variant: str) -> dict | None:
    same = (rows["dataset"] == dataset) & (rows["seed"].astype(int) == seed)
    found = rows[same & (rows["variant"] == variant)]
    return None if found.empty else found.iloc[-1].to_dict()


def is_finished(rows: pd.DataFrame, job: Job) -> bool:
    return newest(rows, job.dataset.name, job.seed, job.variant) is not None


# ---------- the whole benchmark ----------


def run_final(s: FinalSettings) -> list[str]:
    """Every job without a row. Returns the jobs that are still skipped at the end."""
    with BenchmarkLock(s.lock_file):
        state = load_state(s.state_file)
        check_continue_after(state, s.now(), when_text)
        if state.get("continue_after"):
            state["continue_after"] = None
            save_state(s.state_file, state)
        check_disk(s.free_disk(), s.config.min_free_gb)
        s.log(check_manifest(s.config, s.manifest_file, s.source_root, now()))
        check_rows_model(s.config, set(read_final(s.results_file)["llm_model"]))
        try:
            strict = _strict_backend(s)
            jobs = plan_jobs(s.config, s.datasets)
            _report_skipped(s, state)
            no_memory: set[str] = set()
            for job in jobs:
                _do(job, s, strict, jobs, no_memory)
            if s.skipped_now and strict is None:  # check the LLM again before retrying
                strict = _strict_backend(s)
            for job in list(s.skipped_now):  # once more, at the end
                s.log(f"Trying the skipped run again: {job.key}")
                s.skipped_now.remove(job)
                _do(job, s, strict, jobs, no_memory)
        except DailyLimitReached as stop:
            state = load_state(s.state_file)
            state["continue_after"] = stop.continue_after.isoformat()
            save_state(s.state_file, state)
            s.log(f"STOPPED: {stop}")
            raise
        left = sorted(load_state(s.state_file)["skipped"])
        s.log(progress(s, jobs))
        if left:
            s.log(f"Skipped for now (tried again at the next start): {', '.join(left)}")
        if no_memory:
            s.log(f"Not run for lack of free memory: {', '.join(sorted(no_memory))}")
        s.log("Final benchmark: this start is finished.")
        return left


def _strict_backend(s: FinalSettings) -> StrictBackend | None:
    """The one LLM, checked with one tiny call. None if it is not set up or did not
    answer: then the runs with LLM rounds are skipped at once (no tries, no waits)."""
    if not s.config.llm_variants():
        return None
    backend = s.make_backend()
    if backend is None:
        s.log(
            f"WARNING: the LLM {s.config.llm_provider} {s.config.llm_model} is not set up "
            "(GEMINI_API_KEY in .env). Variants with LLM rounds are skipped for now."
        )
        return None
    log = CallLog(s.database)
    strict = StrictBackend(backend, now=s.now, sleep=s.sleep, log=log)
    status, error = "ok", ""
    try:
        strict.complete(CHECK_MESSAGES, max_tokens=s.app.llm_max_output_tokens)
    except DailyLimitReached as stop:
        status, error = "daily_limit", str(stop)
        raise
    except LLMUnavailable as problem:
        status, error = "error", str(problem)
        s.log(
            f"WARNING: the LLM check failed ({str(problem)[:300]}). Runs with LLM rounds are "
            "skipped for now; the LLM is checked again before they are tried again."
        )
    finally:
        log.add(_check_call(strict, status, error))
    if status != "ok":
        return None
    s.log(f"LLM check: {s.config.llm_provider} {s.config.llm_model} answered.")
    return strict


def _check_call(strict: StrictBackend, status: str, error: str) -> LLMCall:
    return LLMCall(
        run_id="final-check",
        purpose="check",
        provider=strict.provider,
        model=strict.model,
        prompt_version="check-1",
        attempt=1,
        input_tokens=None,
        output_tokens=None,
        seconds=None,
        status=status,
        error=error[:300],
    )


def progress(s: FinalSettings, jobs: list[Job]) -> str:
    rows = read_final(s.results_file)
    finished = sum(is_finished(rows, j) for j in jobs)
    skipped = len(load_state(s.state_file)["skipped"])
    calls = calls_today(s.database, s.config.llm_provider, s.config.llm_model, s.now())
    return (
        f"[{finished} finished, {len(jobs) - finished} left, {skipped} skipped for now] "
        f"LLM calls today ({s.config.llm_model}, since midnight Pacific time): {calls}"
    )


def _report_skipped(s: FinalSettings, state: dict) -> None:
    if state["skipped"]:
        s.log(f"Runs skipped before, tried again now: {', '.join(sorted(state['skipped']))}")


def _do(job: Job, s: FinalSettings, strict, jobs: list[Job], no_memory: set[str]) -> None:
    rows = read_final(s.results_file)
    if is_finished(rows, job) or job.dataset.name in no_memory:
        return
    if job.variant == AUTOGLUON and newest(rows, job.dataset.name, job.seed, "C") is None:
        return  # AutoGluon needs C's run first (C was skipped for memory)
    check_disk(s.free_disk(), s.config.min_free_gb)
    try:
        s.log(check_memory(job.dataset.name, job.dataset.csv, s.free_memory))
    except MemoryTooLow as error:
        s.log(f"SKIPPED: {error}")
        no_memory.add(job.dataset.name)
        return
    s.log(progress(s, jobs))
    if job.variant == AUTOGLUON:
        row = run_autogluon_job(job, s, rows)
    elif job.variant == AUTOGLUON_LONG:
        row = run_long_job(job, s)
    else:
        row = _with_tries(job, s, strict)
        if row is None:
            return
    append_row(s.results_file, row, FINAL_COLUMNS)
    _forget_skipped(s, job)
    s.log(f"{job.key}: {_said(row)}")


def _said(row: dict) -> str:
    if row["status"] != "ok":
        return f"FAILED: {row.get('error', '')}"
    if row.get("reused_from"):
        return f"{row['metric']} {row['score_shown']:.4f} (Phase 5 row reused: same inputs)"
    text = f"{row['metric']} {row['score_shown']:.4f} (dummy {row['dummy_shown']:.4f})"
    text += f", {row['tool_seconds']:.0f} s"
    if row.get("llm_model"):
        text += f", {row['llm_calls']} LLM calls, best round {row['best_round']}"
    return text


# ---------- our tool ----------


def _with_tries(job: Job, s: FinalSettings, strict) -> dict | None:
    """Our run. An LLM problem throws the run away and starts it again after a wait."""
    rounds = s.config.variants[job.variant]
    if rounds > 0 and strict is None:
        _skip(s, job, "the LLM is not set up or did not answer the check")
        return None
    tries = s.config.llm_tries
    for attempt in range(1, tries + 1):
        try:
            return run_variant(job, s, strict)
        except LLMUnavailable as error:
            s.log(
                f"{job.key}: LLM problem, the run is thrown away (try {attempt} of {tries}): "
                f"{str(error)[:200]}"
            )
            if attempt < tries:
                s.sleep(s.config.llm_wait_seconds)
    _skip(s, job, f"the LLM failed {tries} times")
    return None


def _skip(s: FinalSettings, job: Job, reason: str) -> None:
    s.log(f"SKIPPED FOR NOW: {job.key} ({reason}). No row; it is tried again later.")
    if job not in s.skipped_now:
        s.skipped_now.append(job)
    state = load_state(s.state_file)
    state["skipped"][job.key] = {"reason": reason, "at": now()}
    save_state(s.state_file, state)


def _forget_skipped(s: FinalSettings, job: Job) -> None:
    state = load_state(s.state_file)
    if state["skipped"].pop(job.key, None) is not None:
        save_state(s.state_file, state)


def goal(dataset: Dataset) -> str:
    """The same neutral goal for every dataset: the target is given, nothing more."""
    return f"Predict the column '{dataset.target}'."


def run_variant(job: Job, s: FinalSettings, strict) -> dict:
    """One run of our tool. Raises DailyLimitReached or LLMUnavailable (the run folder is
    deleted first: the run must start again from the beginning)."""
    dataset, seed = job.dataset, job.seed
    rounds = s.config.variants[job.variant]
    limit = 60 * s.config.minutes[dataset.name]
    row = runner._base_row(dataset, seed, "ours", limit)
    row.update(
        variant=job.variant,
        seed_setting=f"split and model seed {seed}",
        version=__version__,
        limit_kind=FIRM_FROM_SPLIT,
        max_trials=s.config.max_trials,
        sample=sample_note(dataset, s.samples_dir),
    )
    if rounds > 0:
        row.update(llm_provider=s.config.llm_provider, llm_model=s.config.llm_model)
    run_id = new_run_id()
    client = LLMClient(
        [strict] if rounds > 0 else [],
        Limits.from_settings(s.app),
        run_id=run_id,
        seed=seed,
        log=CallLog(s.database),
        cache=None,  # never a saved answer in the benchmark
        secrets=secrets_of(s.app),
    )
    agent = Agent(client, goal(dataset), s.app.llm_max_input_tokens, rounds)
    folder = s.artifacts / dataset.name / f"seed{seed}" / job.variant
    started = time.perf_counter()
    tool_seconds = None
    try:
        result = run_file(
            dataset.csv,
            dataset.target,
            seed=seed,
            max_mb=s.max_mb,
            max_rows=s.max_rows,
            time_limit_seconds=limit,
            n_trials=s.config.max_trials,
            full_report=False,
            plan=runner.DEFAULT_PLAN,
            problem_type=dataset.problem_type,
            split=dataset.split,
            split_column=dataset.split_column,
            metric=dataset.metric,
            positive_label=dataset.positive_label,
            auto_drop_asked=True,
            artifacts_dir=folder,
            improve=agent.improve,
            run_id=run_id,
        )
        row.update(runner._our_results(dataset, result.run_dir, result.trained))
        row.update(agent_numbers(result.run_dir))
        row["trials"] = sum(len(t.trials) for t in result.tunings)
        row["status"] = "ok"
        tool_seconds = result.clock_seconds
    except (DailyLimitReached, LLMUnavailable):
        shutil.rmtree(folder / "runs" / run_id, ignore_errors=True)
        raise
    except Exception as error:  # one failed run must not stop the benchmark
        row["error"] = runner._error(error)
        runner._save_traceback(s, dataset, seed, f"ours-{job.variant}")
    row.update(llm_numbers(s.database, run_id))
    if tool_seconds is None:
        tool_seconds = time.perf_counter() - started
    runner._finish_row(row, started, tool_seconds)
    return row


def agent_numbers(run_dir: Path) -> dict:
    log = json.loads((run_dir / AGENT_LOG_FILE).read_text(encoding="utf-8"))
    return {
        "rounds_done": len(log["rounds"]) - 1,
        "best_round": log["best_round"],
        "stop_code": log["stop_code"],
    }


def llm_numbers(database: Path, run_id: str) -> dict:
    sent = [c for c in read_calls(database, run_id) if c["status"] in SENT_STATUSES]
    return {
        "llm_calls": len(sent),
        "llm_tokens": sum((c["input_tokens"] or 0) + (c["output_tokens"] or 0) for c in sent),
        "llm_seconds": round(sum(c["seconds"] or 0 for c in sent), 2),
    }


# ---------- AutoGluon ----------


def _ag_settings(s: FinalSettings) -> runner.BenchmarkSettings:
    return runner.BenchmarkSettings(
        our_seeds=[],
        ag_seeds=[],
        max_mb=s.max_mb,
        max_rows=s.max_rows,
        artifacts=s.artifacts,
        lock_file=s.lock_file,
        free_memory=s.free_memory,
        delete_model=True,  # scores and predictions are kept, the model folder is not
    )


def same_inputs(ours: dict, phase5: dict) -> bool:
    """Exactly the same rows, dropped columns, metric and time limit."""
    if ours["status"] != "ok" or phase5["status"] != "ok":
        return False
    same = all(ours[c] == phase5[c] for c in ("train_rows_hash", "test_rows_hash", "metric"))
    limit = float(ours["time_limit_seconds"]) == float(phase5["time_limit_seconds"])
    dropped = set(json.loads(ours["dropped_columns"] or "{}")) == set(
        json.loads(phase5["dropped_columns"] or "{}")
    )
    return same and limit and dropped


def run_autogluon_job(job: Job, s: FinalSettings, rows: pd.DataFrame) -> dict:
    dataset, seed = job.dataset, job.seed
    ours = newest(rows, dataset.name, seed, "C")
    phase5 = latest(read_results(s.phase5_file), dataset.name, seed, "autogluon")
    note = sample_note(dataset, s.samples_dir)
    if phase5 is not None and same_inputs(ours, phase5):
        row = {c: phase5[c] for c in COLUMNS}
        return row | {
            "variant": AUTOGLUON,
            "inputs_from": phase5["run_dir"],
            "reused_from": f"{s.phase5_file.as_posix()} (Phase 5, {phase5['started_at']})",
            "sample": note,
        }
    if phase5 is not None:
        s.log(f"{job.key}: the Phase 5 AutoGluon row has other inputs, so AutoGluon runs again")
    limit = 60 * s.config.minutes[dataset.name]
    s.log(f"{job.key}: AutoGluon {autogluon_side.PRESET}, limit {limit / 60:g} min")
    row = runner.run_autogluon(dataset, seed, ours, limit, _ag_settings(s), s.step_runner)
    inputs = ours["run_dir"] if ours["status"] == "ok" else "Phase 2 only (C failed)"
    return row | {"variant": AUTOGLUON, "inputs_from": inputs, "sample": note}


def run_long_job(job: Job, s: FinalSettings) -> dict:
    """AutoGluon with more time, on the inputs of our Phase 5 run of the same seed."""
    dataset, seed = job.dataset, job.seed
    limit = 60 * s.config.autogluon_long.minutes
    ours = latest(read_results(s.phase5_file), dataset.name, seed, "ours")
    if ours is None or ours["status"] != "ok":
        row = runner._base_row(dataset, seed, "autogluon", limit)
        row["error"] = f"no finished Phase 5 run of ours for seed {seed} to share its inputs"
        row["finished_at"] = now()
        return row | {"variant": AUTOGLUON_LONG}
    s.log(f"{job.key}: AutoGluon {autogluon_side.PRESET}, limit {limit / 60:g} min")
    row = runner.run_autogluon(dataset, seed, ours, limit, _ag_settings(s), s.step_runner)
    return row | {"variant": AUTOGLUON_LONG, "inputs_from": ours["run_dir"]}


# ---------- how long it will take ----------


def final_estimate(s: FinalSettings, rows_in: Callable[[Dataset], int]) -> str:
    """The runs without a row, and their likely and longest time on this computer.

    Our runs use their whole limit (tuning ends by time). A Phase 5 AutoGluon row is
    expected to be reused (likely), but may have to run again (at most)."""
    rows = read_final(s.results_file)
    phase5 = read_results(s.phase5_file)
    jobs = [j for j in plan_jobs(s.config, s.datasets) if not is_finished(rows, j)]
    likely = worst = 0.0
    lines = []
    for name in dict.fromkeys(j.dataset.name for j in jobs):
        mine = [j for j in jobs if j.dataset.name == name]
        dataset, n_rows = mine[0].dataset, rows_in(mine[0].dataset)
        parts = []
        ours = [j for j in mine if j.variant in s.config.variants]
        if ours:
            each = run_seconds("ours", 60 * s.config.minutes[name], n_rows)
            likely += each * len(ours)
            worst += each * 1.1 * len(ours)
            parts.append(f"ours {len(ours)} x ~{each / 60:.1f} min")
        for variant, minutes in (
            (AUTOGLUON, s.config.minutes.get(name)),
            (AUTOGLUON_LONG, s.config.autogluon_long.minutes),
        ):
            ag = [j for j in mine if j.variant == variant]
            if not ag:
                continue
            each = run_seconds("autogluon", 60 * minutes, n_rows)
            reusable = variant == AUTOGLUON and any(
                latest(phase5, name, j.seed, "autogluon") is not None for j in ag
            )
            likely += 0 if reusable else each * len(ag)
            worst += each * 1.5 * len(ag)
            reuse = " (Phase 5 rows reused if the inputs match)" if reusable else ""
            parts.append(f"{variant} {len(ag)} x ~{each / 60:.1f} min{reuse}")
        lines.append(f"{dataset.name:<21} {n_rows:>8,} rows  " + "; ".join(parts))
    if not jobs:
        return "Nothing left to run: every run already has a row in the results file."
    return "\n".join(
        [
            *lines,
            f"{len(jobs)} runs left. Likely {likely / 3600:.1f} hours, at most about "
            f"{worst / 3600:.1f} hours, plus waits for the LLM's limits.",
        ]
    )
