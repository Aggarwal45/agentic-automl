"""Benchmark commands: uv run automl benchmark --help

Run them from the project folder (paths such as benchmarks/ and .venv-autogluon/ are
relative to it).
"""

from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from automl_agent.agent.providers import backend_for
from automl_agent.benchmark import autogluon_side
from automl_agent.benchmark.datasets import DatasetError, load_datasets, pick
from automl_agent.benchmark.download import DownloadError, download
from automl_agent.benchmark.estimate import as_text, estimate
from automl_agent.benchmark.final import (
    FINAL_RESULTS,
    FinalSettings,
    final_estimate,
    plan_jobs,
    progress,
    read_final,
    run_final,
)
from automl_agent.benchmark.final_config import (
    STATE_FILE,
    StopBenchmark,
    load_final_config,
    load_state,
)
from automl_agent.benchmark.final_summary import markdown as final_markdown
from automl_agent.benchmark.results import (
    RESULTS_FILE,
    BenchmarkLock,
    LockError,
    read_results,
    upgrade_file,
)
from automl_agent.benchmark.runner import BenchmarkSettings, labelled_rows, run_benchmark
from automl_agent.benchmark.strict_llm import DailyLimitReached, when_text
from automl_agent.benchmark.submit import SubmissionError, make_submission, run_folder
from automl_agent.benchmark.summarize import markdown
from automl_agent.config import get_settings

app = typer.Typer(
    help="Phase 5: benchmark against AutoGluon. Phase 12: the final benchmark (final ...).",
    no_args_is_help=True,
)

Names = Annotated[list[str], typer.Argument(help="Dataset names from benchmarks/datasets.yaml")]
Results = Annotated[Path, typer.Option(help="The results CSV")]
SUMMARY_FILE = Path("benchmarks/results/summary.md")
FINAL_SUMMARY_FILE = Path("benchmarks/results/final_summary.md")


def _datasets(names: list[str]):
    try:
        return pick(load_datasets(), names)
    except DatasetError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None


@app.command("download")
def download_command(
    names: Names, force: Annotated[bool, typer.Option(help="Download again")] = False
) -> None:
    """Download datasets into data/benchmark/<name>/ (Kaggle, scikit-learn or OpenML)."""
    failed = False
    for dataset in _datasets(names):
        try:
            path = download(dataset, force=force)
            typer.echo(f"{dataset.name}: {path}")
        except DownloadError as error:
            typer.echo(f"Error: {error}", err=True)
            failed = True
    if failed:
        raise typer.Exit(code=1)


OurSeeds = Annotated[
    list[int], typer.Option("--our-seed", help="A seed for our tool (repeat it). Default: 1")
]
AgSeeds = Annotated[
    list[int], typer.Option("--ag-seed", help="A seed for AutoGluon (repeat it). Default: 1 2 3")
]
Minutes = Annotated[
    float | None,
    typer.Option(min=0.5, help="Time limit per run. Default: 5 min under 20,000 rows, else 10"),
]


def _settings(our_seed, ag_seed, minutes, preset, retry_failed, results) -> BenchmarkSettings:
    app_settings = get_settings()
    return BenchmarkSettings(
        our_seeds=our_seed,
        ag_seeds=ag_seed,
        minutes=minutes,
        max_mb=app_settings.max_upload_mb,
        max_rows=app_settings.max_rows,
        preset=preset,
        retry_failed=retry_failed,
        results_file=results,
    )


def _estimate_text(datasets, settings: BenchmarkSettings) -> str:
    sizes = {d.name: labelled_rows(d, settings.max_mb, settings.max_rows) for d in datasets}
    found = estimate(
        datasets,
        settings.our_seeds,
        settings.ag_seeds,
        read_results(settings.results_file),
        limit_for=settings.limit_seconds,
        rows_in=lambda d: sizes[d.name],
        retry_failed=settings.retry_failed,
    )
    return as_text(found)


def _need_files(datasets) -> None:
    missing = [d.name for d in datasets if not d.csv.is_file()]
    if missing:
        command = f"uv run automl benchmark download {' '.join(missing)}"
        typer.echo(f"Error: download first: {command}", err=True)
        raise typer.Exit(code=1)


@app.command("estimate")
def estimate_command(
    names: Names,
    our_seed: OurSeeds = [1],  # noqa: B006 (Typer needs a list default)
    ag_seed: AgSeeds = [1, 2, 3],  # noqa: B006
    minutes: Minutes = None,
    retry_failed: bool = False,
    results: Results = RESULTS_FILE,
) -> None:
    """How long the runs that are not finished yet will take on this computer."""
    datasets = _datasets(names)
    _need_files(datasets)
    settings = _settings(our_seed, ag_seed, minutes, autogluon_side.PRESET, retry_failed, results)
    typer.echo(_estimate_text(datasets, settings))


@app.command("run")
def run_command(
    names: Names,
    our_seed: OurSeeds = [1],  # noqa: B006
    ag_seed: AgSeeds = [1, 2, 3],  # noqa: B006
    minutes: Minutes = None,
    preset: Annotated[str, typer.Option(help="AutoGluon preset")] = autogluon_side.PRESET,
    retry_failed: Annotated[bool, typer.Option(help="Run failed runs again")] = False,
    results: Results = RESULTS_FILE,
) -> None:
    """Run ours and AutoGluon for every dataset and seed. Stop and start again at any time.

    Our seeds that are not run now get a "deferred" row (planned for Phase 12).
    """
    datasets = _datasets(names)
    _need_files(datasets)
    try:
        autogluon_side.check_environment()
    except autogluon_side.AutoGluonError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    settings = _settings(our_seed, ag_seed, minutes, preset, retry_failed, results)
    typer.echo(_estimate_text(datasets, settings))
    try:
        skipped = run_benchmark(datasets, settings)
    except LockError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    if skipped:
        typer.echo(f"Skipped (not enough free memory): {', '.join(skipped)}")


@app.command("summarize")
def summarize_command(
    results: Results = RESULTS_FILE,
    out: Annotated[Path, typer.Option(help="The summary file")] = SUMMARY_FILE,
) -> None:
    """The table: dummy, ours and AutoGluon on the same rows, mean and spread per dataset."""
    try:
        with BenchmarkLock():
            upgrade_file(results)  # an old file gets the time columns once
    except LockError:
        pass  # a running benchmark already upgraded the file when it started
    rows = read_results(results)
    if rows.empty:
        typer.echo("No results yet.")
        raise typer.Exit(code=1)
    text = markdown(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(f"Saved: {out}")


@app.command("submit")
def submit_command(
    name: Annotated[str, typer.Argument(help="A Kaggle competition dataset")],
    seed: Annotated[int, typer.Option(help="Use this seed's run")] = 1,
    results: Results = RESULTS_FILE,
) -> None:
    """Prepare a Kaggle submission file (you upload it by hand)."""
    dataset = _datasets([name])[0]
    settings = get_settings()
    try:
        path = make_submission(
            dataset,
            run_folder(dataset, seed, results),
            max_mb=settings.max_upload_mb,
            max_rows=settings.max_rows,
        )
    except SubmissionError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Saved: {path}")
    typer.echo(f"Upload it by hand at https://www.kaggle.com/competitions/{dataset.ref}/submit")


# ---------- Phase 12: the final benchmark ----------


def _final_settings() -> FinalSettings:
    """Everything from benchmarks/final.yaml, datasets.yaml and .env (keys never shown)."""
    try:
        config = load_final_config()
        datasets = load_datasets()
    except (StopBenchmark, DatasetError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    names = [*config.minutes, *config.autogluon_long.datasets]
    _need_files(_datasets(names))
    app_settings = get_settings()
    return FinalSettings(
        config=config,
        datasets=datasets,
        max_mb=app_settings.max_upload_mb,
        max_rows=app_settings.max_rows,
        app=app_settings,
        # Only this one model: LLM_PROVIDER, LLM_FALLBACK and the cache are not used.
        make_backend=lambda: backend_for(app_settings, config.llm_provider, config.llm_model),
        database=app_settings.database_path,
    )


def _final_estimate_text(settings: FinalSettings) -> str:
    sizes: dict[str, int] = {}

    def rows_in(dataset) -> int:
        if dataset.name not in sizes:
            sizes[dataset.name] = labelled_rows(dataset, settings.max_mb, settings.max_rows)
        return sizes[dataset.name]

    return final_estimate(settings, rows_in)


@app.command("final")
def final_command() -> None:
    """Phase 12: variants A, B and C of our tool and AutoGluon (benchmarks/final.yaml).

    Stop and start again at any time: every finished run is one row, and runs that have
    a row are skipped. Stops only for the LLM's daily limit, a changed model or code, or
    a full disk."""
    settings = _final_settings()
    try:
        autogluon_side.check_environment()
    except autogluon_side.AutoGluonError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(_final_estimate_text(settings))
    try:
        run_final(settings)
    except DailyLimitReached as stop:
        typer.echo(f"Stopped: {stop}", err=True)
        raise typer.Exit(code=3) from None
    except (StopBenchmark, LockError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    _write_final_summary(settings.results_file, FINAL_SUMMARY_FILE, settings)


@app.command("final-estimate")
def final_estimate_command() -> None:
    """Phase 12: how long the runs without a row will take on this computer."""
    typer.echo(_final_estimate_text(_final_settings()))


@app.command("final-status")
def final_status_command() -> None:
    """Phase 12: runs finished, runs left, skipped runs and LLM calls today."""
    settings = _final_settings()
    jobs = plan_jobs(settings.config, settings.datasets)
    typer.echo(progress(settings, jobs))
    state = load_state(STATE_FILE)
    if state.get("continue_after"):
        after = when_text(datetime.fromisoformat(state["continue_after"]))
        typer.echo(f"Daily LLM limit reached: continue after {after}.")
    for key, info in sorted(state["skipped"].items()):
        typer.echo(f"Skipped for now: {key} ({info['reason']}, {info['at']})")
    rows = read_final(settings.results_file)
    failed = rows[rows["status"] != "ok"]
    for _, row in failed.iterrows():
        typer.echo(f"Failed: {row['dataset']} seed {row['seed']} {row['variant']}: {row['error']}")


@app.command("final-summarize")
def final_summarize_command(
    results: Results = FINAL_RESULTS,
    out: Annotated[Path, typer.Option(help="The summary file")] = FINAL_SUMMARY_FILE,
) -> None:
    """Phase 12: the summary table of the final benchmark."""
    settings = _final_settings()
    if not _write_final_summary(results, out, settings):
        typer.echo("No results yet.")
        raise typer.Exit(code=1)


def _write_final_summary(results: Path, out: Path, settings: FinalSettings) -> bool:
    rows = read_final(results)
    if rows.empty:
        return False
    text = final_markdown(rows, read_results(settings.phase5_file), list(settings.config.variants))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(f"Saved: {out}")
    return True
