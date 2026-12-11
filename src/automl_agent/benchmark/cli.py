"""Benchmark commands: uv run automl benchmark --help

Run them from the project folder (paths such as benchmarks/ and .venv-autogluon/ are
relative to it).
"""

from pathlib import Path
from typing import Annotated

import typer

from automl_agent.benchmark import autogluon_side
from automl_agent.benchmark.datasets import DatasetError, load_datasets, pick
from automl_agent.benchmark.download import DownloadError, download
from automl_agent.benchmark.estimate import as_text, estimate
from automl_agent.benchmark.results import (
    RESULTS_FILE,
    BenchmarkLock,
    LockError,
    read_results,
    upgrade_file,
)
from automl_agent.benchmark.runner import BenchmarkSettings, labelled_rows, run_benchmark
from automl_agent.benchmark.submit import SubmissionError, make_submission, run_folder
from automl_agent.benchmark.summarize import markdown
from automl_agent.config import get_settings

app = typer.Typer(help="Phase 5: benchmark against AutoGluon (no LLM).", no_args_is_help=True)

Names = Annotated[list[str], typer.Argument(help="Dataset names from benchmarks/datasets.yaml")]
Results = Annotated[Path, typer.Option(help="The results CSV")]
SUMMARY_FILE = Path("benchmarks/results/summary.md")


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
