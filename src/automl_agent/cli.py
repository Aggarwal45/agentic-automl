"""Command line interface. Run it with: uv run automl --help"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from automl_agent import __version__
from automl_agent.config import get_settings
from automl_agent.data.cleaner import (
    CleaningError,
    LogEntry,
    clean,
    column_warnings,
    default_cleaning_plan,
)
from automl_agent.data.explore import ExploreError, ExploreResult, explore_file
from automl_agent.data.loader import LoadError, load_csv
from automl_agent.data.profiler import ColumnProfile, DatasetProfile, profile_dataframe
from automl_agent.data.splitter import SplitError

app = typer.Typer(help="Agentic AutoML command line.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Agentic AutoML: from a CSV and a goal to a tested model."""
    # An empty callback keeps "automl version" as a subcommand.
    # Without it, Typer would turn the only command into the whole app.


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(f"agentic-automl {__version__}")


@app.command()
def profile(file: Annotated[Path, typer.Argument(help="The CSV file to describe")]) -> None:
    """Describe every column of a CSV file and show what the default cleaning would change."""
    settings = get_settings()
    try:
        loaded = load_csv(file, max_mb=settings.max_upload_mb, max_rows=settings.max_rows)
    except LoadError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None

    result = profile_dataframe(
        loaded.data, encoding=loaded.encoding, separator=loaded.separator, notes=loaded.notes
    )
    cleaned = clean(loaded.data, default_cleaning_plan(result), mode="train")
    console = Console(width=max(Console().width, 120))
    _show_profile(console, file.name, result, column_warnings(cleaned.log))
    _show_cleaning_log(console, cleaned.log)


class ProblemChoice(StrEnum):
    binary = "binary"
    multiclass = "multiclass"
    regression = "regression"


class SplitChoice(StrEnum):
    random = "random"
    stratified = "stratified"
    group = "group"
    time = "time"


@app.command()
def explore(
    file: Annotated[Path, typer.Argument(help="The CSV file to explore")],
    target: Annotated[str, typer.Option(help="The column to predict")],
    problem_type: Annotated[
        ProblemChoice | None, typer.Option(help="Guessed from the target if not given")
    ] = None,
    split: Annotated[
        SplitChoice | None,
        typer.Option(help="Default: stratified for classes, random for numbers"),
    ] = None,
    split_column: Annotated[
        str | None, typer.Option(help="The group column or time column")
    ] = None,
    seed: Annotated[int | None, typer.Option(help="Default: RANDOM_SEED from settings")] = None,
    predict_file: Annotated[
        Path | None, typer.Option(help="A file to predict later: its columns are checked")
    ] = None,
    out: Annotated[Path, typer.Option(help="Folder for the run results")] = Path("artifacts"),
) -> None:
    """Split the data, lock the test set, then run EDA and leakage checks on training data."""
    settings = get_settings()
    try:
        result = explore_file(
            file,
            target,
            seed=settings.random_seed if seed is None else seed,
            max_mb=settings.max_upload_mb,
            max_rows=settings.max_rows,
            problem_type=problem_type.value if problem_type else None,
            split=split.value if split else None,
            split_column=split_column,
            predict_file=predict_file,
            artifacts_dir=out,
        )
    except (LoadError, CleaningError, SplitError, ExploreError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    console = Console(width=max(Console().width, 120))
    _show_explore(console, file.name, result)


# Everything printed from the file is wrapped in Text(...), so text inside a cell is
# shown as plain text and never read as formatting commands.


def _show_profile(
    console: Console, name: str, profile: DatasetProfile, extra: dict[str, list[str]]
) -> None:
    """Show the profile. `extra` holds warnings from cleaning, by column."""
    separator = {"\t": "tab"}.get(profile.separator, profile.separator)
    console.print(Text(f"File: {name}", style="bold"))
    console.print(
        f"{profile.rows:,} rows, {profile.n_columns} columns, separator '{separator}', "
        f"encoding {profile.encoding}, exact duplicate rows: {profile.duplicate_rows}"
    )
    for note in profile.notes:
        console.print(Text(f"Note: {note}"))

    table = Table(title="Columns", show_lines=True)
    table.add_column("Column", no_wrap=True)
    table.add_column("Meaning")
    table.add_column("Missing", justify="right")
    table.add_column("Unique", justify="right")
    table.add_column("Details")
    table.add_column("Warnings", style="yellow")
    for col in profile.columns:
        table.add_row(
            Text(col.name),
            col.kind,
            f"{col.missing_pct}%",
            str(col.n_unique),
            Text(_details(col)),
            Text("\n".join(col.warnings + extra.get(col.name, []))),
        )
    console.print(table)


def _details(col: ColumnProfile) -> str:
    if col.kind == "number":
        return (
            f"min {col.minimum:g}, median {col.median:g}, max {col.maximum:g}\n"
            f"skew {col.skew}, outliers {col.outliers}"
        )
    if col.kind == "date" and col.date_formats:
        return "formats: " + ", ".join(col.date_formats)
    return "e.g. " + " | ".join(col.samples)


def _show_cleaning_log(console: Console, log: list[LogEntry]) -> None:
    table = Table(title="Default cleaning plan: what it changes", show_lines=False)
    table.add_column("Step", no_wrap=True)
    table.add_column("Column", no_wrap=True)
    table.add_column("Values changed", justify="right")
    table.add_column("Became missing", justify="right")
    table.add_column("Type converted", justify="right")
    table.add_column("Rows removed", justify="right")
    table.add_column("Note")
    for entry in log:
        table.add_row(
            entry.action,
            Text(entry.column or "-"),
            str(entry.cells_changed),
            str(entry.became_missing),
            str(entry.cells_converted),
            str(entry.rows_removed),
            Text(entry.note),
        )
    console.print(table)
    console.print(
        "Values changed: the value itself was edited, or became missing.\n"
        "Type converted: same value, stored as a number or date instead of text.\n"
        "Outliers are only reported, never deleted. Nothing was saved."
    )


def _show_explore(console: Console, name: str, result: ExploreResult) -> None:
    config, info = result.config, result.split
    removed = result.rows_loaded - result.rows_cleaned
    console.print(Text(f"File: {name}", style="bold"))
    console.print(
        f"{result.rows_loaded:,} rows loaded, {removed:,} removed by cleaning "
        f"(missing target or exact duplicates), {result.rows_cleaned:,} used."
    )
    guessed = " (guessed: use --problem-type to change)" if result.problem_type_guessed else ""
    console.print(Text(f"Target: {config.target}, problem type: {config.problem_type}{guessed}"))
    column = f", column '{config.split_column}'" if config.split_column else ""
    console.print(Text(f"Split: {config.split}{column}, seed {config.seed}"))
    for warning in result.warnings:
        console.print(Text(f"Warning: {warning}", style="yellow"))
    _show_split(console, info)
    _show_eda(console, result)
    _show_leakage(console, result)
    console.print(Text(f"Run folder: {result.run_dir}", style="bold"))
    console.print(
        "Test set saved and locked. It was not opened. "
        "EDA and leakage checks used the training rows only."
    )


def _show_split(console: Console, info) -> None:
    table = Table(title="Split")
    table.add_column("Part")
    table.add_column("Rows", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Details")
    for part, rows in (("train", info.rows_train), ("test", info.rows_test)):
        details = []
        if info.class_shares:
            shares = info.class_shares[part]
            details.append("classes: " + ", ".join(f"{c} {s:.1%}" for c, s in shares.items()))
        if info.groups:
            details.append(f"groups: {info.groups[part]}")
        if info.time_range:
            details.append("from {} to {}".format(*info.time_range[part]))
        table.add_row(part, f"{rows:,}", f"{rows / info.rows_total:.1%}", Text("\n".join(details)))
    console.print(table)
    if info.not_features:
        console.print(Text(f"Not used as features: {', '.join(info.not_features)}"))
    console.print(f"CV folds: {info.n_folds} x {info.fold_kind}, saved once for all models.")


def _show_eda(console: Console, result: ExploreResult) -> None:
    eda = result.eda
    console.print(Text(f"EDA ({eda.made_from}, {eda.rows:,} rows)", style="bold"))
    if eda.class_balance:
        counts = ", ".join(f"{c}: {n}" for c, n in eda.class_balance["counts"].items())
        console.print(Text(f"Classes: {counts}"))
    else:
        t = eda.target
        console.print(
            f"Target: min {t['min']:g}, median {t['median']:g}, max {t['max']:g}, skew {t['skew']}"
        )
    if eda.target_correlations:
        top = ", ".join(f"{c['column']} {c['value']:+.2f}" for c in eda.target_correlations[:5])
        console.print(Text(f"Strongest correlations with the target: {top}"))
    missing = sorted(((p, c) for c, p in eda.missing_pct.items() if p > 0), reverse=True)[:5]
    if missing:
        console.print(Text("Most missing: " + ", ".join(f"{c} {p}%" for p, c in missing)))
    console.print(f"{len(eda.plots)} plots saved in the eda folder.")


def _show_leakage(console: Console, result: ExploreResult) -> None:
    report = result.leakage
    if not report.findings:
        console.print("Leakage checks: nothing suspicious found.")
        return
    table = Table(title=f"Possible leakage (single-column score: {report.metric})")
    table.add_column("Column", no_wrap=True)
    table.add_column("Check")
    table.add_column("Why")
    table.add_column("Action")
    for finding in report.findings:
        action = "dropped" if finding.action == "drop" else "ask the user"
        table.add_row(Text(finding.column), finding.check, Text(finding.detail), action)
    console.print(table)
