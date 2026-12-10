"""Command line interface. Run it with: uv run automl --help"""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from automl_agent import __version__
from automl_agent.config import get_settings
from automl_agent.data.cleaner import LogEntry, clean, column_warnings, default_cleaning_plan
from automl_agent.data.loader import LoadError, load_csv
from automl_agent.data.profiler import ColumnProfile, DatasetProfile, profile_dataframe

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
