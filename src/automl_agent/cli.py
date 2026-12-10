"""Command line interface. Run it with: uv run automl --help"""

import typer

from automl_agent import __version__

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
