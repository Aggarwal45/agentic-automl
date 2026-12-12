"""Command line interface. Run it with: uv run automl --help"""

import json
import re
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from automl_agent import __version__
from automl_agent.agent.default_plan import did_you_mean, task_for_column, with_user_choices
from automl_agent.agent.loop import AGENT_LOG_FILE, Agent, log_lines
from automl_agent.agent.planner import Decision, Planner, PlanningError
from automl_agent.agent.providers import check_models, make_client, setup_problems
from automl_agent.agent.reporter import explainer
from automl_agent.agent.validator import check_task_against_data
from automl_agent.benchmark.cli import app as benchmark_app
from automl_agent.config import get_settings
from automl_agent.data.cleaner import (
    CleaningError,
    LogEntry,
    clean,
    column_warnings,
    default_cleaning_plan,
)
from automl_agent.data.explore import ExploreError, ExploreResult, explore_file, new_run_id
from automl_agent.data.loader import LoadError, load_csv
from automl_agent.data.profiler import ColumnProfile, DatasetProfile, profile_dataframe
from automl_agent.data.safe_csv import write_safe_csv
from automl_agent.data.splitter import SplitError
from automl_agent.evals.cli import app as evals_app
from automl_agent.ml.export import ModelFileError
from automl_agent.ml.final_test import FinalTestError
from automl_agent.ml.metrics import NAMES, shown
from automl_agent.ml.predict import PredictError, predict_file
from automl_agent.ml.run import EXPLANATION_FILE, RunResult, finish_run, run_file
from automl_agent.ml.target import TargetError
from automl_agent.ml.train_run import (
    DecisionsNeeded,
    TrainError,
    TrainResult,
    load_cleaning_plan,
    load_plan,
    train_file,
)
from automl_agent.ml.trainer import ModelResult
from automl_agent.ml.tuner import DEFAULT_TRIALS, TuningError
from automl_agent.schemas import ALLOWED_METRICS, Metric, TaskSpec
from automl_agent.services.db import read_calls

app = typer.Typer(help="Agentic AutoML command line.", no_args_is_help=True)
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(evals_app, name="evals")


@app.callback()
def main() -> None:
    """Agentic AutoML: from a CSV and a goal to a tested model."""
    # This callback also keeps "automl version" as a subcommand.
    # Without it, Typer would turn the only command into the whole app.
    safe_output(sys.stdout)
    safe_output(sys.stderr)


def safe_output(stream) -> None:
    """A character the terminal cannot show (for example a special hyphen in an LLM
    answer, on a Windows code page) becomes '?' instead of crashing a finished run."""
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")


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


@app.command()
def train(
    file: Annotated[Path, typer.Argument(help="The CSV file to train on")],
    target: Annotated[str, typer.Option(help="The column to predict")],
    plan: Annotated[
        Path | None, typer.Option(help="A PipelinePlan JSON file. Default: automatic settings")
    ] = None,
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
    metric: Annotated[
        str | None, typer.Option(help="Default: chosen from the problem type and class balance")
    ] = None,
    positive_label: Annotated[
        str | None, typer.Option(help="Binary only: the class that counts as positive")
    ] = None,
    keep: Annotated[
        list[str] | None, typer.Option(help="Keep a column the leakage checks asked about")
    ] = None,
    drop: Annotated[
        list[str] | None, typer.Option(help="Drop a column the leakage checks asked about")
    ] = None,
    max_minutes: Annotated[
        float | None, typer.Option(help="Default: RUN_MAX_MINUTES from settings")
    ] = None,
    out: Annotated[Path, typer.Option(help="Folder for the run results")] = Path("artifacts"),
) -> None:
    """Split, check for leaks, then train every model of a plan on the same CV folds."""
    settings = get_settings()
    command = _base_command(
        file,
        target,
        plan=plan,
        problem_type=problem_type,
        split=split,
        split_column=split_column,
        seed=seed,
        metric=metric,
        positive_label=positive_label,
        keep=keep,
        drop=drop,
        max_minutes=max_minutes,
        out=out,
    )
    minutes = settings.run_max_minutes if max_minutes is None else max_minutes
    try:
        if metric is not None and metric not in Metric.__args__:
            raise TrainError(f"Unknown metric '{metric}'. Choose one of: {', '.join(NAMES)}.")
        result = train_file(
            file,
            target,
            seed=settings.random_seed if seed is None else seed,
            max_mb=settings.max_upload_mb,
            max_rows=settings.max_rows,
            time_limit_seconds=60 * minutes,
            plan=load_plan(plan) if plan else None,
            problem_type=problem_type.value if problem_type else None,
            split=split.value if split else None,
            split_column=split_column,
            metric=metric,
            positive_label=positive_label,
            keep=keep or [],
            drop=drop or [],
            artifacts_dir=out,
        )
    except DecisionsNeeded as needed:
        _show_decisions(needed, command)
        raise typer.Exit(code=2) from None
    except (LoadError, CleaningError, SplitError, ExploreError, TrainError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    console = Console(width=max(Console().width, 120))
    _show_training(console, file.name, result)


RUN_ERRORS = (
    LoadError,
    CleaningError,
    SplitError,
    ExploreError,
    TrainError,
    TuningError,
    TargetError,
    FinalTestError,
    ModelFileError,
)


@app.command()
def run(
    file: Annotated[Path, typer.Argument(help="The CSV file to learn from")],
    target: Annotated[
        str | None, typer.Option(help="The column to predict. Not needed with --query")
    ] = None,
    query: Annotated[
        str | None,
        typer.Option(help='Your goal in plain words, for example "predict who will cancel"'),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Do not ask: train with the understood task"),
    ] = False,
    plan: Annotated[
        Path | None, typer.Option(help="A PipelinePlan JSON file. Default: automatic settings")
    ] = None,
    cleaning_plan: Annotated[
        Path | None,
        typer.Option(help="A CleaningPlan JSON file, for example cleaning_plan.json of a run"),
    ] = None,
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
    metric: Annotated[
        str | None, typer.Option(help="Default: chosen from the problem type and class balance")
    ] = None,
    positive_label: Annotated[
        str | None, typer.Option(help="Binary only: the class that counts as positive")
    ] = None,
    keep: Annotated[
        list[str] | None, typer.Option(help="Keep a column the leakage checks asked about")
    ] = None,
    drop: Annotated[
        list[str] | None, typer.Option(help="Drop a column the leakage checks asked about")
    ] = None,
    sensitive: Annotated[
        list[str] | None, typer.Option(help="A column to check fairness for (can repeat)")
    ] = None,
    trials: Annotated[
        int, typer.Option(min=1, help="At most this many tuning trials per model")
    ] = DEFAULT_TRIALS,
    max_minutes: Annotated[
        float | None, typer.Option(help="Default: RUN_MAX_MINUTES from settings")
    ] = None,
    out: Annotated[Path, typer.Option(help="Folder for the run results")] = Path("artifacts"),
) -> None:
    """Everything: train, tune the best 2 models, test once, save the model and a report.

    With --query, the LLM (or, without one, simple rules) works out the task and the
    cleaning plan. You confirm the task before anything is trained. Then the agent trains
    the default plan (round 0) and lets the LLM try to beat it in up to 3 more rounds.
    """
    settings = get_settings()
    if target is None and query is None:
        typer.echo(
            'Error: give your goal with --query "<goal>", or the column with --target COLUMN.',
            err=True,
        )
        raise typer.Exit(code=1)
    flags = {
        "problem_type": problem_type.value if problem_type else None,
        "split": split.value if split else None,
        "split_column": split_column,
        "metric": metric,
        "positive_label": positive_label,
    }
    fixed = {
        "query": query,
        "yes": yes,
        "plan": plan,
        "cleaning_plan": cleaning_plan,
        "seed": seed,
        "keep": keep,
        "drop": drop,
        "sensitive": sensitive,
        "trials": None if trials == DEFAULT_TRIALS else trials,
        "max_minutes": max_minutes,
        "out": out,
    }

    def command_for(column: str | None, **changes) -> list[str]:
        """The user's command again, with the task and cleaning plan written out."""
        return _base_command(file, column, command="run", **(fixed | flags | changes))

    seed = settings.random_seed if seed is None else seed
    minutes = settings.run_max_minutes if max_minutes is None else max_minutes
    console = Console(width=max(Console().width, 120))
    planner = None
    options = dict(flags)
    try:
        if metric is not None and metric not in Metric.__args__:
            raise TrainError(f"Unknown metric '{metric}'. Choose one of: {', '.join(NAMES)}.")
        user_plan = load_plan(plan) if plan else None
        user_cleaning = load_cleaning_plan(cleaning_plan) if cleaning_plan else None
        if query is None:
            options["cleaning_plan"] = user_cleaning
        else:
            planner, planned = _plan_with_llm(
                console,
                settings,
                file,
                query,
                target,
                flags,
                user_plan,
                user_cleaning,
                seed,
                yes,
                command_for,
            )
            options |= planned
            target = options.pop("target")
        result = run_file(
            file,
            target,
            seed=seed,
            max_mb=settings.max_upload_mb,
            max_rows=settings.max_rows,
            time_limit_seconds=60 * minutes,
            n_trials=trials,
            sensitive=sensitive or [],
            plan=user_plan,
            keep=keep or [],
            drop=drop or [],
            artifacts_dir=out,
            query=query,
            **options,
        )
    except DecisionsNeeded as needed:
        if planner is None:
            _show_decisions(needed, command_for(target))
        else:
            again = _task_flags(options) | {"cleaning_plan": needed.run_dir / "cleaning_plan.json"}
            _show_decisions(needed, command_for(target, **again))
        raise typer.Exit(code=2) from None
    except PlanningError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    except RUN_ERRORS as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    _show_training(console, file.name, result.trained, tested=True)
    if planner is not None:
        _show_agent(console, result.run_dir)
    _show_run(console, result)
    if planner is not None:
        _show_planning(console, planner)
        _show_explanation(console, result.run_dir)


TASK_FLAGS = ("problem_type", "split", "split_column", "metric", "positive_label")


def _task_flags(options: dict) -> dict:
    return {name: options.get(name) for name in TASK_FLAGS}


def _plan_with_llm(
    console, settings, file, query, target, flags, user_plan, user_cleaning, seed, yes, command_for
) -> tuple[Planner, dict]:
    """Understand the task (and confirm it), then the cleaning plan. Returns run options,
    with the agent loop and the final explanation."""
    run_id = new_run_id()
    client = make_client(settings, run_id=run_id, seed=seed, use_cache=True)
    for problem in setup_problems(settings):
        console.print(Text(f"Warning: {problem}", style="yellow"))
    if not client.enabled:
        console.print("No LLM is used (LLM_PROVIDER=none): built-in rules decide.")
    planner = Planner(client, query, settings.llm_max_input_tokens)
    loaded = load_csv(file, max_mb=settings.max_upload_mb, max_rows=settings.max_rows)
    profile = profile_dataframe(
        loaded.data, encoding=loaded.encoding, separator=loaded.separator, notes=loaded.notes
    )
    options: dict = {"run_id": run_id}
    if target is None:
        task = _confirmed_task(console, planner, profile, loaded.data, flags, yes, command_for)
        target = task.target
        options |= {name: getattr(task, name) for name in TASK_FLAGS}
        options |= {"task_reason": task.reason, "task_confidence": task.confidence}
    else:
        planner.user_task()
    if target not in loaded.data.columns:
        raise ExploreError(f"The target '{target}' is not a column.")
    if user_cleaning is not None:
        planner.user_cleaning_plan()
        cleaning = user_cleaning
    else:
        cleaning = planner.cleaning_plan(profile, loaded.data, target)
    agent = Agent(
        client,
        query,
        settings.llm_max_input_tokens,
        settings.agent_max_llm_rounds,
        database=settings.database_path,
        first_made_by="your plan" if user_plan is not None else "default plan",
        on_start=planner.save,
    )
    options |= {
        "target": target,
        "cleaning_plan": cleaning,
        "improve": agent.improve,
        "explainer": explainer(client, query),
    }
    return planner, options


def _confirmed_task(console, planner, profile, data, flags, yes, command_for) -> TaskSpec:
    task = _with_flags(planner.understand(profile, data), flags)
    decision = planner.decisions[-1]
    _show_task(console, task, decision)
    if not task.supported:
        console.print(
            Text(
                "This goal is not supported. Version 1 predicts one column of a table: "
                "two classes, more classes, or a number. Nothing was trained.",
                style="bold yellow",
            )
        )
        raise typer.Exit(code=3)
    if task.alternatives:
        task = _choose_target(console, planner, task, profile, data, flags, yes)
    problems = check_task_against_data(task, profile, data)
    explicit = command_for(task.target, **{n: getattr(task, n) for n in TASK_FLAGS})
    if problems:
        for problem in problems:
            console.print(Text(f"Problem: {problem}", style="yellow"))
        console.print(
            "The task does not fit the data. Nothing was trained. Correct it, for example:"
        )
        print_command(console, explicit)
        raise typer.Exit(code=1)
    if yes or typer.confirm("Train with these settings?", default=True):
        return task
    console.print("Nothing was trained. To change the task, edit and run:")
    print_command(console, explicit)
    raise typer.Exit(code=0)


def print_command(console: Console, parts: list[str]) -> None:
    """A command the user copies: always on ONE line. soft_wrap=True stops Rich from
    breaking it at the console width (a long path would otherwise split it in two)."""
    console.print(Text("  " + " ".join(parts)), soft_wrap=True)


def _choose_target(console, planner, task, profile, data, flags, yes) -> TaskSpec:
    """The LLM saw more than one possible target: the user chooses (or --yes keeps it)."""
    question = did_you_mean(task)
    if yes:
        console.print(
            Text(f"{question} Using '{task.target}' (--yes). Give --target to choose another.")
        )
        return task
    names = [task.target, *task.alternatives]
    chosen = typer.prompt(f"{question} Column to predict", default=task.target)
    while chosen not in names:
        console.print(Text("Choose one of: " + ", ".join(names)))
        chosen = typer.prompt("Column to predict", default=task.target)
    if chosen == task.target:
        return task
    reason = f"You chose '{chosen}' instead of '{task.target}'."
    new = task_for_column(chosen, profile, data, 1.0, reason)
    if task.metric_quote and task.metric in ALLOWED_METRICS[new.problem_type]:
        new = new.model_copy(update={"metric": task.metric, "metric_quote": task.metric_quote})
    planner.user_task()
    new = _with_flags(new, flags)
    _show_task(console, new, planner.decisions[-1])
    return new


def _with_flags(task: TaskSpec, flags: dict) -> TaskSpec:
    """Options the user typed win over the understood task."""
    try:
        return with_user_choices(task, flags)
    except ValueError as error:
        raise TrainError(f"The understood task and your options do not fit: {error}") from None


@app.command()
def predict(
    run_folder: Annotated[Path, typer.Argument(help="The folder of a finished run")],
    file: Annotated[Path, typer.Argument(help="The CSV file with new rows")],
    out: Annotated[
        Path | None, typer.Option(help="Where to save. Default: <file>_predictions.csv")
    ] = None,
) -> None:
    """Predict every row of a new CSV file with a saved model. Keeps the row order."""
    settings = get_settings()
    out = out or file.with_name(f"{file.stem}_predictions.csv")
    try:
        if out.resolve() == file.resolve():
            raise PredictError("The output file cannot be the input file.")
        result = predict_file(
            run_folder, file, max_mb=settings.max_upload_mb, max_rows=settings.max_rows
        )
    except (LoadError, CleaningError, PredictError, ModelFileError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    write_safe_csv(result.table, out)  # no cell can run as a spreadsheet formula
    console = Console(width=max(Console().width, 120))
    console.print(Text(f"{len(result.table):,} rows predicted, in the same order as {file.name}."))
    predicted = result.table[result.column]
    if not pd.api.types.is_numeric_dtype(predicted):
        counts = predicted.value_counts()
        console.print(Text("Predictions: " + ", ".join(f"{c}: {n}" for c, n in counts.items())))
    console.print(Text(f"Saved: {out}", style="bold"))


@app.command()
def report(
    run_folder: Annotated[Path, typer.Argument(help="The folder of a tested run")],
) -> None:
    """Build the report again from the saved files. Never opens the test set again."""
    try:
        problems, path = finish_run(run_folder)
    except (TrainError, ModelFileError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from None
    console = Console(width=max(Console().width, 120))
    for problem in problems:
        console.print(Text(f"Problem: {problem}", style="yellow"))
    if path is None:
        raise typer.Exit(code=1)
    console.print(Text(f"Report: {path}", style="bold"))
    console.print("Built from saved files. The test set was not opened again.")


API_HOST = "127.0.0.1"  # never 0.0.0.0: the API has no login (Phase 9)


@app.command()
def api(port: Annotated[int, typer.Option(min=1, max=65535, help="The port")] = 8000) -> None:
    """Start the API on this computer only (127.0.0.1). Open /docs in a browser."""
    import uvicorn

    typer.echo(f"API on http://{API_HOST}:{port}/docs (this computer only). Ctrl+C stops it.")
    typer.echo("Start the worker too, in another terminal: uv run automl worker")
    uvicorn.run("automl_agent.api.main:app", host=API_HOST, port=port)


@app.command()
def worker() -> None:
    """Work on queued runs in the background, one at a time. Ctrl+C stops it."""
    from automl_agent.services.worker import Worker

    settings = get_settings()
    found = Worker(settings)
    typer.echo(f"Worker {found.worker_id} is waiting for runs. Ctrl+C stops it.")
    for problem in setup_problems(settings):
        typer.echo(f"Warning: {problem}")
    try:
        found.run_forever()
    except KeyboardInterrupt:
        typer.echo("Worker stopped.")


APP_FILE = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


def app_command_line(port: int, max_upload_mb: int) -> list[str]:
    """Streamlit on this computer only, without Streamlit's usage statistics, toolbar and
    Deploy button (the same values as .streamlit/config.toml)."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
        "--server.address",
        API_HOST,
        "--server.port",
        str(port),
        "--server.maxUploadSize",
        str(max_upload_mb),
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",
    ]


@app.command("app")
def app_(port: Annotated[int, typer.Option(min=1, max=65535, help="The port")] = 8501) -> None:
    """Start the Streamlit app on this computer only (127.0.0.1)."""
    import subprocess

    settings = get_settings()
    typer.echo(f"App on http://{API_HOST}:{port} (this computer only). Ctrl+C stops it.")
    if settings.app_mode == "local":
        typer.echo("Local mode: start the API and the worker too, each in its own terminal:")
        typer.echo("  uv run automl api      and      uv run automl worker")
    else:
        typer.echo("Demo mode: the app starts its own single worker (no API, no worker command).")
        typer.echo("It deletes finished runs older than 24 hours in ARTIFACTS_DIR.")
    try:
        subprocess.run(app_command_line(port, settings.max_upload_mb), check=False)
    except KeyboardInterrupt:
        typer.echo("App stopped.")


@app.command("make-demo-runs")
def make_demo_runs(
    out: Annotated[Path, typer.Option(help="Where the examples go (demo_runs/ is in Git)")] = Path(
        "demo_runs"
    ),
) -> None:
    """Make the finished examples of the public demo (Phase 11) from the 3 shareable
    samples, with the demo's limits. Shows the time and peak memory of each run.

    Uses the LLM set in .env (about 20 calls). Works in its own new folder under
    artifacts/demo_build, so your other runs are not touched.
    """
    from automl_agent.services import db as database
    from automl_agent.services import demo

    work = Path(get_settings().artifacts_dir) / "demo_build" / new_run_id()
    settings = get_settings().model_copy(
        update={"artifacts_dir": work, "database_path": work / "automl.db"}
    )
    for problem in setup_problems(settings):
        typer.echo(f"Warning: {problem}")
    typer.echo(f"Running the samples one at a time (at most {demo.MAX_MINUTES} minutes each)...")
    built = demo.build_examples(settings, out)
    table = Table("Sample", "Status", "Minutes", "Peak memory (GB)", "Problems")
    for b in built:
        table.add_row(
            b.sample, b.status, f"{b.minutes:.2f}", f"{b.peak_gb:.2f}", "; ".join(b.problems)
        )
    Console(width=max(Console().width, 120)).print(table)
    calls = database.count_llm_calls_since(settings.database_path, "0")
    typer.echo(f"LLM calls sent: {calls}. Work folder: {work}")
    if any(b.problems for b in built):
        typer.echo("Not exported: fix the problems above first.", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Exported to {out}/ (without the data rows). Check them, then commit them.")


@app.command("check-llm")
def check_llm() -> None:
    """Send one tiny request to each configured model. Shows success, model and speed.

    Keys are never shown. A model that is not configured is shown as "skipped".
    """
    settings = get_settings()
    console = Console(width=max(Console().width, 120))
    console.print(
        f"LLM_PROVIDER={settings.llm_provider}, LLM_FALLBACK={settings.llm_fallback}. "
        "Sending one tiny request to each configured model..."
    )
    results = check_models(settings)
    table = Table(title="LLM check")
    for column in ("Name", "Model", "Result", "Seconds", "Tokens in/out", "Detail"):
        table.add_column(
            column, justify="right" if column in {"Seconds", "Tokens in/out"} else "left"
        )
    styles = {"ok": "green", "failed": "red", "skipped": "dim"}
    for r in results:
        tokens = "-" if r.input_tokens is None else f"{r.input_tokens}/{r.output_tokens}"
        table.add_row(
            r.name,
            Text(r.model),
            Text(r.status, style=styles[r.status]),
            "-" if r.seconds is None else f"{r.seconds:.2f}",
            tokens,
            Text(r.detail),
        )
    console.print(table)
    for problem in setup_problems(settings):
        console.print(Text(f"Warning: {problem}", style="yellow"))
    if not any(r.status == "ok" for r in results):
        console.print("No model answered correctly. Runs will use the built-in defaults.")
        raise typer.Exit(code=1)


@app.command("llm-calls")
def llm_calls(
    run: Annotated[
        str | None, typer.Option(help="Only the calls of this run (folder name)")
    ] = None,
    last: Annotated[int, typer.Option(min=1, help="Show the last N calls")] = 30,
) -> None:
    """Show the logged LLM calls (tokens, time, status). Keys and prompts are never logged."""
    settings = get_settings()
    rows = read_calls(settings.database_path, run_id=run, last=None if run else last)
    console = Console(width=max(Console().width, 140))
    if not rows:
        console.print("No LLM calls logged yet.")
        return
    table = Table(title=f"LLM calls ({settings.database_path})")
    columns = ["Time", "Run", "Purpose", "Provider", "Model", "Prompt", "Try", "In", "Out"]
    for column in columns + ["Seconds", "Status", "Error"]:
        table.add_column(column)
    for r in rows:
        table.add_row(
            r["time"],
            Text(r["run_id"]),
            r["purpose"],
            r["provider"],
            Text(r["model"]),
            r["prompt_version"],
            str(r["attempt"]),
            _number_or_dash(r["input_tokens"]),
            _number_or_dash(r["output_tokens"]),
            _number_or_dash(r["seconds"]),
            r["status"],
            Text(short_error(r["error"] or "")),
        )
    console.print(table)
    tokens_in = sum(r["input_tokens"] or 0 for r in rows)
    tokens_out = sum(r["output_tokens"] or 0 for r in rows)
    console.print(f"{len(rows)} calls, {tokens_in:,} input and {tokens_out:,} output tokens.")


SHORT_ERROR_LENGTH = 60
ERROR_CODE = re.compile(r"Error code: (\d+)")
ERROR_STATUS = re.compile(r"[\"']status[\"']:\s*[\"']([A-Z_]+)[\"']")
ERROR_MESSAGE = re.compile(r"[\"']message[\"']:\s*[\"']([^\"']+)")


def short_error(text: str) -> str:
    """One short line for the table, for example "503 UNAVAILABLE: This model is ...".
    The full text stays in SQLite."""
    code, status, message = (p.search(text) for p in (ERROR_CODE, ERROR_STATUS, ERROR_MESSAGE))
    if code or message:
        head = " ".join(m.group(1) for m in (code, status) if m)
        text = f"{head}: {message.group(1)}" if message else head
    text = " ".join(text.split())
    if len(text) <= SHORT_ERROR_LENGTH:
        return text
    return text[: SHORT_ERROR_LENGTH - 3] + "..."


def _number_or_dash(value) -> str:
    return "-" if value is None else str(value)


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
    if eda.plot_rows is not None and eda.plot_rows < eda.rows:
        console.print(Text(f"Plots drawn from a random sample of {eda.plot_rows:,} rows."))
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


# ---------- train ----------


def _quote(value: str) -> str:
    return f'"{value}"' if any(ch in value for ch in " '&|;<>()$`") else value


def _base_command(file: Path, target: str | None, command: str = "train", **options) -> list[str]:
    """The user's command again, so it can be printed with the missing choices added."""
    parts = ["uv", "run", "automl", command, _quote(str(file))]
    if target is not None:
        parts += ["--target", _quote(target)]
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parts += [flag] if value else []
        elif name in {"keep", "drop", "sensitive"}:
            for column in value or []:
                parts += [flag, _quote(column)]
        elif value is not None and not (name == "out" and value == Path("artifacts")):
            parts += [flag, _quote(str(value.value if isinstance(value, StrEnum) else value))]
    return parts


def _show_decisions(needed: DecisionsNeeded, command: list[str]) -> None:
    """Training did not start. Say what to choose and print the exact command."""
    lines = ["Training did not start: please choose first. Nothing was trained."]
    extra: list[str] = []
    if needed.leak_columns:
        lines.append("")
        lines.append("These columns may give away the answer. Keep or drop each one:")
        for column, reasons in needed.leak_columns.items():
            lines.append(f"  {column}: {'; '.join(reasons)}")
            extra += ["--drop", _quote(column)]
    if needed.positive_classes:
        lines.append("")
        classes = ", ".join(f"'{c}'" for c in needed.positive_classes)
        lines.append(f"Which class is the positive one (the one you want to find)? {classes}")
        lines.append("Run one of these:")
        for name in needed.positive_classes:
            full = command + extra + ["--positive-label", _quote(name)]
            lines.append("  " + " ".join(full))
    else:
        lines.append("Run this:")
        lines.append("  " + " ".join(command + extra))
    if needed.leak_columns:
        lines.append("To keep a column instead, change its --drop to --keep.")
    lines.append(f"The split and leakage report are in {needed.run_dir}; a re-run makes a new")
    lines.append("run folder with the same split (same seed).")
    typer.echo("\n".join(lines), err=True)


def _show_training(console: Console, name: str, result: TrainResult, tested: bool = False) -> None:
    explored, task = result.explore, result.task
    console.print(Text(f"File: {name}", style="bold"))
    removed = explored.rows_loaded - explored.rows_cleaned
    console.print(
        f"{explored.rows_cleaned:,} rows after cleaning ({removed:,} removed), "
        f"{explored.split.rows_train:,} for training, {explored.split.rows_test:,} locked away."
    )
    guessed = " (guessed: use --problem-type to change)" if explored.problem_type_guessed else ""
    console.print(Text(f"Target: {task.target}, problem type: {task.problem_type}{guessed}"))
    console.print(Text(f"Classes: {_mapping_text(result)}"))
    column = f", column '{task.split_column}'" if task.split_column else ""
    console.print(
        Text(
            f"Split: {task.split}{column}, seed {explored.config.seed}. CV: {result.n_folds} x "
            f"{explored.split.fold_kind}, the same folds for every model."
        )
    )
    console.print(Text(f"Metric: {NAMES[task.metric]} ({task.metric})"))
    for warning in explored.warnings:
        console.print(Text(f"Warning: {warning}", style="yellow"))
    _show_columns(console, result)
    _show_comparison(console, result)
    if tested:
        return
    console.print(Text(f"Run folder: {result.run_dir}", style="bold"))
    console.print(
        "Test set locked and not opened. Every score above comes from the CV folds of the "
        "training rows."
    )


def _mapping_text(result: TrainResult) -> str:
    mapping = result.mapping
    if not mapping.classes:
        return "none (regression)"
    text = ", ".join(f"{code} = '{c}'" for code, c in enumerate(mapping.classes))
    if mapping.positive_label is not None:
        how = "you chose it" if mapping.positive_chosen_by == "user" else "chosen automatically"
        text += f"; positive class: '{mapping.positive_label}' ({how})"
    return text


def _show_columns(console: Console, result: TrainResult) -> None:
    table = Table(title="Columns given to the models")
    table.add_column("Column", no_wrap=True)
    table.add_column("How it is prepared (fitted inside each fold)")
    for column, rule in result.recipe.rules.items():
        table.add_row(Text(column), Text(rule.note))
    console.print(table)
    if result.recipe.excluded:
        table = Table(title="Columns not used")
        table.add_column("Column", no_wrap=True)
        table.add_column("Why")
        for column, why in result.recipe.excluded.items():
            table.add_row(Text(column), Text(why))
        console.print(table)
    if result.kept:
        console.print(Text(f"Kept by your choice: {', '.join(result.kept)}"))


def _show_comparison(console: Console, result: TrainResult) -> None:
    metric = result.task.metric
    order = {"ok": 0, "failed": 1, "skipped": 2}
    rows = sorted(result.results, key=lambda r: (order[r.status], -(r.mean or 0)))
    dummy = next((r for r in result.results if r.model == "dummy" and r.status == "ok"), None)
    table = Table(title=f"Model comparison: {NAMES[metric]} on {result.n_folds} CV folds")
    table.add_column("Model", no_wrap=True)
    table.add_column(f"CV {NAMES[metric]}", justify="right")
    table.add_column("Spread", justify="right")
    table.add_column("Train", justify="right")
    table.add_column("Fold scores")
    table.add_column("Seconds", justify="right")
    table.add_column("Beats dummy")
    table.add_column("Status")
    for row in rows:
        table.add_row(*_comparison_row(row, metric, dummy))
    console.print(table)
    lower = metric in {"log_loss", "rmse", "mae", "rmsle"}
    console.print(
        f"{'Lower' if lower else 'Higher'} is better. Spread: standard deviation over the folds. "
        "Train: the score on each fold's own training rows (a big gap means overfitting)."
    )


def _comparison_row(row: ModelResult, metric: str, dummy: ModelResult | None) -> list:
    if row.status != "ok":
        return [row.model, "-", "-", "-", "-", f"{row.seconds:.1f}", "-", Text(row.error)]
    folds = ", ".join(f"{shown(metric, s):.3f}" for s in row.fold_scores)
    beats = "-" if row.model == "dummy" or dummy is None else "no"
    if beats == "no" and row.mean > dummy.mean:
        beats = "yes"
    return [
        row.model,
        f"{shown(metric, row.mean):.4f}",
        f"{row.std:.4f}",
        f"{shown(metric, row.train_mean):.4f}",
        folds,
        f"{row.seconds:.1f}",
        beats,
        "ok",
    ]


# ---------- run ----------


def _show_run(console: Console, result: RunResult) -> None:
    metric = result.trained.task.metric
    problem_type = result.trained.task.problem_type
    table = Table(title=f"Tuning on the same CV folds: {NAMES[metric]}")
    table.add_column("Model", no_wrap=True)
    table.add_column("Trials", justify="right")
    table.add_column("Default (trial 1)", justify="right")
    table.add_column("Best", justify="right")
    table.add_column("Best trial", justify="right")
    table.add_column("Stopped by")
    for tuning in result.tunings:
        best = tuning.best()
        default = tuning.trials[0]
        table.add_row(
            tuning.model,
            str(len(tuning.trials)),
            f"{shown(metric, default.mean):.4f}",
            f"{shown(metric, best.mean):.4f}",
            str(best.number),
            tuning.stopped_by,
        )
    console.print(table)
    console.print(Text(f"Winner: {result.winner.model}. {result.winner.reason}", style="bold"))
    if problem_type == "binary":
        console.print(Text(f"Threshold {result.threshold.value:.2f}: {result.threshold.note}"))
    scores = _saved_scores(result.run_dir)
    if scores:
        low, high = scores["interval"]
        console.print(
            Text(
                f"Test {NAMES[metric]}: {scores['shown']:.4f} (95% range {low:.4f} to {high:.4f}) "
                f"on {scores['rows']:,} test rows. Simple guess: {scores['dummy_shown']:.4f}.",
                style="bold green",
            )
        )
    for problem in result.problems:
        console.print(Text(f"Problem: {problem}", style="yellow"))
    console.print(Text(f"Run folder: {result.run_dir}", style="bold"))
    if result.report:
        console.print(Text(f"Report: {result.report}", style="bold"))
    console.print(
        "The winner, its settings and its threshold were saved before the test set was opened. "
        "The test set was opened once."
    )


def _saved_scores(run_dir: Path) -> dict | None:
    path = run_dir / "test" / "scores.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------- run with a goal (Phase 6) ----------


def _show_task(console: Console, task: TaskSpec, decision: Decision) -> None:
    if decision.source == "default":
        who = "built-in rules"  # the notes below say why
    elif decision.source == "user":
        who = "you"
    else:
        who = f"{decision.source}, {decision.model}" + (
            " (saved answer)" if decision.from_cache else ""
        )
    table = Table(title=f"Understood task (decided by {who})", show_header=False)
    table.add_column("What", style="bold")
    table.add_column("Value")
    if task.supported:
        table.add_row("Target", Text(task.target))
        table.add_row("Problem type", task.problem_type)
        table.add_row("Metric", f"{NAMES[task.metric]} ({task.metric})")
        if task.metric_quote:
            table.add_row("Metric asked for by", Text(f'the goal: "{task.metric_quote}"'))
        if task.positive_label is not None:
            table.add_row("Positive class", Text(task.positive_label))
        column = f", column '{task.split_column}'" if task.split_column else ""
        table.add_row("Split", Text(f"{task.split}{column}"))
        if task.alternatives:
            table.add_row("Other possible targets", Text(", ".join(task.alternatives)))
    else:
        table.add_row("Supported", "no")
    table.add_row("Confidence", f"{task.confidence:.2f}")
    table.add_row("Reason", Text(task.reason))
    console.print(table)
    for problem in decision.problems:
        console.print(Text(f"Note: {problem}", style="yellow"))


def _show_planning(console: Console, planner: Planner) -> None:
    names = {"understand_task": "Task", "plan_cleaning": "Cleaning plan"}
    for d in planner.decisions:
        if d.source in {"user", "default"}:
            who = "you" if d.source == "user" else "built-in default"
        else:
            who = f"{d.source} ({d.model})" + (", saved answer" if d.from_cache else "")
        line = f"{names.get(d.step, d.step)}: {who}"
        if d.attempts > 1 or (d.source == "default" and d.problems):
            line += f" after {d.attempts} LLM answer(s)"
        console.print(Text(line))


# ---------- the agent loop (Phase 7) ----------


def _show_agent(console: Console, run_dir: Path) -> None:
    """The CV score of every round, then the decision log in plain language."""
    path = run_dir / AGENT_LOG_FILE
    if not path.is_file():
        return
    log = json.loads(path.read_text(encoding="utf-8"))
    table = Table(title=f"Agent rounds: CV {log['metric_name']} of each plan's best model")
    for name in ("Round", "Made by", "Changes", "Best model"):
        table.add_column(name, no_wrap=name != "Changes")
    for name in ("CV", "Spread", "Gain", "Needed"):
        table.add_column(name, justify="right")
    table.add_column("Kept")
    for r in log["rounds"]:
        table.add_row(
            str(r["number"]),
            Text(r["made_by"]),
            Text("; ".join(c["what"] for c in r["changes"]) or "-"),
            r["best_model"] or "-",
            _four(r["score"]),
            _four(r["spread"]),
            "-" if r["gain"] is None else f"{r['gain']:+.4f}",
            _four(r["needed"]),
            "yes" if r["kept"] else "no",
        )
    console.print(table)
    console.print(Text("Decision log", style="bold"))
    for line in log_lines(log):
        console.print(Text(line))


def _four(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _show_explanation(console: Console, run_dir: Path) -> None:
    path = run_dir / EXPLANATION_FILE
    if not path.is_file():
        return
    found = json.loads(path.read_text(encoding="utf-8"))
    if found["source"] == "llm":
        who = f"written by {found['provider']} ({found['model']}); every number was checked"
    else:
        who = "standard text, because the LLM text could not be used"
    console.print(Text(f"Summary ({who}):", style="bold"))
    console.print(Text(found["text"]))
