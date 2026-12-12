"""Evaluation commands: uv run automl evals --help

1. Check the expected answers in evals/queries.csv yourself and set checked to yes.
2. uv run automl evals import        CSV -> evals/queries.jsonl
3. uv run automl evals estimate      calls, tokens and minutes still needed
4. uv run automl evals run           the 40 dev cases and the 4 attacks (for prompt work)
5. uv run automl evals final         the 20 final cases, once the prompts are frozen
6. uv run automl evals summary       the comparison tables
7. uv run automl evals failures      every failed case per model, to improve the prompt

run and final can be stopped at any time and started again (for example the next day,
when the free daily limits are back): finished cases are skipped.
"""

from pathlib import Path
from typing import Annotated

import typer

from automl_agent.agent.prompt_files import prompt_version
from automl_agent.config import get_settings
from automl_agent.evals.cases import (
    CASES_CSV,
    CASES_FILE,
    CaseError,
    counts,
    load_cases,
    read_cases_csv,
    refuse_unchecked,
    select,
    write_cases,
)
from automl_agent.evals.runner import (
    DEFAULT_MAX_CALLS,
    DEFAULT_MAX_TOKENS,
    PROMPT,
    RESULTS_DIR,
    case_prompt,
    configured_models,
    estimate,
    estimate_text,
    model_runs,
    prepare,
    prompt_messages,
    read_results,
    results_file,
    run_cases,
)
from automl_agent.evals.scoring import failures_markdown, summary_markdown
from automl_agent.evals.tables import EVAL_SEED, Tables, benchmark_training_rows

app = typer.Typer(help="Phase 8: evaluate how the LLMs understand tasks.", no_args_is_help=True)

Models = Annotated[
    list[str] | None,
    typer.Option("--model", help="gemini, groq or groq_2 (repeat it). Default: all configured"),
]
MaxCalls = Annotated[
    int, typer.Option(min=1, help="At most this many calls per model in this session")
]
MaxTokens = Annotated[
    int, typer.Option(min=1000, help="At most this many tokens per model in this session")
]


def _fail(error: Exception) -> None:
    typer.echo(f"Error: {error}", err=True)
    raise typer.Exit(code=1)


def _tables() -> Tables:
    settings = get_settings()
    return Tables(
        lambda name: benchmark_training_rows(
            name, max_mb=settings.max_upload_mb, max_rows=settings.max_rows
        )
    )


def _cases(split: str, case_ids=None, datasets=None):
    if CASES_CSV.is_file() and CASES_FILE.is_file():
        if CASES_CSV.stat().st_mtime > CASES_FILE.stat().st_mtime:
            typer.echo(
                f"Warning: {CASES_CSV} changed after {CASES_FILE}. "
                "Run 'uv run automl evals import' to use the changes."
            )
    return select(load_cases(), split, case_ids=case_ids, datasets=datasets)


@app.command("import")
def import_command(
    csv: Annotated[Path, typer.Option(help="The cases you edit")] = CASES_CSV,
    out: Annotated[Path, typer.Option(help="The file the evaluation reads")] = CASES_FILE,
) -> None:
    """Check every case in the CSV and write evals/queries.jsonl."""
    try:
        cases = read_cases_csv(csv)
    except CaseError as error:
        _fail(error)
    write_cases(cases, out)
    found = counts(cases)
    typer.echo(f"{len(cases)} cases written to {out}.")
    typer.echo("By category: " + ", ".join(f"{k} {v}" for k, v in found["category"].items()))
    typer.echo(f"Checked: {found['checked']['yes']}, not checked: {found['checked']['no']}.")


@app.command("show-profile")
def show_profile(
    name: Annotated[str, typer.Argument(help="A dataset name, or a case id (shows attacks)")],
    query: Annotated[str, typer.Option(help="The goal to show in the prompt")] = "(your goal)",
) -> None:
    """Print the exact text the LLM gets for a dataset or a case. No LLM is called."""
    settings = get_settings()
    try:
        known = {case.id: case for case in load_cases()} if CASES_FILE.is_file() else {}
        if name in known:
            text = case_prompt(known[name], _tables(), settings)
        else:
            text = prompt_messages(_tables().for_dataset(name), query, settings)[1]["content"]
    except CaseError as error:
        _fail(error)
    typer.echo(text)


@app.command("estimate")
def estimate_command(
    final: Annotated[bool, typer.Option(help="The final cases instead of dev")] = False,
    model: Models = None,
    max_calls: MaxCalls = DEFAULT_MAX_CALLS,
    max_tokens: MaxTokens = DEFAULT_MAX_TOKENS,
) -> None:
    """How many calls, tokens and minutes the cases that are not finished still need."""
    settings = get_settings()
    split = "final" if final else "dev"
    try:
        cases = _cases(split)
        choices = configured_models(settings, model)
        found = estimate(
            cases,
            choices,
            _tables(),
            settings,
            results_file(split),
            max_calls=max_calls,
            max_tokens=max_tokens,
        )
    except CaseError as error:
        _fail(error)
    typer.echo(estimate_text(found))


def _run(split: str, cases_ids, datasets, model, max_calls, max_tokens) -> None:
    settings = get_settings()
    try:
        cases = _cases(split, cases_ids, datasets)
        refuse_unchecked(cases)
        choices = configured_models(settings, model)
        tables = _tables()
        typer.echo(f"Loading the training rows of {len({c.dataset for c in cases})} datasets...")
        prepare(cases, tables, settings)
        path = results_file(split)
        typer.echo(
            estimate_text(
                estimate(
                    cases,
                    choices,
                    tables,
                    settings,
                    path,
                    max_calls=max_calls,
                    max_tokens=max_tokens,
                )
            )
        )
        runs = model_runs(settings, choices, max_calls=max_calls, max_tokens=max_tokens)
    except CaseError as error:
        _fail(error)
    typer.echo(f"No fallback, no cache. Split seed {EVAL_SEED}. Stop with Ctrl+C at any time.")
    summary = run_cases(cases, runs, tables, settings, path)
    for label, why in summary.stopped.items():
        typer.echo(f"{label} stopped: {why}. Run the same command again later to continue.")
    left = sum(summary.not_finished.values())
    if left:
        typer.echo(f"{left} answer(s) not finished: run the same command again to retry them.")
    flag = " --final" if split == "final" else ""
    typer.echo(f"Results: {path}. Tables: uv run automl evals summary{flag}")


@app.command("run")
def run_command(
    case: Annotated[list[str] | None, typer.Option(help="Only this dev case (repeat it)")] = None,
    dataset: Annotated[list[str] | None, typer.Option(help="Only this dataset (repeat it)")] = None,
    model: Models = None,
    max_calls: MaxCalls = DEFAULT_MAX_CALLS,
    max_tokens: MaxTokens = DEFAULT_MAX_TOKENS,
) -> None:
    """The dev cases and the attack cases, for improving prompts. Never the final cases."""
    _run("dev", case, dataset, model, max_calls, max_tokens)


@app.command("final")
def final_command(
    model: Models = None,
    max_calls: MaxCalls = DEFAULT_MAX_CALLS,
    max_tokens: MaxTokens = DEFAULT_MAX_TOKENS,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask")] = False,
) -> None:
    """The 20 final cases, for the final result. Run them only when the prompts are frozen."""
    version = prompt_version(PROMPT)
    question = (
        f"The final cases give the final result for prompt version {version}. "
        "Are your prompts frozen?"
    )
    if not yes and not typer.confirm(question, default=False):
        typer.echo("Nothing was run.")
        raise typer.Exit(code=0)
    _run("final", None, None, model, max_calls, max_tokens)


PromptVersion = Annotated[
    str | None,
    typer.Option("--prompt-version", help="Results of another prompt version, e.g. 2.1"),
]


@app.command("summary")
def summary_command(
    final: Annotated[bool, typer.Option(help="The final cases instead of dev")] = False,
    version: PromptVersion = None,
) -> None:
    """The comparison tables per exact model ID, for the current cases and prompt version."""
    _report("summary", summary_markdown, final, version)


@app.command("failures")
def failures_command(
    final: Annotated[bool, typer.Option(help="The final cases instead of dev")] = False,
    version: PromptVersion = None,
) -> None:
    """Every failed case per exact model ID: query, expected answer, answer, confidence."""
    _report("failures", failures_markdown, final, version)


def _report(name: str, make, final: bool, version: str | None) -> None:
    """Print one report from the saved results and save it as Markdown. No LLM call."""
    split = "final" if final else "dev"
    try:
        cases = _cases(split)
    except CaseError as error:
        _fail(error)
    version = version or prompt_version(PROMPT)
    title = f"LLM evaluation: {split} cases" + (" (failed)" if name == "failures" else "")
    text = make(cases, read_results(results_file(split)), version, title)
    out = RESULTS_DIR / f"{split}_{name}_v{version}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(f"Saved: {out}")
