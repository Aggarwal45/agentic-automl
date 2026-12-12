"""About: how it works, its limits, the benchmark and the LLM evaluation, read from the
result files (benchmarks/results/results.csv, evals/results/final.jsonl)."""

from pathlib import Path

import pandas as pd
import streamlit as st

from automl_agent.agent.prompt_files import prompt_version
from automl_agent.benchmark.results import RESULTS_FILE, read_results
from automl_agent.benchmark.summarize import average_normalized, dataset_table
from automl_agent.evals.cases import CASES_FILE, CaseError, load_cases, select
from automl_agent.evals.runner import PROMPT, results_file
from automl_agent.evals.runner import read_results as read_eval_results
from automl_agent.evals.scoring import MODEL_HEADER, model_rows
from automl_agent.ui import texts
from automl_agent.ui.samples import SAMPLES, WINE_CREDIT

# Module values, so tests can point them at their own files.
BENCHMARK_FILE = Path(RESULTS_FILE)
EVAL_CASES_FILE = Path(CASES_FILE)
EVAL_RESULTS_FILE = results_file("final")
BENCHMARK_COLUMNS = {
    "dataset": "dataset",
    "metric": "measure",
    "dummy (test)": "simple guess",
    "ours (test)": "this app",
    "AutoGluon (test)": "AutoGluon",
    "normalized": "this app compared with AutoGluon (1 = equal)",
}


def show(client) -> None:
    st.title("About Agentic AutoML")
    st.subheader("How it works")
    for line in texts.ABOUT_STEPS:
        st.markdown(line)
    st.subheader("Limits")
    for line in texts.LIMITS:
        st.markdown(f"- {line}")
    _benchmark()
    _evaluation()
    st.subheader("Sample datasets")
    for sample in SAMPLES.values():
        label = "made-up demo data" if sample.made_up else "real data"
        st.markdown(f"- **{sample.title}** ({label}): {sample.about}")
    st.caption(WINE_CREDIT)
    info = client.info()
    st.caption(f"Mode: {info['mode']}. AI service: {info['provider']}.")


def benchmark_table(path: Path) -> tuple[pd.DataFrame | None, float | None]:
    """The per-dataset table with plain column names, or None if there are no results."""
    rows = read_results(path)
    if rows.empty:
        return None, None
    table = dataset_table(rows)
    return table[list(BENCHMARK_COLUMNS)].rename(columns=BENCHMARK_COLUMNS), average_normalized(
        rows
    )


def evaluation_table(cases_path: Path, results_path: Path) -> pd.DataFrame | None:
    """One row per LLM: how often it understood the task right, or None if no results."""
    try:
        cases = select(load_cases(cases_path), "final")
    except CaseError:
        return None
    if not results_path.is_file():
        return None
    rows = model_rows(cases, read_eval_results(results_path), prompt_version(PROMPT))
    return pd.DataFrame(rows, columns=MODEL_HEADER) if rows else None


def _benchmark() -> None:
    st.subheader("Benchmark: how good are the results?")
    table, average = benchmark_table(BENCHMARK_FILE)
    if table is None:
        st.info("No benchmark results yet.")
        return
    st.markdown(
        "This app and AutoGluon (a well-known AutoML tool) got the same rows, the same split, "
        "the same measure and the same time limit on 10 public datasets. The 'simple guess' "
        "is the score of always giving the most common answer or the average. Where lower is "
        "better (log loss, RMSE, RMSLE), the numbers are shown as they are."
    )
    st.dataframe(table, hide_index=True, width="stretch")
    if average is not None:
        st.markdown(f"Average over the datasets: **{average:.3f}** (1 = as good as AutoGluon).")
    st.caption(f"From {BENCHMARK_FILE}. Mean ± spread over the seeds that finished.")


def _evaluation() -> None:
    st.subheader("LLM evaluation: does the AI understand the goal?")
    table = evaluation_table(EVAL_CASES_FILE, EVAL_RESULTS_FILE)
    if table is None:
        st.info("No LLM evaluation results yet.")
        return
    st.markdown(
        "20 checked goals the AI had never seen while its instructions were written. "
        "Type, Target and Metric: how often it chose the right kind of answer, column and "
        "measure. Refusal: how often it correctly said yes or no to the goal being "
        "supported."
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"From {EVAL_RESULTS_FILE} and {EVAL_CASES_FILE}.")
