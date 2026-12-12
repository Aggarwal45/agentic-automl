"""Start: upload a CSV or choose a sample, write the goal, see the privacy warning."""

import streamlit as st

from automl_agent.ui import texts
from automl_agent.ui.client import AppError
from automl_agent.ui.common import open_run, show_error
from automl_agent.ui.samples import SAMPLES

OWN_FILE = "My own CSV file"
SAMPLE = "A sample dataset"
DEFAULT_MINUTES = 10


def show(client) -> None:
    info = client.info()
    st.title("Agentic AutoML")
    st.markdown(
        "Give it a table (a CSV file) and say in your own words what you want to predict. "
        "It cleans the data, trains and compares several methods, tests the best one "
        "honestly and explains the result."
    )
    if info["mode"] == "demo":
        _demo(client, info)
    privacy = texts.PRIVACY_NONE if info["provider"] == "none" else texts.PRIVACY_LLM
    st.info(privacy.format(provider=info["provider"]))

    source = st.radio("Your data", [OWN_FILE, SAMPLE], horizontal=True)
    sample = None
    upload = None
    if source == OWN_FILE:
        upload = st.file_uploader(
            f"Choose a CSV file (at most {info['max_upload_mb']} MB)",
            type=["csv"],
            help="One row per example and one column per piece of information. "
            "Excel files must be saved as CSV first.",
        )
    else:
        key = st.selectbox(
            "Sample", list(SAMPLES), format_func=lambda k: SAMPLES[k].title, key="sample"
        )
        sample = SAMPLES[key]
        st.markdown(sample.about)
        if sample.made_up:
            st.warning("This sample is **made-up demo data**: no real people or orders.")
        if sample.credit:
            st.caption(sample.credit)

    goal = st.text_area(
        "What do you want to predict?",
        value=sample.goal if sample else "",
        key=f"goal_{sample.file_name if sample else 'own'}",
        placeholder="For example: predict which customers will leave (the column 'Churn')",
        help="Naming the column helps, especially when no AI is set up.",
    )
    most = info["max_minutes"]
    minutes = st.slider(
        "Time limit (minutes)",
        min_value=1,
        max_value=most,
        value=min(DEFAULT_MINUTES, most),
        help="Training stops in time and uses the best result found so far.",
    )
    if st.button("Start", type="primary"):
        _start(client, upload, sample, goal, minutes)


def _demo(client, info: dict) -> None:
    """Public demo: the finished examples first (they open at once), then the limits."""
    examples = client.examples()
    if examples:
        st.markdown(texts.DEMO_EXAMPLES)
        for column, example in zip(st.columns(len(examples)), examples, strict=True):
            with column:
                if st.button(example["title"], key=f"example_{example['id']}", width="stretch"):
                    open_run(example["id"])
                st.caption(f"Goal: {example['goal']}")
                if example.get("credit"):
                    st.caption(example["credit"])
        st.divider()
    st.warning(texts.DEMO_STORAGE)
    st.caption(texts.DEMO_LIMITS.format(**info))


def _start(client, upload, sample, goal: str, minutes: int) -> None:
    if upload is None and sample is None:
        st.error("Choose a CSV file first, or pick a sample dataset.")
        return
    if not goal.strip():
        st.error("Write what you want to predict, for example: which customers will leave.")
        return
    name, data = (sample.file_name, sample.file()) if sample else (upload.name, upload)
    try:
        run = client.create_run(name, data, goal, float(minutes))
    except AppError as error:
        show_error(error)
        return
    open_run(run["id"])
