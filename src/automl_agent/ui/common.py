"""Helpers that every screen uses.

Safety rule (section 4, rule 8): text from a dataset or from the LLM (column names, class
labels, reasons, error details) is shown with show_text (st.text), in a dataframe or as a
selectbox option. All three show it as plain text. It is never put into st.markdown,
st.write, an alert, a widget label or a radio option, because those read Markdown: a
column named "![x](http://...)" would load a picture from another site.
"""

import streamlit as st

from automl_agent.config import Settings, get_settings
from automl_agent.services import demo
from automl_agent.ui import texts
from automl_agent.ui.client import AppError, DemoClient, make_client

# Tests put a client here (the fake LLM and a temporary database), so .env is never read.
TEST_CLIENT = None


def get_client():
    if TEST_CLIENT is not None:
        return TEST_CLIENT
    if "client" not in st.session_state:
        settings = get_settings()
        if settings.app_mode == "demo":
            settings = demo.demo_settings(settings)
            started = start_demo(settings)
            st.session_state.client = DemoClient(settings, started.examples)
        else:
            st.session_state.client = make_client(settings)
    return st.session_state.client


@st.cache_resource
def start_demo(_settings: Settings) -> demo.Demo:
    """Public demo (Phase 11): install the finished examples and start exactly ONE worker
    for all visitors. st.cache_resource runs this once per Streamlit server, not once per
    visitor. (The "_" tells Streamlit not to hash the settings.)"""
    return demo.start(_settings)


def show_text(text) -> None:
    """Text from the data or the LLM: never read as Markdown or HTML."""
    st.text(str(text))


def show_error(error: AppError) -> None:
    """What went wrong and what to do next, in simple words, then the server's note."""
    st.error(texts.ERROR_TITLES.get(error.kind, texts.ERROR_TITLES["error"]))
    st.markdown(texts.NEXT_STEPS.get(error.kind, texts.NEXT_STEPS["error"]))
    if error.message:
        st.caption("Details:")
        show_text(error.message)


def open_run(run_id: str) -> None:
    st.query_params.clear()
    st.query_params["run"] = run_id
    st.rerun()


def new_run() -> None:
    st.query_params.clear()
    st.rerun()
