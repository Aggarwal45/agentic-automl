"""Helpers that every screen uses.

Safety rule (section 4, rule 8): text from a dataset or from the LLM (column names, class
labels, reasons, error details) is shown with show_text (st.text), in a dataframe or as a
selectbox option. All three show it as plain text. It is never put into st.markdown,
st.write, an alert, a widget label or a radio option, because those read Markdown: a
column named "![x](http://...)" would load a picture from another site.
"""

import streamlit as st

from automl_agent.config import get_settings
from automl_agent.ui import texts
from automl_agent.ui.client import AppError, make_client

# Tests put a client here (the fake LLM and a temporary database), so .env is never read.
TEST_CLIENT = None


def get_client():
    if TEST_CLIENT is not None:
        return TEST_CLIENT
    if "client" not in st.session_state:
        st.session_state.client = make_client(get_settings())
    return st.session_state.client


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
