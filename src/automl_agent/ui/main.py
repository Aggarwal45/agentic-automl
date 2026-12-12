"""The app: picks the screen from the page address and the run's status.

?run=<id> keeps the run in the address, so refreshing the browser does not lose it.
?page=about shows the About page.
"""

import streamlit as st

from automl_agent.ui import about, progress, results, start, task
from automl_agent.ui.client import AppError
from automl_agent.ui.common import get_client, new_run, show_error

ENDED = ("done", "failed", "cancelled", "not_supported")


def screen_for(status: str) -> str:
    """confirm, leaks, results, ended or progress."""
    if status == "awaiting_confirmation":
        return "confirm"
    if status == "awaiting_leak_decision":
        return "leaks"
    if status == "done":
        return "results"
    if status in ENDED:
        return "ended"
    return "progress"


def main() -> None:
    st.set_page_config(page_title="Agentic AutoML", layout="wide")
    client = get_client()
    _sidebar()
    if st.query_params.get("page") == "about":
        about.show(client)
        return
    run_id = st.query_params.get("run")
    if not run_id:
        start.show(client)
        return
    try:
        run = client.get_run(run_id)
    except AppError as error:
        show_error(error)
        return
    screen = screen_for(run["status"])
    if screen == "confirm":
        task.confirm(client, run)
    elif screen == "leaks":
        task.leaks(client, run)
    elif screen == "results":
        results.show(client, run)
    elif screen == "ended":
        results.ended(client, run)
    else:
        progress.show(client, run, screen_for)


def _sidebar() -> None:
    with st.sidebar:
        st.markdown("### Agentic AutoML")
        if st.button("New run", width="stretch"):
            new_run()
        run_id = st.query_params.get("run")
        if st.query_params.get("page") == "about":
            if run_id and st.button("Back to the run", width="stretch"):
                del st.query_params["page"]
                st.rerun()
        elif st.button("About", width="stretch"):
            st.query_params["page"] = "about"
            st.rerun()
        st.caption("Your run stays in the page address, so you can reload the page.")
