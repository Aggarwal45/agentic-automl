"""Progress: the current stage, the decision log, scores for each round and a cancel
button. Only the live area (a fragment) refreshes every REFRESH_SECONDS, not the page."""

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from automl_agent.ui import texts
from automl_agent.ui.client import AppError
from automl_agent.ui.common import show_error, show_text

REFRESH_SECONDS = 2.5
WORKER_WAIT_SECONDS = 15  # queued longer than this: maybe no worker is running
LOG_LINES = 40


def show(client, run: dict, screen_for) -> None:
    st.title("Working on it")
    st.caption("File:")
    show_text(run["shown_name"])
    st.caption("Your goal:")
    show_text(run["query"])
    if client.info()["provider"] == "none":
        st.info("No AI service is set up: the built-in default plan is used for every step.")
    if not run["cancel_requested"] and st.button("Cancel this run"):
        try:
            client.cancel(run["id"])
        except AppError as error:
            show_error(error)
        else:
            st.rerun()
    live(client, run["id"], screen_for(run["status"]), screen_for)


@st.fragment(run_every=REFRESH_SECONDS)
def live(client, run_id: str, screen: str, screen_for) -> None:
    """Asks for the run, its new events and its rounds, then draws only this area."""
    try:
        run = client.get_run(run_id)
        log = _new_events(client, run_id)
        rounds = client.rounds(run_id)
    except AppError as error:
        show_error(error)
        return
    if screen_for(run["status"]) != screen:
        st.rerun(scope="app")  # a new screen: confirm, leak decision, results or the end
    _stage(run, client.info()["mode"] == "demo")
    _rounds(rounds)
    st.subheader("What happened so far")
    table = pd.DataFrame(
        [
            {
                "time": e["time"][11:19],
                "step": texts.STEP_NAMES.get(e["stage"], e["stage"]),
                "what happened": e["message"],
            }
            for e in reversed(log[-LOG_LINES:])
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")


def _stage(run: dict, demo: bool = False) -> None:
    status = run["status"]
    names = [name for name, _ in texts.STEPS]
    number = names.index(status) + 1 if status in names else 1
    st.subheader(f"Step {number} of {len(names)}: {texts.STEP_NAMES.get(status, status)}")
    st.caption(texts.STAGE_HELP.get(status, ""))
    limit = run["time_limit_minutes"]
    used = min(run["worked_minutes"] / limit, 1.0) if limit else 0.0
    st.progress(
        used, text=f"{run['worked_minutes']:.1f} of {limit:g} minutes of the time limit used"
    )
    if run["cancel_requested"]:
        st.warning("Cancelling: the run's process is being stopped.")
    if status == "queued" and _age_seconds(run["updated_at"]) > WORKER_WAIT_SECONDS:
        st.warning(texts.DEMO_WORKER_HINT if demo else texts.WORKER_HINT)


def _rounds(rounds: list[dict]) -> None:
    """Scores per round, from the rounds table (never read from the log's text)."""
    if not rounds:
        return
    st.subheader("Rounds so far")
    st.caption(
        "Round 0 always uses the built-in default plan, made without AI. Later rounds try "
        "the AI's suggested changes; a change is kept only if it really scores better."
    )
    rows = []
    for r in rounds:
        if r["number"] == 0:
            result = "starting point"
        elif not r["trained"]:
            result = "rejected: could not be trained"
        else:
            result = "kept: the best plan so far" if r["kept"] else "rejected: not better"
        rows.append(
            {
                "round": r["number"],
                "made by": "built-in default plan" if r["number"] == 0 else "AI suggestion",
                "score while training (CV)": None if r["score"] is None else round(r["score"], 4),
                "result": result,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _new_events(client, run_id: str) -> list[dict]:
    """Only events newer than the last one seen are fetched."""
    key = f"events_{run_id}"
    seen = st.session_state.setdefault(key, [])
    after = seen[-1]["id"] if seen else 0
    seen.extend(client.events(run_id, after))
    return seen


def _age_seconds(time_text: str) -> float:
    return (datetime.now(UTC) - datetime.fromisoformat(time_text)).total_seconds()
