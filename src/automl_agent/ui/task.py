"""Confirm (the task, with "Did you mean ...?" and the positive class) and Leak decision."""

import streamlit as st

from automl_agent.ml.metrics import NAMES
from automl_agent.ml.report import metric_sentence
from automl_agent.schemas import ALLOWED_METRICS
from automl_agent.ui import texts
from automl_agent.ui.client import AppError
from automl_agent.ui.common import show_error, show_text

AUTO = "auto"
SPLITS = {
    AUTO: "Automatic",
    "random": "Random rows",
    "stratified": "Random rows, keeping the share of each answer the same",
    "group": "Keep all rows of one group together (choose the group column)",
    "time": "Oldest rows to learn from, newest rows to test (choose the date column)",
}
METRIC_ORDER = list(NAMES)


# ---------- Confirm ----------


def confirm(client, run: dict) -> None:
    question = run["question"] or {}
    proposal = question.get("proposal")
    st.title("Is this what you want?")
    _who(question.get("decided_by", ""))
    if question.get("problems"):
        st.error("Your last answer could not be used:")
        for problem in question["problems"]:
            show_text(problem)
    if proposal:
        kind = texts.PROBLEM_TYPES[proposal["problem_type"]]
        st.markdown("I think you want to predict this column:")
        show_text(proposal["target"])
        st.markdown(f"The answer is **{kind}**, measured with **{NAMES[proposal['metric']]}**.")
        if proposal.get("reason"):
            st.caption("Why I think so:")
            show_text(proposal["reason"])
    else:
        st.warning("I could not tell which column you want to predict. Please choose it.")

    target = _target(question, proposal)
    changed = proposal is None or target != proposal["target"]
    problem_type = _problem_type(proposal, changed)
    metric = _metric(proposal, changed, problem_type, target)
    positive = _positive(question, changed)
    split, split_column = _split(question)

    st.divider()
    left, right = st.columns(2)
    if left.button("Yes, start training", type="primary"):
        answer = {"target": target} if changed else {}
        for name, value in (
            ("problem_type", problem_type),
            ("metric", metric),
            ("positive_label", positive),
            ("split", split),
            ("split_column", split_column),
        ):
            if value not in (None, AUTO):
                answer[name] = value
        _send_confirm(client, run, answer, question, changed, target)
    if right.button("Cancel this run"):
        _cancel(client, run["id"])


def _who(decided_by: str) -> None:
    if decided_by == "built-in rules":
        st.info(
            "No AI was used for this guess: **built-in rules** made it from your goal and "
            "the column names. Please check it carefully."
        )
    elif decided_by not in ("", "nobody yet", "you"):
        st.caption("This guess was made by the AI service:")
        show_text(decided_by)


def _target(question: dict, proposal: dict | None) -> str | None:
    columns = question.get("columns", [])
    choices = question.get("choices") or []
    if question.get("did_you_mean"):
        st.warning("Your goal could mean more than one column.")
        show_text(question["did_you_mean"])
    options = [*choices, *[c for c in columns if c not in choices]]
    index = (
        options.index(proposal["target"]) if proposal and proposal["target"] in options else None
    )
    return st.selectbox(
        "Column to predict",
        options,
        index=index,
        placeholder="Choose a column",
        help="The column whose value the model should guess for new rows.",
    )


def _problem_type(proposal: dict | None, changed: bool) -> str:
    def label(option: str) -> str:
        if option != AUTO:
            return texts.PROBLEM_TYPES[option].capitalize()
        if changed or proposal is None:
            return "Automatic (chosen for the column)"
        return f"Automatic: {texts.PROBLEM_TYPES[proposal['problem_type']]}"

    return st.selectbox(
        "Kind of answer", [AUTO, *texts.PROBLEM_TYPES], format_func=label, key="problem_type"
    )


def _metric(proposal: dict | None, changed: bool, problem_type: str, target) -> str:
    kind = problem_type if problem_type != AUTO else None
    if kind is None and proposal and not changed:
        kind = proposal["problem_type"]
    allowed = [m for m in METRIC_ORDER if kind and m in ALLOWED_METRICS[kind]]
    usual = (
        proposal["metric"]
        if proposal and not changed and kind == proposal["problem_type"]
        else None
    )

    def label(option: str) -> str:
        if option == AUTO:
            return f"Automatic: {NAMES[usual]}" if usual else "Automatic (the usual one)"
        return NAMES[option]

    metric = st.selectbox(
        "How to measure success", [AUTO, *allowed], format_func=label, key=f"metric_{kind}"
    )
    shown = usual if metric == AUTO else metric
    if shown:
        show_text(metric_sentence(shown, str(target or "the column"), None))
    if allowed:
        with st.expander("What do these measures mean?"):
            for option in allowed:
                show_text(metric_sentence(option, str(target or "the column"), None))
    return metric


def _positive(question: dict, changed: bool) -> str | None:
    classes = question.get("positive_classes")
    if not classes or changed:
        return None
    st.markdown(
        "**Which answer do you want to find?** For example 'yes' in 'will the customer "
        "leave?'. The scores are about finding this answer."
    )
    return st.selectbox("The answer to find", classes, index=None, placeholder="Choose one answer")


def _split(question: dict) -> tuple[str, str | None]:
    with st.expander("More settings (optional)"):
        split = st.selectbox(
            "How to put test rows aside",
            list(SPLITS),
            format_func=SPLITS.get,
            key="split",
        )
        column = None
        if split in ("group", "time"):
            column = st.selectbox(
                "Group or date column",
                question.get("columns", []),
                index=None,
                placeholder="Choose a column",
            )
    return split, column


def _send_confirm(client, run, answer, question, changed, target) -> None:
    if target is None:
        st.error("Choose the column to predict first.")
        return
    if question.get("positive_classes") and not changed and "positive_label" not in answer:
        st.error("Choose which answer you want to find first.")
        return
    try:
        client.confirm(run["id"], answer)
    except AppError as error:
        show_error(error)
        return
    st.rerun()


# ---------- Leak decision ----------


def leaks(client, run: dict) -> None:
    question = run["question"] or {}
    columns: dict = question.get("columns", {})
    st.title("Some columns may give away the answer")
    st.markdown(
        "These columns look suspicious. A column that is only known **after** the thing you "
        "want to predict (for example 'refund amount' when you predict who will cancel) "
        "makes the model look great in testing, but useless in real life. "
        "**If you are not sure, drop it.**"
    )
    decisions = {}
    for number, (name, reasons) in enumerate(columns.items()):
        with st.container(border=True):
            st.caption("Column:")
            show_text(name)
            st.caption("Why it looks suspicious:")
            for reason in reasons:
                show_text(f"- {reason}")
            decisions[name] = st.radio(
                "Keep or drop this column?",
                ["drop", "keep"],
                format_func=lambda o: "Drop it (safer)" if o == "drop" else "Keep it",
                horizontal=True,
                key=f"leak_{number}",
            )
    left, right = st.columns(2)
    if left.button("Continue training", type="primary"):
        keep = [name for name, choice in decisions.items() if choice == "keep"]
        drop = [name for name, choice in decisions.items() if choice == "drop"]
        try:
            client.decide_leaks(run["id"], keep, drop)
        except AppError as error:
            show_error(error)
            return
        st.rerun()
    if right.button("Cancel this run"):
        _cancel(client, run["id"])


def _cancel(client, run_id: str) -> None:
    try:
        client.cancel(run_id)
    except AppError as error:
        show_error(error)
        return
    st.rerun()
