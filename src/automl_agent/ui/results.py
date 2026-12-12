"""Results (with downloads), Predict, and the screens of a run that ended otherwise."""

import base64
import io

import pandas as pd
import streamlit as st

from automl_agent.ml.report import fmt
from automl_agent.ui import texts
from automl_agent.ui.client import AppError
from automl_agent.ui.common import new_run, show_error, show_text

MAX_FORM_COLUMNS = 30  # more inputs than this: upload a file instead of the form
SHOWN_ROWS = 50


# ---------- Results ----------


def show(client, run: dict) -> None:
    key = f"results_{run['id']}"
    if key not in st.session_state:  # a finished run never changes
        try:
            st.session_state[key] = client.results(run["id"])
        except AppError as error:
            show_error(error)
            return
    found = st.session_state[key]
    st.title("Results")
    st.caption("File:")
    show_text(run["shown_name"])
    st.caption("Your goal:")
    show_text(run["query"])
    if client.info()["mode"] == "demo":
        st.warning(texts.DEMO_STORAGE)
    results_tab, predict_tab = st.tabs(["Results", "Predict new data"])
    with results_tab:
        _results(client, run, found)
    with predict_tab:
        predict(client, run, found)


def _results(client, run: dict, r: dict) -> None:
    if r["problems"]:
        st.warning("Some parts could not be made. The numbers shown are still correct.")
        for problem in r["problems"]:
            show_text(problem)
    _headline(r)
    _downloads(client, run)
    _test_details(r)
    _comparison(r)
    _importance(r)
    _weak_groups(r)
    _how_ai_helped(r)
    _data_steps(r)


def _headline(r: dict) -> None:
    scores = r["scores"]
    better = "lower" if r["lower_is_better"] else "higher"
    first, second, third = st.columns(3)
    first.metric("Best method", r["winner_name"])
    if scores:
        second.metric(f"Score on new data ({r['metric_name']})", fmt(scores["shown"]))
        third.metric("A simple guess would score", fmt(scores["dummy_shown"]))
        st.markdown(
            f"**{better.capitalize()} is better.** The simple guess always answers from the "
            "training rows alone (the most common answer, or the average). The model "
            "should clearly beat it."
        )
    show_text(r["metric_sentence"])
    show_text(f"For every row the model answers {r['question']}.")
    if r["summary"]:
        st.subheader("In short")
        show_text(r["summary"]["text"])
        st.caption("Written by:")
        show_text(r["summary"]["who"])


def _downloads(client, run: dict) -> None:
    run_id = run["id"]
    short = run_id[:8]
    st.subheader("Downloads")
    first, second, third = st.columns(3)
    first.download_button(
        "Report (HTML)",
        lambda: client.report(run_id),
        file_name=f"report_{short}.html",
        mime="text/html",
    )
    second.download_button(
        "Model (ZIP)",
        lambda: client.model_zip(run_id),
        file_name=f"model_{short}.zip",
        mime="application/zip",
        help="What predicting needs, and the report. No data rows.",
    )
    third.download_button(
        "Predictions on the test rows (CSV)",
        lambda: client.test_predictions(run_id),
        file_name=f"test_predictions_{short}.csv",
        mime="text/csv",
        help="The true answer next to the model's answer for every test row.",
    )


def _test_details(r: dict) -> None:
    scores = r["scores"]
    if not scores:
        return
    st.subheader("How good is it on new data?")
    st.markdown(
        f"Measured on **{scores['rows']} test rows** that were locked away at the start and "
        "used once, after the model was chosen."
    )
    rows = [
        {
            "measure": f"{r['metric_name']} (main)",
            "value": fmt(scores["shown"]),
            "what it means": r["metric_sentence"],
        }
    ]
    rows += [
        {"measure": e["name"], "value": fmt(e["value"]), "what it means": e["sentence"]}
        for e in r["extras"]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for sentence in r["outcome"]:
        show_text(sentence)
    _image(r["charts"].get("result"))
    _threshold(r)
    if r["overfit"]:
        for sentence in r["overfit"]["sentences"]:
            show_text(sentence)


def _threshold(r: dict) -> None:
    """Yes/no problems: the threshold and what other thresholds would do, as in the report.
    The table comes from out-of-fold predictions of the training rows, never the test rows."""
    threshold, table = r["threshold"], r["threshold_table"]
    if r["problem_type"] != "binary":
        return
    positive = r["positive"]
    st.subheader("When does the model say yes?")
    if threshold["searched"]:
        show_text(
            f"The model answers '{positive}' when its chance is {threshold['value']:.0%} or more."
        )
    show_text(threshold["note"])
    if not table:
        return
    show_text(
        f"The model gives every row a chance of being '{positive}'. The threshold is the chance "
        f"from which it answers '{positive}'. A lower threshold finds more of the real "
        f"'{positive}' rows, but more of its '{positive}' answers are false alarms. A higher "
        f"threshold gives fewer false alarms, but misses more real '{positive}' rows. Choose "
        "what costs less in your situation."
    )
    st.dataframe(
        pd.DataFrame(threshold_rows(table, threshold["value"], positive)),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "These numbers come from the training rows, each predicted by a model that did not "
        "learn from it (out-of-fold predictions). The test rows were not used. This table is "
        f"only information: the saved model still uses the threshold {threshold['value']:.0%}, "
        "and the test scores above were measured with it."
    )


def threshold_rows(table: list[dict], used: float, positive) -> list[dict]:
    """The report's threshold table in plain columns (report.html, section 2)."""
    rows = []
    for row in table:
        found = f"{row['found']} of {row['real_positives']}"
        if row["found_share"] is not None:
            found += f" ({row['found_share']:.0%})"
        if row["right_share"] is not None:
            right = f"{row['found']} of {row['answered']} ({row['right_share']:.0%})"
        else:
            right = f"no '{positive}' answers"
        marked = f"{row['answered']} of {row['rows']} ({row['marked_share']:.0%})"
        rows.append(
            {
                "threshold": f"{row['threshold']:.0%}",
                f"real '{positive}' rows found": found,
                f"'{positive}' answers that are right": right,
                f"rows marked '{positive}'": marked,
                "": "used by the model" if abs(row["threshold"] - used) < 1e-5 else "",
            }
        )
    return rows


def comparison_rows(r: dict) -> list[dict]:
    """Every method's CV score before tuning, and after tuning for the tuned ones, so the
    numbers match the sentence about why the winner won."""
    tuned = {t["name"]: t for t in r["tuning"]}
    rows = []
    for m in r["comparison"]:
        note = "winner" if m["winner"] else ("tuned" if m["tuned"] else "")
        after = tuned.get(m["name"])
        rows.append(
            {
                "method": m["name"],
                "how it works": m["idea"],
                "score before tuning (CV)": m["cv"],
                "score after tuning (CV)": after["best"] if after else None,
                "ups and downs": m["spread"],
                "seconds": round(m["seconds"], 1),
                "note": note if m["ok"] else f"did not finish: {m['error']}",
            }
        )
    return rows


def _comparison(r: dict) -> None:
    st.subheader("All methods, compared fairly")
    st.caption(
        "Every method was scored on the same parts of the training rows (cross-validation). "
        "The test rows were not used to choose. The best methods were then tuned: other "
        "settings were tried on the same parts, and the winner was chosen by the score after "
        "tuning. Empty: the method was not tuned."
    )
    st.dataframe(pd.DataFrame(comparison_rows(r)), hide_index=True, width="stretch")
    _image(r["charts"].get("comparison"))
    st.caption("Why the winner won:")
    show_text(r["winner_reason"])


def _importance(r: dict) -> None:
    explain = r["explain"]
    if not explain:
        return
    st.subheader("What the model looks at most")
    _image(r["charts"].get("importance"))
    table = pd.DataFrame(explain["features"]).rename(
        columns={"feature": "input", "value": "importance"}
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Importance does not mean cause: changing an important input in real life does not "
        "have to change the result."
    )


def _weak_groups(r: dict) -> None:
    errors = r["errors"]
    if not errors:
        return
    st.subheader("Where it makes the most mistakes")
    show_text(f"Overall {errors['measure']}: {errors['overall']}")
    if errors["groups"]:
        st.dataframe(pd.DataFrame(errors["groups"]), hide_index=True, width="stretch")
        st.caption("Predictions for these groups of rows are less reliable.")
    else:
        st.caption("No group of rows was clearly worse than the rest.")


def _how_ai_helped(r: dict) -> None:
    st.subheader("How the plan was made")
    planning = r["planning"]
    if planning:
        rows = planning["rows"]
        defaults = [row["step"] for row in rows if row["who"] == "built-in default"]
        rejected = [
            row["step"] for row in rows if row["who"] == "built-in default" and row["problems"]
        ]
        if rejected:
            st.warning(
                "The AI's answer was **rejected** by our checks for: "
                + ", ".join(rejected)
                + ". The built-in default was used instead."
            )
        elif defaults:
            st.info("The **built-in default** (no AI) was used for: " + ", ".join(defaults) + ".")
        table = pd.DataFrame(
            [
                {
                    "decision": row["step"],
                    "made by": row["who"],
                    "AI answers": row["attempts"],
                    "problems on the way": " | ".join(row["problems"]),
                }
                for row in rows
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
    agent = r["agent"]
    if not agent:
        st.info("The **built-in default plan** was used for training. No AI rounds were run.")
        return
    st.markdown(
        "Round 0 is the **built-in default plan**, made without AI. In each later round the "
        "AI read the training scores (never the test rows) and suggested changes. A change "
        "was kept only if it really scored better on the same parts of the data."
    )
    for rnd in agent["rounds"]:
        with st.container(border=True):
            st.markdown(f"**Round {rnd['number']}**")
            show_text(f"Made by: {rnd['made_by']}")
            if rnd["diagnosis"]:
                show_text(f"What the AI saw: {rnd['diagnosis']}")
            if rnd["changes"]:
                st.dataframe(
                    pd.DataFrame(rnd["changes"]).rename(
                        columns={"what": "change", "why": "reason"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
            show_text(rnd["outcome"])
            if rnd["number"] == 0:
                st.caption("Starting point: the built-in default plan.")
            elif rnd["kept"]:
                st.success("Kept: this became the best plan.")
            else:
                st.warning("Rejected: this change was not used.")
    stop = texts.STOP_TEXT.get(agent.get("stop_code", ""), "")
    if agent.get("stop_code") in ("no_review", "not_better", "failed"):
        st.warning(stop)
    elif stop:
        st.info(stop)
    show_text(
        f"Why it stopped: {agent['stop_reason']} The best plan is round {agent['best_round']}."
    )


def _data_steps(r: dict) -> None:
    steps = r["steps"]
    st.subheader("The data and the cleaning")
    show_text(
        f"{steps['rows_loaded']} rows read, {steps['rows_cleaned']} kept after cleaning; "
        f"{steps['rows_train']} rows to learn from and {steps['rows_test']} test rows."
    )
    rows = cleaning_rows(r.get("cleaning_plan") or {}, r.get("cleaning_log") or [])
    if rows:
        st.markdown("**What was cleaned** (the same is done to new data when you predict):")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("The data needed no cleaning.")
    if steps["dropped"]:
        show_text("Dropped by your choice: " + ", ".join(steps["dropped"]))
    if steps["kept"]:
        show_text(
            "Kept by your choice, although they looked suspicious: " + ", ".join(steps["kept"])
        )
    for warning in steps["warnings"]:
        show_text(warning)


LOG_ONLY = {  # log entries that are not steps of the plan
    "strip_whitespace": "Removed extra spaces around values",
    "treat_as_missing": "Empty cells and markers such as 'NA' or '?' were treated as missing",
}


def cleaning_rows(plan: dict, log: list[dict]) -> list[dict]:
    """What the cleaning did, in plain words: from the saved cleaning plan, with the counts
    from the cleaning log. Plain numbers read from the CSV text are not listed."""
    counts = {(e["action"], e["column"]): e for e in log}
    rows = []
    planned = set()
    for step in plan.get("steps", []):
        entry = counts.get((step["action"], step["column"]), {})
        planned.add((step["action"], step["column"]))
        what, changed = _step_text(step, entry)
        if what:
            rows.append(
                {"column": step["column"], "what was done": what, "values changed": changed}
            )
    for e in log:
        key = (e["action"], e["column"])
        if key in planned or not (e["cells_changed"] or e["rows_removed"]):
            continue
        what = LOG_ONLY.get(e["action"], e["note"] or e["action"])
        changed = e["cells_changed"] or e["rows_removed"]
        rows.append(
            {"column": e["column"] or "(all)", "what was done": what, "values changed": changed}
        )
    return rows


def _step_text(step: dict, entry: dict) -> tuple[str | None, int]:
    action = step["action"]
    if action == "map_values":
        merged = [
            f"{m['source']} → {m['target']}" for m in step["mapping"] if m["source"] != m["target"]
        ]
        if not merged:
            return None, 0
        return "Merged spellings of the same value: " + ", ".join(merged), entry.get(
            "cells_changed", 0
        )
    if action == "parse_number":
        found = step.get("number_format") or {}
        parts = []
        if found.get("currency"):
            parts.append(f"the {found['currency']} sign")
        if found.get("thousands"):
            parts.append(f"'{found['thousands']}' between thousands")
        if found.get("percent"):
            parts.append("the % sign")
        if found.get("decimal") == ",":
            parts.append("a comma as the decimal point")
        if not parts:
            return None, 0  # plain numbers: nothing to see
        return "Numbers written as text, read with " + " and ".join(parts), entry.get(
            "cells_converted", 0
        )
    if action == "parse_date":
        return "Text read as dates", entry.get("cells_converted", 0)
    if action == "treat_as_missing":
        return "Treated as missing: " + ", ".join(step["values"]), entry.get("became_missing", 0)
    low, high = step.get("minimum"), step.get("maximum")
    return f"Values outside {low} to {high} treated as missing", entry.get("became_missing", 0)


def _image(encoded: str | None) -> None:
    if encoded:
        st.image(base64.b64decode(encoded))


# ---------- Predict ----------


def predict(client, run: dict, r: dict) -> None:
    run_id = run["id"]
    st.markdown(
        "Use the model on new rows. The new rows are cleaned the same way as your file, "
        "and the answers come back **in the same order**."
    )
    upload = st.file_uploader("A CSV file with new rows", type=["csv"], key="predict_file")
    if upload is not None and st.button("Predict", type="primary"):
        _predict(client, run_id, upload.name, upload)
    columns = r["columns"]["input_columns"]
    kinds = r["columns"]["kinds"]
    st.subheader("Or fill in one row")
    if len(columns) > MAX_FORM_COLUMNS:
        st.info(f"This model uses {len(columns)} inputs: please upload a file instead.")
    else:
        with st.form("one_row"):
            values = {}
            for number, name in enumerate(columns):
                show_text(name)
                label = f"value {number + 1}"
                if kinds.get(name) == "number":
                    values[name] = st.number_input(
                        label, value=None, label_visibility="collapsed", key=f"row_{number}"
                    )
                else:
                    values[name] = st.text_input(
                        label, label_visibility="collapsed", key=f"row_{number}"
                    )
            if st.form_submit_button("Predict this row"):
                row = pd.DataFrame([{k: ("" if v is None else v) for k, v in values.items()}])
                data = io.BytesIO(row.to_csv(index=False).encode("utf-8"))
                _predict(client, run_id, "one_row.csv", data)
    found = st.session_state.get(f"predicted_{run_id}")
    if found:
        table = pd.read_csv(io.StringIO(found), dtype=str, keep_default_na=False)
        st.subheader("Predictions")
        st.dataframe(table.head(SHOWN_ROWS), hide_index=True, width="stretch")
        if len(table) > SHOWN_ROWS:
            st.caption(f"The first {SHOWN_ROWS} of {len(table)} rows. Download them all:")
        st.download_button(
            "Download predictions (CSV)",
            found,
            file_name=f"predictions_{run_id[:8]}.csv",
            mime="text/csv",
        )


def _predict(client, run_id: str, name: str, data) -> None:
    try:
        st.session_state[f"predicted_{run_id}"] = client.predict(run_id, name, data)
    except AppError as error:
        show_error(error)


# ---------- runs that ended without a model ----------


def ended(client, run: dict) -> None:
    status = run["status"]
    st.title(
        {
            "failed": "The run stopped",
            "cancelled": "The run was cancelled",
            "not_supported": "This goal is not supported",
        }[status]
    )
    st.caption("File:")
    show_text(run["shown_name"])
    st.caption("Your goal:")
    show_text(run["query"])
    if status == "failed":
        st.error("The run stopped before it could finish. What happened:")
        show_text(run["error"] or "No details.")
        message = (run["error"] or "").lower()
        hint = next(
            (h for words, h in texts.FAILED_HINTS if words in message), texts.FAILED_DEFAULT
        )
        st.markdown(f"**What to do next:** {hint}")
    elif status == "not_supported":
        st.warning("Nothing was trained, because this goal is not supported.")
        reason = (run["task"] or {}).get("reason")
        if reason:
            st.caption("Why:")
            show_text(reason)
        st.markdown(texts.NOT_SUPPORTED_HELP)
    else:
        st.info("Nothing more will run for this run.")
    if st.button("Start a new run", type="primary"):
        new_run()
