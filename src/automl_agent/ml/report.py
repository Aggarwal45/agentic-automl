"""The HTML report, built only from files saved in the run folder.

It never opens the test set, so it can be built again at any time (automl report).
Written for a reader who does not know machine learning: every number gets a sentence.

Safety: every text that comes from the dataset (column names, labels, rules) goes into
the page through a Jinja2 variable with autoescape on, so "<script>" is shown as text
and never runs. Chart text from the data is drawn with math text turned off.
"""

import base64
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from jinja2 import Environment, PackageLoader  # noqa: E402

from automl_agent.ml import run as files  # noqa: E402
from automl_agent.ml.final_test import PREDICTIONS_FILE  # noqa: E402
from automl_agent.ml.metrics import NAMES, shown  # noqa: E402
from automl_agent.ml.models import IDEAS, display_name  # noqa: E402
from automl_agent.ml.results import overfit_check  # noqa: E402

REPORT_FILE = "report.html"
PLOT_STYLE = {"text.parse_math": False, "figure.figsize": (7, 4)}

GLOSSARY = [
    ("Training rows", "The part of your data (80%) the models learned from."),
    (
        "Test rows",
        "The other 20%, locked away at the start and used exactly once, at the end, to measure "
        "the chosen model. No decision was based on them.",
    ),
    (
        "Cross-validation (CV)",
        "The training rows are cut into parts (folds). Each part is predicted by a model that "
        "learned from the other parts. Every model was compared on the same folds.",
    ),
    ("Tuning", "Trying other settings of a model (for example how many trees it uses)."),
    (
        "Threshold",
        "For yes/no questions: from what chance on the model answers 'yes'.",
    ),
    (
        "95% range",
        "If we measured the model on many other test sets of the same size, the score would "
        "fall inside this range 95 times out of 100.",
    ),
    (
        "Importance",
        "How much the model uses an input. It does not mean that the input causes the result.",
    ),
]


def metric_sentence(metric: str, target: str, positive: str | None) -> str:
    """One plain sentence about what the main metric means."""
    pos = f"'{positive}'" if positive else "the positive class"
    sentences = {
        "roc_auc": f"ROC AUC: pick one row that really is {pos} and one that is not; how often "
        f"does the model give the {pos} row the higher chance? 0.5 is guessing, 1.0 is perfect.",
        "average_precision": f"Average precision: how clean the model's list of {pos} rows is, "
        "going down from the most likely ones. 1.0 is perfect; guessing gets the share of "
        f"{pos} rows.",
        "f1": f"F1: a balance between finding the {pos} rows and not raising false alarms. "
        "0 is useless, 1.0 is perfect.",
        "accuracy": "Accuracy: the share of rows the model gets right. 1.0 is perfect.",
        "f1_macro": "Macro F1: how well each class is found, averaged so that small classes "
        "count as much as big ones. 1.0 is perfect.",
        "log_loss": "Log loss: how far the predicted chances are from what really happened. "
        "Lower is better; 0 is perfect.",
        "rmse": f"RMSE: the typical size of an error, in the units of '{target}'. Big errors "
        "count extra. Lower is better.",
        "mae": f"MAE: the average size of an error, in the units of '{target}'. Lower is better.",
        "rmsle": "RMSLE: the typical error in relative terms (10% too high counts like 10% too "
        "low). Lower is better.",
        "r2": f"R²: how much of the ups and downs of '{target}' the model explains. 0 is no "
        "better than always guessing the average, 1.0 is perfect.",
    }
    return sentences[metric]


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:.3f}"


# ---------- building the report ----------


def build_report(run_dir: str | Path, problems: list[str]) -> Path:
    """Write report.html. A chart that fails is listed in `problems`; the report goes on."""
    run_dir = Path(run_dir)
    data = _load(run_dir)
    charts = make_charts(data, problems)
    view = _view(data)
    environment = Environment(loader=PackageLoader("automl_agent", "templates"), autoescape=True)
    html = environment.get_template("report.html").render(
        **view, charts=charts, problems=problems, glossary=GLOSSARY, fmt=fmt
    )
    path = run_dir / REPORT_FILE
    path.write_text(html, encoding="utf-8")
    return path


def make_charts(data: dict, problems: list[str]) -> dict[str, str | None]:
    """The charts as base64 PNG text. A chart that fails is None and listed in problems."""
    charts = {}
    for key, make in (
        ("comparison", _chart_comparison),
        ("result", _chart_result),
        ("importance", _chart_importance),
    ):
        try:
            charts[key] = make(data)
        except Exception as error:  # a chart must never stop the report
            problems.append(f"chart '{key}': {type(error).__name__}: {error}"[:300])
            charts[key] = None
    return charts


def app_view(run_dir: str | Path) -> dict:
    """Phase 10: the same values and charts as the report, for the app's Results screen.
    Built from the saved files only, so the test set is never opened again."""
    data = _load(Path(run_dir))
    problems: list[str] = []
    charts = make_charts(data, problems)
    view = _view(data)
    view["built"] = None  # not a report: no build time
    return view | {"charts": charts, "problems": problems, "glossary": GLOSSARY}


def _read(run_dir: Path, name: str):
    """A saved JSON file, or None if that step did not finish."""
    path = run_dir / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _load(run_dir: Path) -> dict:
    names = {
        "run": files.RUN_FILE,
        "task": "task.json",
        "mapping": "target_mapping.json",
        "training": "training/results.json",
        "tuning": files.TUNING_FILE,
        "winner": "winner.json",
        "split": "split.json",
        "leak_decisions": "leak_decisions.json",
        "leakage": "leakage.json",
        "cleaning_log": files.CLEANING_LOG_FILE,
        "versions": "versions.json",
        "scores": files.SCORES_FILE,
        "explain": files.EXPLAIN_FILE,
        "errors": files.ERRORS_FILE,
        "fairness": files.FAIRNESS_FILE,
        "threshold_table": files.THRESHOLD_TABLE_FILE,
        "llm": "llm_decisions.json",
        "agent": "agent_log.json",
        "explanation": files.EXPLANATION_FILE,
    }
    data = {key: _read(run_dir, name) for key, name in names.items()}
    data["run_id"] = run_dir.name
    data["run_dir"] = run_dir
    return data


def _view(d: dict) -> dict:
    """Everything the template shows, as plain values (no HTML)."""
    task, mapping, winner, scores = d["task"], d["mapping"], d["winner"], d["scores"]
    problem_type, metric, target = task["problem_type"], task["metric"], task["target"]
    positive = mapping.get("positive_label")
    classes = mapping.get("classes", [])
    view = {
        "run_id": d["run_id"],
        "file": d["run"]["file"],
        "created": d["run"].get("created_at", ""),
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": target,
        "problem_type": problem_type,
        "classes": classes,
        "positive": positive,
        "question": _question(problem_type, classes, positive),
        "metric": metric,
        "metric_name": NAMES[metric],
        "metric_sentence": metric_sentence(metric, target, positive),
        "lower_is_better": metric in {"log_loss", "rmse", "mae", "rmsle"},
        "winner_name": display_name(winner["model"], problem_type),
        "winner_idea": IDEAS[winner["model"]],
        "winner_reason": winner["reason"],
        "practically_equal": winner["practically_equal"],
        "winner_cv": shown(metric, winner["mean"]),
        "threshold": winner["threshold_details"],
        "threshold_table": d["threshold_table"],
        "scores": scores,
        "extras": _extras(scores, target, positive),
        "outcome": _outcome_sentences(scores, problem_type, positive),
        "comparison": _comparison(d["training"], d["tuning"], winner, problem_type, metric),
        "tuning": _tuning(d["tuning"], problem_type, metric),
        "overfit": None,
        "explain": d["explain"],
        "errors": _errors(d["errors"], problem_type),
        "fairness": d["fairness"],
        "steps": _steps(d),
        "planning": _planning(d["llm"]),
        "agent": _agent(d["agent"]),
        "summary": _summary(d["explanation"]),
        "versions": d["versions"] or {},
    }
    if scores:
        view["overfit"] = overfit_check(
            winner["train_score"],
            winner["cv_mean_final"],
            winner["cv_std_final"],
            scores["score"],
            metric,
        )
    return view


def _question(problem_type: str, classes: list[str], positive: str | None) -> str:
    if problem_type == "binary":
        negative = next(c for c in classes if c != positive)
        return f"'{positive}' or '{negative}'"
    if problem_type == "multiclass":
        return "one of " + ", ".join(f"'{c}'" for c in classes)
    return "a number"


def _extras(scores: dict | None, target: str, positive: str | None) -> list[dict]:
    if not scores:
        return []
    return [
        {"name": NAMES[m], "value": v, "sentence": metric_sentence(m, target, positive)}
        for m, v in scores["extra"].items()
    ]


def _outcome_sentences(scores: dict | None, problem_type: str, positive: str | None) -> list[str]:
    """The confusion matrix, or the size of the errors, in words."""
    if not scores:
        return []
    if problem_type == "regression":
        return [
            f"Half of the predictions are within {fmt(scores['median_abs_error'])} of the true "
            "value.",
        ]
    if problem_type == "binary":
        (tn, fp), (fn, tp) = scores["confusion"]
        real, said = tp + fn, tp + fp
        found = [
            f"Of the {real} test rows that really were '{positive}', the model found {tp}"
            f" ({_share(tp, real)}) and missed {fn}.",
            f"It answered '{positive}' for {said} rows: {tp} of them were right"
            f" ({_share(tp, said)}) and {fp} were false alarms.",
        ]
        return found
    return [
        f"Of the {row['rows']} test rows that really were '{row['class']}', the model found "
        f"{round(row['recall'] * row['rows'])} ({row['recall']:.0%})."
        for row in scores["per_class"]
    ]


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def _comparison(training: dict, tuning: list | None, winner: dict, problem_type, metric):
    tuned = {t["model"] for t in tuning or []}
    rows = []
    for m in training["models"]:
        rows.append(
            {
                "name": display_name(m["model"], problem_type),
                "idea": IDEAS[m["model"]],
                "ok": m["status"] == "ok",
                "cv": shown(metric, m["mean"]) if m["mean"] is not None else None,
                "spread": m["std"],
                "seconds": m["seconds"],
                "error": m["error"],
                "tuned": m["model"] in tuned,
                "winner": m["model"] == winner["model"],
                "sort": m["mean"] if m["mean"] is not None else -np.inf,
            }
        )
    return sorted(rows, key=lambda r: -r["sort"])


def _tuning(tuning: list | None, problem_type: str, metric: str) -> list[dict]:
    rows = []
    for t in tuning or []:
        finished = [x for x in t["trials"] if x["status"] == "ok"]
        best = max(finished, key=lambda x: (x["mean"], -x["number"]))
        default = t["trials"][0]
        settings = ", ".join(f"{k} = {_setting(v)}" for k, v in best["params"].items())
        rows.append(
            {
                "name": display_name(t["model"], problem_type),
                "trials": len(t["trials"]),
                "failed": len(t["trials"]) - len(finished),
                "stopped_by": t["stopped_by"],
                "default": shown(metric, default["mean"]) if default["mean"] is not None else None,
                "best": shown(metric, best["mean"]),
                "best_trial": best["number"],
                "settings": settings or "the default settings",
            }
        )
    return rows


def _setting(value) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _errors(errors: dict | None, problem_type: str) -> dict | None:
    if not errors:
        return None
    as_share = problem_type != "regression"
    show = (lambda v: f"{v:.0%}") if as_share else fmt
    return {
        "made_from": errors["made_from"],
        "measure": errors["measure"],
        "overall": show(errors["overall"]),
        "groups": [
            {
                "rule": g["rule"],
                "rows": g["rows"],
                "share": f"{g['share']:.0%}",
                "error": show(g["error"]),
            }
            for g in errors["groups"]
        ],
    }


def _steps(d: dict) -> dict:
    """The data and the steps, for the last part of the report."""
    run, split, training = d["run"], d["split"], d["training"]
    log = [e for e in d["cleaning_log"] or [] if e["cells_changed"] or e["rows_removed"]]
    decisions = d["leak_decisions"] or {}
    return {
        "rows_loaded": run["rows_loaded"],
        "rows_cleaned": run["rows_cleaned"],
        "rows_train": split["rows_train"],
        "rows_test": split["rows_test"],
        "split": split["config"]["split"],
        "split_column": split["config"]["split_column"],
        "n_folds": split["n_folds"],
        "fold_kind": split["fold_kind"],
        "seed": run["seed"],
        "cleaning": log,
        "excluded": training["recipe"]["excluded"],
        "used": training["recipe"]["rules"],
        "kept": decisions.get("keep", []),
        "dropped": decisions.get("drop", []),
        "warnings": run.get("warnings", []),
        "trials": run["n_trials"],
        "minutes": run["time_limit_seconds"] / 60,
    }


STEP_NAMES = {
    "understand_task": "Task (target, problem type, metric)",
    "plan_cleaning": "Cleaning plan",
}


def _planning(llm: dict | None) -> dict | None:
    """Who made each decision (Phase 6). None for runs started with --target only."""
    if not llm:
        return None
    rows = []
    for d in llm["decisions"]:
        if d["source"] == "user":
            who = "you (command line or file)"
        elif d["source"] == "default":
            who = "built-in default"
        else:
            who = f"LLM: {d['source']}, {d['model']}" + (
                " (saved answer)" if d["from_cache"] else ""
            )
        rows.append(
            {
                "step": STEP_NAMES.get(d["step"], d["step"]),
                "who": who,
                "attempts": d["attempts"],
                "problems": d["problems"],
            }
        )
    return {"goal": llm["goal"], "rows": rows}


def _agent(log: dict | None) -> dict | None:
    """The decision log of the agent loop (Phase 7). None for runs without --query."""
    if not log:
        return None
    first = log["rounds"][0]["made_by"] if log["rounds"] else "default plan"
    return log | {"first": first}


def _summary(found: dict | None) -> dict | None:
    """The short explanation: by the LLM with checked numbers, or the standard text."""
    if not found:
        return None
    if found["source"] == "llm":
        who = f"written by {found['provider']}, {found['model']}; every number was checked"
    else:
        who = "standard text"
    return {"text": found["text"], "who": who}


# ---------- charts (PNG inside the page, so the report is one file) ----------


def _png(figure) -> str:
    buffer = io.BytesIO()
    figure.tight_layout()
    figure.savefig(buffer, format="png", dpi=90)
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _chart_comparison(d: dict) -> str:
    """CV score of every model, with the spread between folds."""
    metric, problem_type = d["task"]["metric"], d["task"]["problem_type"]
    models = [m for m in d["training"]["models"] if m["status"] == "ok"]
    models.sort(key=lambda m: m["mean"])
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots()
        names = [display_name(m["model"], problem_type) for m in models]
        values = [shown(metric, m["mean"]) for m in models]
        colours = ["#2b7a3d" if m["model"] == d["winner"]["model"] else "#8aa1b1" for m in models]
        axes.barh(names, values, xerr=[m["std"] for m in models], color=colours)
        axes.set_xlabel(f"CV {NAMES[metric]} (before tuning)")
        axes.set_title("All models on the same CV folds (green: the winner)")
        return _png(figure)


def _chart_result(d: dict) -> str | None:
    """Classification: the confusion matrix. Regression: predicted against actual."""
    scores = d["scores"]
    if not scores:
        return None
    with plt.rc_context(PLOT_STYLE):
        if d["task"]["problem_type"] == "regression":
            return _scatter(d)
        matrix = np.asarray(scores["confusion"])
        labels = [str(c) for c in scores["classes"]]
        figure, axes = plt.subplots(figsize=(5 + 0.3 * len(labels), 4 + 0.3 * len(labels)))
        axes.imshow(matrix, cmap="Blues")
        axes.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axes.set_yticks(range(len(labels)), labels)
        axes.set_xlabel("What the model said")
        axes.set_ylabel("What was true")
        for i in range(len(labels)):
            for j in range(len(labels)):
                axes.text(j, i, str(matrix[i, j]), ha="center", va="center")
        axes.set_title("Test rows: true answer against the model's answer")
        return _png(figure)


def _scatter(d: dict) -> str:
    """Regression only: needs the saved test predictions (not the test set itself)."""
    pred = pd.read_parquet(d["run_dir"] / PREDICTIONS_FILE)
    figure, axes = plt.subplots()
    axes.scatter(pred["actual"], pred["predicted"], s=8, alpha=0.5)
    low = float(min(pred["actual"].min(), pred["predicted"].min()))
    high = float(max(pred["actual"].max(), pred["predicted"].max()))
    axes.plot([low, high], [low, high], color="grey", linestyle="--", label="perfect")
    axes.set_xlabel(f"True {d['task']['target']}")
    axes.set_ylabel("Predicted")
    axes.legend()
    axes.set_title("Test rows: predicted against true value")
    return _png(figure)


def _chart_importance(d: dict) -> str | None:
    explain = d["explain"]
    if not explain or not explain["features"]:
        return None
    features = explain["features"][::-1]
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(figsize=(7, 1 + 0.35 * len(features)))
        axes.barh([f["feature"] for f in features], [f["value"] for f in features])
        axes.set_xlabel(
            "average effect on the prediction (SHAP)"
            if explain["method"] == "SHAP"
            else "drop in score when the column is shuffled"
        )
        axes.set_title("What the model looks at most")
        return _png(figure)
