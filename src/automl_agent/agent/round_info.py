"""What the review of a round may see (Phase 7). Training rows only, never the test set.

For the best plan so far: CV score per model, the spread between folds, the gap between
training and CV scores, weak classes and error groups from out-of-fold predictions, and
feature importance. Values that come from the data (category values in error groups,
feature names) are masked and escaped like the dataset profile.
"""

import pandas as pd

from automl_agent.agent.profile_text import mask, quote, sample_text
from automl_agent.ml.explain import error_groups, importance, sample_rows
from automl_agent.ml.metrics import NAMES, shown
from automl_agent.ml.train_run import PlanContext, PlanResult
from automl_agent.ml.trainer import fit_pipeline, out_of_fold

SHOWN_CLASSES = 10
SHOWN_FEATURES = 10
SHOWN_GROUPS = 3
MAX_DETAIL = 120
HIGH_SHARE = 0.1  # regression: the 10% highest target values


def safe(text: str, limit: int = MAX_DETAIL) -> str:
    """Text made from data values: masked, no < or >, short."""
    return mask(str(text)).replace("<", "\\u003c").replace(">", "\\u003e")[:limit]


# ---------- details of the best model (out-of-fold, training rows only) ----------


def round_details(context: PlanContext, result: PlanResult) -> dict:
    """Weak classes, error groups and importance of the round's best model.

    A detail that fails is left out with its reason: it must never stop the loop.
    """
    best = result.best()
    if best is None:
        return {"problems": ["no model finished"]}
    task = context.task
    X = context.train[result.recipe.input_columns]
    details: dict = {"model": best.model, "problems": []}
    try:
        setting = (result.recipe, result.plan, task.problem_type, context.seed)
        oof = out_of_fold(best.model, None, X, context.y, context.folds, *setting)
        details["weak"] = weak_spots(oof, context.y, task.problem_type, context.classes)
        kinds = {c: context.kinds[c] for c in result.recipe.input_columns if c in context.kinds}
        found = error_groups(
            context.train, context.y, oof, task.problem_type, 0.5, kinds, context.seed
        )
        details["errors"] = found
    except Exception as error:  # a detail must never stop the loop
        details["problems"].append(f"out-of-fold details: {type(error).__name__}")
    try:
        details["importance"] = round_importance(context, result, best.model)
    except Exception as error:
        details["problems"].append(f"importance: {type(error).__name__}")
    return details


def weak_spots(oof: pd.DataFrame, y: pd.Series, problem_type: str, classes: list[str]) -> list:
    """Classification: recall of each class (weakest first). Regression: the average
    error on the highest target values against the other rows."""
    truth = y.loc[oof.index]
    if problem_type == "regression":
        error = (oof["prediction"] - truth).abs()
        high = truth >= truth.quantile(1 - HIGH_SHARE)
        return [
            {"rows": "highest 10% of the target", "error": float(error[high].mean())},
            {"rows": "other rows", "error": float(error[~high].mean())},
        ]
    predicted = oof.to_numpy().argmax(axis=1)
    found = []
    for code, name in enumerate(classes):
        inside = (truth == code).to_numpy()
        if inside.any():
            recall = float((predicted[inside] == code).mean())
            found.append({"class": name, "share": float(inside.mean()), "recall": recall})
    return sorted(found, key=lambda c: c["recall"])[:SHOWN_CLASSES]


def round_importance(context: PlanContext, result: PlanResult, model: str) -> dict:
    """Like the report: fitted on the last fold's training part, measured on its
    validation part (rows this copy did not learn from)."""
    fold = context.folds[-1]
    X = context.train[result.recipe.input_columns]
    pipeline = fit_pipeline(
        model,
        None,
        X.loc[fold.train],
        context.y.loc[fold.train],
        result.recipe,
        result.plan,
        context.task.problem_type,
        context.seed,
    )
    rows = sample_rows(X.loc[fold.valid], context.seed)
    return importance(pipeline, rows, context.y.loc[rows.index], context.seed)


# ---------- text for the prompt ----------


def task_text(context: PlanContext) -> str:
    """The task and the target, from the training rows only."""
    task, y = context.task, context.train[context.task.target]
    lines = [
        f"Target: {quote(task.target)}, problem type: {task.problem_type}, "
        f"metric: {task.metric} (fixed)."
    ]
    if task.problem_type == "regression":
        lines.append(
            f"Target in the training rows: min {y.min():.4g}, median {y.median():.4g}, "
            f"max {y.max():.4g}, skew {y.skew():.2f}."
        )
    else:
        shares = y.value_counts(normalize=True).head(SHOWN_CLASSES)
        classes = ", ".join(f"{quote(sample_text(c))} {s:.1%}" for c, s in shares.items())
        lines.append(f"Classes in the training rows: {classes}.")
    return "\n".join(lines)


def models_text(result: PlanResult, metric: str) -> list[str]:
    """One line per model: CV mean, spread, train score and the train-CV gap."""
    lines = []
    for r in sorted(result.results, key=lambda r: (r.status != "ok", -(r.mean or 0))):
        if r.status != "ok":
            lines.append(f"- {r.model}: {r.status} ({safe(r.error, 80)})")
            continue
        lines.append(
            f"- {r.model}: CV {shown(metric, r.mean):.4f}, spread {r.std:.4f}, "
            f"train {shown(metric, r.train_mean):.4f}, gap {r.train_mean - r.mean:.4f}, "
            f"{r.seconds:.0f} s"
        )
    return lines


def details_text(details: dict, problem_type: str) -> list[str]:
    lines = []
    model = details.get("model", "the best model")
    weak = details.get("weak")
    if weak and problem_type == "regression":
        parts = [f"{w['rows']}: {w['error']:.4g}" for w in weak]
        lines.append(f"Average error of {model} (out-of-fold): " + "; ".join(parts) + ".")
    elif weak:
        parts = [
            f"{quote(safe(w['class'], 40))} {w['share']:.1%} of rows, recall {w['recall']:.2f}"
            for w in weak
        ]
        lines.append(f"Classes, weakest first ({model}, out-of-fold): " + "; ".join(parts) + ".")
    errors = details.get("errors")
    if errors:
        lines.append(
            f"Error groups ({errors['measure']}, overall {errors['overall']:.3f}, out-of-fold):"
        )
        for g in errors["groups"][:SHOWN_GROUPS]:
            lines.append(f"- {safe(g['rule'])}: {g['error']:.3f} on {g['rows']} rows")
        if not errors["groups"]:
            lines.append("- no group with clearly more errors")
    found = details.get("importance")
    if found:
        top = found["features"][:SHOWN_FEATURES]
        named = ", ".join(f"{safe(f['feature'], 50)} {f['value']:.3g}" for f in top)
        lines.append(f"Importance ({found['method']}, top {len(top)}): {named}.")
    for problem in details.get("problems", []):
        lines.append(f"Not available: {problem}.")
    return lines


def recipe_notes(result: PlanResult, forbidden: dict[str, str], never_use: str) -> dict:
    """For each column: how it is prepared now, or why it is not used."""
    notes = {c: f"now: {rule.note}" for c, rule in result.recipe.rules.items()}
    for column, why in result.recipe.excluded.items():
        prefix = never_use if column in forbidden else "not used now"
        notes[column] = f"{prefix}: {why}"
    return notes


def new_features_text(result: PlanResult) -> list[str]:
    columns = set(result.recipe.input_columns)
    made = [(n, r) for n, r in result.recipe.rules.items() if n not in columns]
    return [f"- {quote(name)}: {safe(rule.note)}" for name, rule in made]


def metric_name(metric: str) -> str:
    return NAMES[metric]
