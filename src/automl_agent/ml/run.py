"""Phase 4: one complete run, from a CSV file to a saved model and an HTML report.

The safe order (section 4):
1. Phases 2 and 3: split, lock the test set, leakage checks, compare models on saved folds.
2. Tune the best 2 models on the same folds. Choose the winner by CV score.
3. Threshold from out-of-fold predictions of the training rows.
4. Fit the winner on all training rows and SAVE it, with its settings and threshold.
5. Only then: open the test set once (ml/final_test.py) and save its predictions at once.
6. Scores, explanation, error groups, fairness and the report are made from saved files,
   so `finish_run` can make them again without opening the test set.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.data.splitter import load_folds, load_train
from automl_agent.ml.budget import TimeBudget
from automl_agent.ml.evaluator import OPENED_FILE
from automl_agent.ml.explain import error_groups, importance, sample_rows
from automl_agent.ml.export import WINNER_FILE, save_columns, save_model, save_versions
from automl_agent.ml.final_test import PREDICTIONS_FILE, SENSITIVE_PREFIX, run_final_test
from automl_agent.ml.pipeline import Recipe
from automl_agent.ml.predict import read_json
from automl_agent.ml.results import (
    decide_outputs,
    fairness,
    metric_value,
    scores_by_fold,
    scores_on_test,
)
from automl_agent.ml.target import TargetMapping, to_codes
from automl_agent.ml.threshold import Threshold, best_threshold, threshold_table
from automl_agent.ml.train_run import TrainError, TrainResult, train_file
from automl_agent.ml.trainer import fit_pipeline, out_of_fold, predict_frame
from automl_agent.ml.tuner import DEFAULT_TRIALS, ModelTuning, Winner, choose_winner, tune_models
from automl_agent.schemas import PipelinePlan, TaskSpec

RUN_FILE = "run.json"
CLEANING_LOG_FILE = "cleaning_log.json"
TUNING_FILE = "tuning/results.json"
OOF_FILE = "oof.parquet"
SCORES_FILE = "test/scores.json"
EXPLAIN_FILE = "explain.json"
ERRORS_FILE = "error_groups.json"
FAIRNESS_FILE = "fairness.json"
THRESHOLD_TABLE_FILE = "threshold_table.json"
PROBLEMS_FILE = "report_problems.json"
EXPLANATION_FILE = "explanation.json"
MAX_PROBLEM_LENGTH = 300


class RunError(TrainError):
    """The run cannot go on. The message says why and what to do."""


@dataclass
class RunResult:
    run_dir: Path
    trained: TrainResult
    tunings: list[ModelTuning]
    winner: Winner
    threshold: Threshold
    problems: list[str]
    report: Path | None
    clock_seconds: float = 0.0  # from the end of the split to the saved test scores


def run_file(
    path: str | Path,
    target: str,
    *,
    seed: int,
    max_mb: float,
    max_rows: int,
    time_limit_seconds: float,
    n_trials: int = DEFAULT_TRIALS,
    sensitive: list[str] | tuple[str, ...] = (),
    full_report: bool = True,
    query: str | None = None,
    explainer=None,
    on_stage=None,
    shown_name: str | None = None,
    **train_options,
) -> RunResult:
    """Run everything on one CSV file. train_options go to train_file (plan, split, ...).

    full_report=False (benchmarks): after the test only the test scores are made. SHAP,
    error groups, the threshold table, fairness, charts and the HTML report are skipped.
    All of them come after the test, so the scores are exactly the same.

    The time limit is firm (ml/budget.py). Its clock starts after loading, cleaning and
    the split. The leakage checks, EDA, training, tuning, the final fit and the test end
    within it. The explanation and the report (full_report=True) come after it.
    explainer(run_dir) -> dict (Phase 7): writes the short summary after the test scores.
    on_stage(name) (Phase 9): called when a stage of section 5 starts, for the live log.
    shown_name (Phase 9): the file name the user gave, for the report. An upload is saved
    under a random name, which means nothing to the reader.
    """
    stage = on_stage or (lambda name: None)
    budget = TimeBudget(time_limit_seconds)
    trained = train_file(
        path,
        target,
        seed=seed,
        max_mb=max_mb,
        max_rows=max_rows,
        time_limit_seconds=time_limit_seconds,
        budget=budget,
        on_stage=on_stage,
        **train_options,
    )
    run_dir, task = trained.run_dir, trained.task
    train, folds = load_train(run_dir), load_folds(run_dir)
    _check_sensitive(sensitive, train, target)
    name = shown_name or Path(path).name
    _save_start(trained, name, seed, time_limit_seconds, n_trials, list(sensitive), query)
    _update_run(run_dir, seconds_before_clock=round(budget.before_start, 3))

    y = to_codes(train[target], trained.mapping)
    X = train[trained.recipe.input_columns]
    n_classes = len(trained.mapping.classes)
    stage("tuning")
    tunings = tune_models(
        trained.results,
        X,
        y,
        folds,
        trained.recipe,
        trained.plan,
        problem_type=task.problem_type,
        metric=task.metric,
        seed=seed,
        n_classes=n_classes,
        n_trials=n_trials,
        budget=budget,
    )
    _write(run_dir / TUNING_FILE, [t.model_dump() for t in tunings])
    winner = choose_winner(tunings, task.metric, task.problem_type)

    # Threshold and final fit: training rows only. The test set is still locked.
    setting = (trained.recipe, trained.plan, task.problem_type, seed)
    oof = out_of_fold(winner.model, winner.params, X, y, folds, *setting)
    threshold = choose_threshold(oof, y, task)
    model = fit_pipeline(winner.model, winner.params, X, y, *setting)
    _save_winner(run_dir, model, winner, threshold, oof, X, y, folds, task, n_classes, seed)
    save_columns(run_dir, train, trained.recipe, _profile_kinds(trained), target)
    save_versions(run_dir)
    _update_run(run_dir, stage="saved")

    stage("testing")
    run_final_test(run_dir, list(sensitive))  # the test set is opened here, once
    clock_seconds = budget.used()
    _update_run(run_dir, stage="tested", seconds_on_clock=round(clock_seconds, 3))
    stage("reporting")
    if full_report:
        problems, report = finish_run(run_dir, explainer)
    else:
        problems, report = finish_scores_only(run_dir), None
    _update_run(run_dir, stage="done", finished_at=_now(), full_report=full_report)
    return RunResult(run_dir, trained, tunings, winner, threshold, problems, report, clock_seconds)


def choose_threshold(oof: pd.DataFrame, y: pd.Series, task: TaskSpec) -> Threshold:
    """Binary only, from out-of-fold predictions of the training rows."""
    if task.problem_type != "binary":
        note = (
            "Not needed: the predicted value is used as it is."
            if task.problem_type == "regression"
            else "Not needed: the most likely class is predicted."
        )
        return Threshold(value=0.5, searched=False, rows=len(oof), note=note)
    return best_threshold(y.loc[oof.index].to_numpy(), oof["1"].to_numpy(), task.metric)


# ---------- saving before the test ----------


def _check_sensitive(sensitive, train: pd.DataFrame, target: str) -> None:
    unknown = [c for c in sensitive if c not in train.columns or c == target]
    if unknown:
        raise RunError(
            f"--sensitive must name a column of the data (not the target): {', '.join(unknown)}"
        )


def _profile_kinds(trained: TrainResult) -> dict[str, str]:
    return {c.name: c.kind for c in trained.explore.profile.columns}


def _save_start(trained: TrainResult, name, seed, limit, n_trials, sensitive, query=None) -> None:
    explored = trained.explore
    info = {
        "file": name,
        "query": query,
        "created_at": _now(),
        "stage": "tuning",
        "seed": seed,
        "time_limit_seconds": limit,
        "n_trials": n_trials,
        "sensitive": sensitive,
        "rows_loaded": explored.rows_loaded,
        "rows_cleaned": explored.rows_cleaned,
        "problem_type_guessed": explored.problem_type_guessed,
        "warnings": explored.warnings,
    }
    _write(trained.run_dir / RUN_FILE, info)
    _write(trained.run_dir / CLEANING_LOG_FILE, [e.model_dump() for e in explored.cleaning_log])


def _save_winner(run_dir, model, winner, threshold, oof, X, y, folds, task, n_classes, seed):
    """Everything about the winner, saved BEFORE the test set is opened."""
    metric, problem_type = task.metric, task.problem_type
    sha = save_model(run_dir, model)
    oof.to_parquet(run_dir / OOF_FILE)
    # The score on the rows the model learned from, to compare with CV and test later.
    output = predict_frame(model, X, problem_type)
    values, chances = decide_outputs(output, problem_type, threshold.value)
    train_score = metric_value(metric, y.to_numpy(), values, chances, n_classes)
    cv = scores_by_fold(oof, y, folds, metric, problem_type, threshold.value, n_classes)
    if problem_type == "regression":
        dummy = {"mean": float(y.mean())}
    else:
        shares = np.bincount(y.to_numpy(), minlength=n_classes) / len(y)
        dummy = {"class_shares": shares.tolist()}
    data = winner.model_dump() | {
        "metric": metric,
        "seed": seed,
        "threshold": threshold.value,
        "threshold_details": threshold.model_dump(),
        "model_sha256": sha,
        "train_score": train_score,
        "cv_scores_final": cv,
        "cv_mean_final": float(np.mean(cv)),
        "cv_std_final": float(np.std(cv)),
        "dummy": dummy,
        "saved_at": _now(),
    }
    _write(run_dir / WINNER_FILE, data)


# ---------- after the test: everything from saved files ----------


def finish_run(run_dir: str | Path, explainer=None) -> tuple[list[str], Path | None]:
    """Make every missing result after the test, then the report. Never opens the test set.

    A failed step is listed as a problem and the others go on. Run it again later to
    retry the failed steps: results that were saved are kept.
    explainer(run_dir) -> dict: the summary of a run with --query (agent/reporter.py).
    """
    from automl_agent.ml.report import build_report  # report imports this module

    run_dir = Path(run_dir)
    _require_predictions(run_dir)
    context = load_context(run_dir)
    steps = [
        (SCORES_FILE, "test scores", _make_scores),
        (EXPLAIN_FILE, "importance (SHAP)", _make_importance),
        (ERRORS_FILE, "error groups", _make_error_groups),
    ]
    if explainer is not None:
        steps.append((EXPLANATION_FILE, "explanation", lambda c: explainer(run_dir)))
    if context["task"].problem_type == "binary":
        steps.append((THRESHOLD_TABLE_FILE, "threshold table", _make_threshold_table))
    if context["run"].get("sensitive"):
        steps.append((FAIRNESS_FILE, "fairness check", _make_fairness))
    problems = []
    for name, title, make in steps:
        if (run_dir / name).is_file():
            continue
        try:
            _write(run_dir / name, make(context))
        except Exception as error:  # one failed step must not stop the report
            problems.append(_problem(title, error))
    report = None
    try:
        report = build_report(run_dir, problems)
    except Exception as error:
        problems.append(_problem("report", error))
    _write(run_dir / PROBLEMS_FILE, problems)
    return problems, report


def finish_scores_only(run_dir: str | Path) -> list[str]:
    """Benchmark mode: only test/scores.json, made exactly as in finish_run.
    `automl report <run_folder>` can still make the rest later from the saved files."""
    run_dir = Path(run_dir)
    _require_predictions(run_dir)
    _write(run_dir / SCORES_FILE, _make_scores(load_context(run_dir)))
    _write(run_dir / PROBLEMS_FILE, [])
    return []


def _require_predictions(run_dir: Path) -> None:
    if (run_dir / PREDICTIONS_FILE).is_file():
        return
    if (run_dir / OPENED_FILE).is_file():
        raise RunError(
            "The test set of this run was opened, but its predictions were not saved. The "
            "test set may be opened only once, so this run cannot be finished. Start a new run."
        )
    raise RunError(f"The folder {run_dir} has no test predictions. Use 'automl run' first.")


def load_context(run_dir: Path) -> dict:
    """Everything the steps after the test need, read from the run folder."""
    training = read_json(run_dir, "training/results.json")
    task = TaskSpec.model_validate(read_json(run_dir, "task.json"))
    mapping = TargetMapping.model_validate(read_json(run_dir, "target_mapping.json"))
    train = load_train(run_dir)
    return {
        "run_dir": run_dir,
        "run": read_json(run_dir, RUN_FILE),
        "task": task,
        "mapping": mapping,
        "winner": read_json(run_dir, WINNER_FILE),
        "columns": read_json(run_dir, "columns.json"),
        "recipe": Recipe.model_validate(training["recipe"]),
        "plan": PipelinePlan.model_validate(read_json(run_dir, "pipeline_plan.json")),
        "train": train,
        "y": to_codes(train[task.target], mapping),
        "folds": load_folds(run_dir),
        "predictions": pd.read_parquet(run_dir / PREDICTIONS_FILE),
    }


def _make_scores(c: dict) -> dict:
    task = c["task"]
    return scores_on_test(
        c["predictions"],
        task.metric,
        task.problem_type,
        c["mapping"],
        c["winner"]["dummy"],
        c["winner"]["seed"],
    )


def _make_importance(c: dict) -> dict:
    """Explain a copy of the winner fitted on the last fold's training part, on rows of that
    fold's validation part: rows it did not learn from. On its own training rows, encodings
    such as target encoding already 'know' the answer and would look too important."""
    winner, task, fold = c["winner"], c["task"], c["folds"][-1]
    X = c["train"][c["columns"]["input_columns"]]
    y = c["y"]
    model = fit_pipeline(
        winner["model"],
        winner["params"],
        X.loc[fold.train],
        y.loc[fold.train],
        c["recipe"],
        c["plan"],
        task.problem_type,
        winner["seed"],
    )
    rows = sample_rows(X.loc[fold.valid], winner["seed"])
    found = importance(model, rows, y.loc[rows.index], winner["seed"])
    found["note"] = (
        f"Measured on {len(rows)} training rows that this copy of the winning model did not "
        f"learn from (it learned from the other {len(fold.train)} training rows)."
    )
    return found


def _make_error_groups(c: dict) -> dict:
    oof = pd.read_parquet(c["run_dir"] / OOF_FILE)
    return error_groups(
        c["train"],
        c["y"],
        oof,
        c["task"].problem_type,
        c["winner"]["threshold"],
        c["columns"]["kinds"],
        c["winner"]["seed"],
    )


def _make_threshold_table(c: dict) -> list[dict]:
    """Other thresholds, from out-of-fold predictions of the training rows only.
    Information for the report: the saved threshold and the test score stay as they are."""
    oof = pd.read_parquet(c["run_dir"] / OOF_FILE)
    return threshold_table(c["y"].loc[oof.index].to_numpy(), oof["1"].to_numpy())


def _make_fairness(c: dict) -> list[dict]:
    pred = c["predictions"]
    values = {column: pred[SENSITIVE_PREFIX + column] for column in c["run"]["sensitive"]}
    return fairness(pred, values, c["train"], c["task"].problem_type, c["mapping"])


# ---------- small helpers ----------


def _problem(title: str, error: Exception) -> str:
    return f"{title}: {type(error).__name__}: {error}"[:MAX_PROBLEM_LENGTH]


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _update_run(run_dir: Path, **changes) -> None:
    info = read_json(run_dir, RUN_FILE) | changes
    _write(run_dir / RUN_FILE, info)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
