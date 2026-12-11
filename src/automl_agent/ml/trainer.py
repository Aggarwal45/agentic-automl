"""Train every model on the saved CV folds and record the result of each fold.

Rules (section 4): every model uses the same folds (rule 4), and the whole pipeline
is fitted again in every fold on that fold's training rows only (rule 2). The test
set is not touched here: this module never imports ml/evaluator.py.
"""

import time
import warnings
from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.utils.class_weight import compute_sample_weight

from automl_agent.data.splitter import Fold
from automl_agent.ml.budget import TimeBudget
from automl_agent.ml.metrics import NEEDS_PROBABILITIES, score
from automl_agent.ml.models import BASELINES, make_model
from automl_agent.ml.pipeline import Recipe, build_pipeline
from automl_agent.schemas import PipelinePlan, ProblemType

TIME_SHARE_FOR_TRAINING = 0.6  # stop starting new models after 60% of the run's time
TOP_MODELS = 2  # the best 2 models are tuned; one of them wins
MAX_ERROR_LENGTH = 300
MAX_WARNINGS = 3


class ModelResult(BaseModel):
    """The scores of one model. Scores are "higher is better" (errors are negative)."""

    model: str
    status: Literal["ok", "failed", "skipped"]
    fold_scores: list[float] = []  # one per fold, on the fold's validation rows
    train_scores: list[float] = []  # one per fold, on the fold's training rows
    mean: float | None = None
    std: float | None = None
    train_mean: float | None = None
    seconds: float = 0.0
    error: str = ""
    warnings: list[str] = []


def models_to_train(plan: PipelinePlan) -> list[str]:
    """The dummy and linear baselines always come first, then the plan's models."""
    return BASELINES + [m for m in plan.models if m not in BASELINES]


def train_models(
    train: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    recipe: Recipe,
    plan: PipelinePlan,
    *,
    problem_type: ProblemType,
    metric: str,
    seed: int,
    started: float,
    time_limit_seconds: float,
    n_classes: int = 0,
    budget: TimeBudget | None = None,
) -> list[ModelResult]:
    """Train every model of the plan. One failed model never stops the others.

    `train` holds the training rows (index = row numbers) and `y` the encoded target.
    `started` is time.monotonic() at the start of the run. The run's budget may be
    given instead; then started and time_limit_seconds are not used.
    """
    budget = budget or TimeBudget(time_limit_seconds, started=started)
    X = train[recipe.input_columns]  # the only columns a model may ever see
    results = []
    for name in models_to_train(plan):
        if budget.used() > TIME_SHARE_FOR_TRAINING * budget.limit:
            results.append(
                ModelResult(
                    model=name,
                    status="skipped",
                    error="not started: 60% of the run's time limit was used",
                )
            )
            continue
        # The baselines are fast and always finish: a run needs at least one model.
        check = None if name in BASELINES else time_check(budget, len(folds))
        setting = (problem_type, metric, seed, n_classes)
        results.append(train_one(name, X, y, folds, recipe, plan, *setting, keep_going=check))
        budget.reserve = end_reserve([r.seconds for r in best_finished(results)], budget, folds)
    return results


def best_finished(results: list[ModelResult], n: int = TOP_MODELS) -> list[ModelResult]:
    """The n best finished models by mean CV score, without the dummy baseline."""
    finished = [r for r in results if r.status == "ok" and r.model != "dummy"]
    return sorted(finished, key=lambda r: -r.mean)[:n]


def end_reserve(cv_seconds: list[float], budget: TimeBudget, folds: list[Fold]) -> float:
    """Time to keep for the end of the run: enough for the slowest likely winner."""
    return max((budget.end_cost(s, len(folds)) for s in cv_seconds), default=0.0)


def time_check(budget: TimeBudget, n_folds: int) -> Callable[[float, float], bool]:
    """Asked between folds: may this model go on? Its own end must fit too, if it wins."""

    def keep_going(seconds_left: float, total_seconds: float) -> bool:
        return budget.has_room(seconds_left, budget.end_cost(total_seconds, n_folds))

    return keep_going


def train_one(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    recipe: Recipe,
    plan: PipelinePlan,
    problem_type: ProblemType,
    metric: str,
    seed: int,
    n_classes: int,
    params: dict | None = None,
    keep_going: Callable[[float, float], bool] | None = None,
) -> ModelResult:
    """Train one model with the given settings (None: defaults) on every saved fold.

    keep_going(seconds_left, total_seconds) is asked after every fold, with the time
    this model still needs and its total time, both guessed from the folds so far.
    If it says no, the model stops and its result is "skipped".
    """
    start = time.perf_counter()
    valid_scores: list[float] = []
    train_scores: list[float] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for number, fold in enumerate(folds, start=1):
                X_fit, y_fit = X.loc[fold.train], y.loc[fold.train]
                pipeline = fit_pipeline(
                    name, params, X_fit, y_fit, recipe, plan, problem_type, seed
                )
                X_valid, y_valid = X.loc[fold.valid], y.loc[fold.valid]
                valid_scores.append(_score(pipeline, X_valid, y_valid, metric, n_classes))
                train_scores.append(_score(pipeline, X_fit, y_fit, metric, n_classes))
                spent = time.perf_counter() - start
                total = spent / number * len(folds)
                if keep_going and not keep_going(total - spent, total):
                    return _stopped(name, number, len(folds), spent, caught)
        except Exception as error:  # any error: one failed model must not stop the run
            return ModelResult(
                model=name,
                status="failed",
                seconds=round(time.perf_counter() - start, 2),
                error=f"{type(error).__name__}: {error}"[:MAX_ERROR_LENGTH],
                warnings=_unique_messages(caught),
            )
    return ModelResult(
        model=name,
        status="ok",
        fold_scores=valid_scores,
        train_scores=train_scores,
        mean=float(np.mean(valid_scores)),
        std=float(np.std(valid_scores)),
        train_mean=float(np.mean(train_scores)),
        seconds=round(time.perf_counter() - start, 2),
        warnings=_unique_messages(caught),
    )


def _stopped(name: str, number: int, n_folds: int, spent: float, caught) -> ModelResult:
    return ModelResult(
        model=name,
        status="skipped",
        seconds=round(spent, 2),
        error=f"stopped after fold {number} of {n_folds}: not enough time left in the limit",
        warnings=_unique_messages(caught),
    )


def fit_pipeline(
    name: str,
    params: dict | None,
    X: pd.DataFrame,
    y: pd.Series,
    recipe: Recipe,
    plan: PipelinePlan,
    problem_type: ProblemType,
    seed: int,
):
    """Build a fresh pipeline for one model and fit it on exactly these rows."""
    model = make_model(name, problem_type, seed, params)
    scale = name == "linear"  # only linear models need scaled inputs
    pipeline = build_pipeline(
        recipe, plan, model, problem_type=problem_type, scale=scale, seed=seed
    )
    pipeline.fit(X, y, **fit_params(plan, y))
    return pipeline


def fit_params(plan: PipelinePlan, y_fit: pd.Series) -> dict:
    """Class weights, computed from the rows being fitted only."""
    if plan.imbalance != "class_weight":
        return {}
    return {"model__sample_weight": compute_sample_weight("balanced", y_fit)}


def out_of_fold(
    name: str,
    params: dict | None,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    recipe: Recipe,
    plan: PipelinePlan,
    problem_type: ProblemType,
    seed: int,
) -> pd.DataFrame:
    """Out-of-fold predictions: each training row is predicted by the fold model that
    did NOT see it. Classification: one probability column per class code ("0", "1",
    ...). Regression: one column "prediction". Index = row numbers.
    """
    parts = []
    for fold in folds:
        X_fit, y_fit = X.loc[fold.train], y.loc[fold.train]
        pipeline = fit_pipeline(name, params, X_fit, y_fit, recipe, plan, problem_type, seed)
        X_valid = X.loc[fold.valid]
        parts.append(predict_frame(pipeline, X_valid, problem_type))
    oof = pd.concat(parts)
    # TimeSeriesSplit: the oldest rows are never in a validation part, so they are absent.
    return oof.sort_index()


def predict_frame(pipeline, X: pd.DataFrame, problem_type: ProblemType) -> pd.DataFrame:
    """Probabilities per class code, or the predicted number for regression."""
    if problem_type == "regression":
        return pd.DataFrame({"prediction": pipeline.predict(X)}, index=X.index)
    proba = pipeline.predict_proba(X)
    columns = [str(code) for code in range(proba.shape[1])]
    return pd.DataFrame(proba, index=X.index, columns=columns)


def _score(pipeline, X: pd.DataFrame, y: pd.Series, metric: str, n_classes: int) -> float:
    if metric in NEEDS_PROBABILITIES:
        output = pipeline.predict_proba(X)
    else:
        output = pipeline.predict(X)
    return score(metric, y.to_numpy(), np.asarray(output), n_classes)


def _unique_messages(caught: list) -> list[str]:
    messages: list[str] = []
    for item in caught:
        text = f"{item.category.__name__}: {str(item.message)[:200]}"
        if text not in messages:
            messages.append(text)
    return messages[:MAX_WARNINGS]
