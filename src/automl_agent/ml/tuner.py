"""Tune the best 2 models with Optuna, then choose the winner by CV score.

Rules (section 4): every trial uses the same saved folds (rule 4) and the whole
pipeline is fitted again in every fold (rule 2). The winner is chosen by CV score,
never by test score (rule 3). The test set is not touched here.

Trial 1 of each model is its default setting. Phase 3 already scored the defaults on
the same folds with the same seed, so that result is reused as trial 1 instead of
being trained again. Tuning therefore can never look worse than not tuning.
"""

import time
from typing import Literal

import numpy as np
import optuna
import pandas as pd
from pydantic import BaseModel

from automl_agent.agent.compare import is_better
from automl_agent.data.splitter import Fold
from automl_agent.ml.metrics import NAMES, shown
from automl_agent.ml.models import display_name
from automl_agent.ml.pipeline import Recipe
from automl_agent.ml.trainer import ModelResult, train_one
from automl_agent.schemas import PipelinePlan, ProblemType

TOP_MODELS = 2
DEFAULT_TRIALS = 30

optuna.logging.set_verbosity(optuna.logging.WARNING)


class TuningError(ValueError):
    """Nothing can be tuned: no real model finished in the comparison."""


class Trial(BaseModel):
    """One setting of one model, scored on the saved folds. Higher is better."""

    number: int  # 1 = the default setting
    params: dict  # {} means: the default setting
    status: Literal["ok", "failed"]
    fold_scores: list[float] = []
    mean: float | None = None
    std: float | None = None
    train_mean: float | None = None
    seconds: float = 0.0
    error: str = ""


class ModelTuning(BaseModel):
    model: str
    trials: list[Trial]
    stopped_by: str  # why tuning ended: the trial limit or the time limit

    def best(self) -> Trial:
        """The best finished trial. Ties go to the earlier trial (the default first)."""
        finished = [t for t in self.trials if t.status == "ok"]
        return max(finished, key=lambda t: (t.mean, -t.number))


class Winner(BaseModel):
    model: str
    params: dict
    trial: int
    fold_scores: list[float]
    mean: float
    std: float
    seconds: float
    runner_up: str | None
    practically_equal: bool
    reason: str


# ---------- which models, and their search spaces ----------


def top_models(results: list[ModelResult], n: int = TOP_MODELS) -> list[ModelResult]:
    """The n best finished models by mean CV score. The dummy baseline is never tuned."""
    finished = [r for r in results if r.status == "ok" and r.model != "dummy"]
    if not finished:
        raise TuningError("No real model finished in the comparison, so nothing can be tuned.")
    return sorted(finished, key=lambda r: -r.mean)[:n]


def suggest(trial: optuna.Trial, name: str, problem_type: ProblemType) -> dict:
    """The settings Optuna may try. Small, standard ranges that contain the defaults."""
    if name == "linear":  # alpha: how strongly large weights are held back
        return {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 4, 8, 12, 20]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 1.0]),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        }
    raise ValueError(f"no search space for model '{name}'")


# ---------- tuning ----------


class _TrialFailed(Exception):
    """A setting failed. Optuna records the trial as failed and goes on."""


def tune_models(
    results: list[ModelResult],
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    recipe: Recipe,
    plan: PipelinePlan,
    *,
    problem_type: ProblemType,
    metric: str,
    seed: int,
    n_classes: int,
    n_trials: int,
    deadline: float,
) -> list[ModelTuning]:
    """Tune the best 2 models. `deadline` is a time.monotonic() value.

    The first model may use half of the time left, the second model the rest.
    Optuna checks the time only between trials, so a trial can end a little late.
    """
    chosen = top_models(results)
    tunings = []
    for position, default in enumerate(chosen):
        left = deadline - time.monotonic()
        budget = max(left / (len(chosen) - position), 0.0)
        setting = (problem_type, metric, seed, n_classes, n_trials, budget)
        tunings.append(_tune_one(default, X, y, folds, recipe, plan, *setting))
    return tunings


def _tune_one(
    default: ModelResult,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Fold],
    recipe: Recipe,
    plan: PipelinePlan,
    problem_type: ProblemType,
    metric: str,
    seed: int,
    n_classes: int,
    n_trials: int,
    budget: float,
) -> ModelTuning:
    name = default.model
    trials = [_trial_from_result(1, {}, default)]  # trial 1: the default setting

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, name, problem_type)
        result = train_one(
            name, X, y, folds, recipe, plan, problem_type, metric, seed, n_classes, params
        )
        trials.append(_trial_from_result(len(trials) + 1, params, result))
        if result.status != "ok":
            raise _TrialFailed(result.error)
        return result.mean

    if n_trials > 1 and budget > 0:
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=n_trials - 1, timeout=budget, catch=(_TrialFailed,))
    if len(trials) >= n_trials:
        stopped_by = f"the limit of {n_trials} trials"
    else:
        stopped_by = "the time limit"
    return ModelTuning(model=name, trials=trials, stopped_by=stopped_by)


def _trial_from_result(number: int, params: dict, result: ModelResult) -> Trial:
    return Trial(
        number=number,
        params=params,
        status="ok" if result.status == "ok" else "failed",
        fold_scores=result.fold_scores,
        mean=result.mean,
        std=result.std,
        train_mean=result.train_mean,
        seconds=result.seconds,
        error=result.error,
    )


# ---------- the winner ----------


def choose_winner(tunings: list[ModelTuning], metric: str, problem_type: ProblemType) -> Winner:
    """The best CV score wins, unless the top two are practically equal (section 6.4):
    then the faster one wins. The reason is written in plain words."""
    best = sorted(((t.model, t.best()) for t in tunings), key=lambda pair: -pair[1].mean)
    top_name, top = best[0]
    if len(best) == 1:
        reason = f"{display_name(top_name, problem_type)} was the only model that could be tuned."
        return _winner(top_name, top, None, False, reason)

    second_name, second = best[1]
    name = NAMES[metric]
    show = {n: display_name(n, problem_type) for n in (top_name, second_name)}
    a, b = _value(metric, top.mean), _value(metric, second.mean)
    if is_better(top.fold_scores, second.fold_scores):
        reason = (
            f"{show[top_name]} had the best CV {name} ({a}, against {b} for "
            f"{show[second_name]}). The difference is larger than the normal ups and downs "
            f"between folds, so {show[top_name]} is really better."
        )
        return _winner(top_name, top, second_name, False, reason)

    faster_name, faster = min(((top_name, top), (second_name, second)), key=lambda p: p[1].seconds)
    slower_name, slower = (second_name, second) if faster is top else (top_name, top)
    reason = (
        f"{show[top_name]} and {show[second_name]} scored practically the same in CV "
        f"({name} {a} and {b}). The difference is smaller than the normal ups and downs "
        f"between folds (the rule in section 6.4), so it may be luck. {show[faster_name]} was "
        f"chosen because it is faster: {faster.seconds:.1f} seconds for all CV folds, against "
        f"{slower.seconds:.1f} for {show[slower_name]}."
    )
    return _winner(faster_name, faster, slower_name, True, reason)


def _value(metric: str, score: float) -> str:
    return f"{shown(metric, score):.4f}"


def _winner(name: str, trial: Trial, runner_up: str | None, equal: bool, reason: str) -> Winner:
    return Winner(
        model=name,
        params=trial.params,
        trial=trial.number,
        fold_scores=trial.fold_scores,
        mean=trial.mean,
        std=float(np.std(trial.fold_scores)),
        seconds=trial.seconds,
        runner_up=runner_up,
        practically_equal=equal,
        reason=reason,
    )
