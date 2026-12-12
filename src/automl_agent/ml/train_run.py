"""Phase 3 from start to end, in the safe order:

Phase 2 (load, clean, split, lock the test set, leakage checks) -> read the saved
training rows and folds -> decide which columns may be used -> number the target
classes -> check the plan -> train every model on the saved folds -> save results.

The test set is never opened here: this module does not import ml/evaluator.py.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from automl_agent.agent.validator import (
    check_plan_against_data,
    check_plan_against_rows,
    validate_plan,
)
from automl_agent.data.explore import ExploreResult, explore_file
from automl_agent.data.splitter import Fold, load_folds, load_train
from automl_agent.ml.budget import TimeBudget
from automl_agent.ml.metrics import NAMES, MetricError, check_metric, default_metric
from automl_agent.ml.models import ALL_MODELS
from automl_agent.ml.pipeline import PipelineError, Recipe, column_kind, resolve_columns
from automl_agent.ml.target import PositiveLabelNeeded, TargetError, TargetMapping, encode_target
from automl_agent.ml.trainer import ModelResult, best_finished, end_reserve, train_models
from automl_agent.schemas import CleaningPlan, PipelinePlan, ProblemType, SplitType, TaskSpec

DEFAULT_PLAN = PipelinePlan(
    models=list(ALL_MODELS),
    rationale="Default plan: automatic settings for every column, all models.",
)


Progress = Callable[[str], None]  # gets the name of the stage that starts (section 5)


class TrainError(ValueError):
    """The run cannot train. The message says why and what to do."""


class DecisionsNeeded(TrainError):
    """Training stopped before it started: the user must choose first."""

    def __init__(
        self, run_dir: Path, positive_classes: list[str] | None, leak_columns: dict[str, list[str]]
    ):
        self.run_dir = run_dir
        self.positive_classes = positive_classes  # None: no choice needed
        self.leak_columns = leak_columns  # column -> why it looks suspicious
        super().__init__("Training needs your decision before it can start.")


@dataclass
class PlanContext:
    """What the agent loop (Phase 7) may look at. Training rows only."""

    run_dir: Path
    train: pd.DataFrame  # the training rows; the test set stays locked
    y: pd.Series  # the encoded target of the training rows
    folds: list[Fold]  # the saved folds: every plan is trained on these
    task: TaskSpec
    classes: list[str]  # class names by code; empty for regression
    kinds: dict[str, str]  # column -> number, date, text or category
    profile_kinds: dict[str, str]  # column meanings from the profile (id, date, ...)
    forbidden: dict[str, str]  # column -> why a model must never use it
    kept: list[str]  # leak suspects the user chose to keep
    seed: int
    budget: TimeBudget


@dataclass
class PlanResult:
    """One plan trained on the saved folds."""

    plan: PipelinePlan
    recipe: Recipe
    results: list[ModelResult]
    seconds: float

    def best(self) -> ModelResult | None:
        """The model with the best mean CV score, without the dummy baseline."""
        found = best_finished(self.results, 1)
        return found[0] if found else None


PlanTrainer = Callable[[PipelinePlan], PlanResult]
# Phase 7: gets round 0 and a way to train other plans; returns the best round.
Improver = Callable[[PlanContext, PlanResult, PlanTrainer], PlanResult]


@dataclass
class TrainResult:
    run_dir: Path
    explore: ExploreResult
    task: TaskSpec
    plan: PipelinePlan
    mapping: TargetMapping
    recipe: Recipe
    results: list[ModelResult]
    n_folds: int
    kept: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)


def load_plan(path: str | Path) -> PipelinePlan:
    """Read a plan file. A wrong shape gives one clear line per problem."""
    return _load_json(path, PipelinePlan, "plan")


def load_cleaning_plan(path: str | Path) -> CleaningPlan:
    """Read a cleaning plan file, for example cleaning_plan.json of an earlier run."""
    return _load_json(path, CleaningPlan, "cleaning plan")


def _load_json(path: str | Path, model, what: str):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise TrainError(f"The {what} file cannot be read: {error}") from None
    try:
        return model.model_validate_json(text)
    except ValidationError as error:
        lines = [
            f"{'.'.join(str(p) for p in e['loc']) or 'plan'}: {e['msg']}" for e in error.errors()
        ]
        raise TrainError(f"The {what} file is not valid:\n- " + "\n- ".join(lines)) from None


def train_file(
    path: str | Path,
    target: str,
    *,
    seed: int,
    max_mb: float,
    max_rows: int,
    time_limit_seconds: float,
    plan: PipelinePlan | None = None,
    problem_type: ProblemType | None = None,
    split: SplitType | None = None,
    split_column: str | None = None,
    metric: str | None = None,
    positive_label: str | None = None,
    keep: list[str] | tuple[str, ...] = (),
    drop: list[str] | tuple[str, ...] = (),
    auto_drop_asked: bool = False,
    auto_drop_by: str = "benchmark",
    artifacts_dir: str | Path = "artifacts",
    budget: TimeBudget | None = None,
    cleaning_plan: CleaningPlan | None = None,
    improve: Improver | None = None,
    run_id: str | None = None,
    task_reason: str = "Set by the user on the command line.",
    task_confidence: float = 1.0,
    on_stage: Progress | None = None,
) -> TrainResult:
    """Run Phase 2 and Phase 3 on one CSV file. Saves everything in a new run folder.

    auto_drop_asked: for automatic benchmarks only. Every column the leakage checks
    marked "ask" is dropped without asking, and this is logged in leak_decisions.json.
    auto_drop_by: who asked for that ("benchmark", or "auto_confirm" for an API run).
    budget: the time of a whole run (ml/run.py). Its clock starts after loading,
    cleaning and the split, like AutoGluon's limit.
    improve (Phase 7): the agent loop. It gets the first plan's results (round 0) and
    may train other plans on the same folds. It returns the best one, which is saved.
    on_stage(name) (Phase 9): called when a stage of section 5 starts, for the live log.
    """
    budget = budget or TimeBudget(time_limit_seconds)
    both = sorted(set(keep) & set(drop))
    if both:
        raise TrainError(f"A column cannot be kept and dropped: {', '.join(both)}")

    explored = explore_file(
        path,
        target,
        seed=seed,
        max_mb=max_mb,
        max_rows=max_rows,
        problem_type=problem_type,
        split=split,
        split_column=split_column,
        artifacts_dir=artifacts_dir,
        after_split=budget.restart,
        cleaning_plan=cleaning_plan,
        run_id=run_id,
        on_stage=on_stage,
    )
    run_dir, config = explored.run_dir, explored.config
    # Read back exactly what Phase 2 saved: the training rows and the folds.
    train, folds = load_train(run_dir), load_folds(run_dir)

    profile_kinds = {c.name: c.kind for c in explored.profile.columns}
    forbidden, asked = never_use(explored, profile_kinds, target)
    _check_decisions(asked, keep, drop)
    if auto_drop_asked:
        drop = sorted(set(drop) | (set(asked) - set(keep)))
    y, mapping, positive_classes = _encode(train[target], config.problem_type, positive_label)
    undecided = {c: why for c, why in asked.items() if c not in keep and c not in drop}
    if undecided or positive_classes:
        raise DecisionsNeeded(run_dir, positive_classes, undecided)
    who = f"dropped automatically ({auto_drop_by})" if auto_drop_asked else "you chose to drop it"
    for column in drop:
        forbidden[column] = f"{who} ({'; '.join(asked[column])})"

    metric = metric or default_metric(config.problem_type, y)
    try:
        check_metric(metric, config.problem_type, train[target])
    except MetricError as error:
        raise TrainError(str(error)) from None
    task = TaskSpec(
        supported=True,
        problem_type=config.problem_type,
        target=target,
        positive_label=mapping.positive_label,
        metric=metric,
        split=config.split,
        split_column=config.split_column,
        confidence=task_confidence,
        reason=task_reason,
    )
    kinds = {c: column_kind(train[c], profile_kinds.get(c)) for c in train.columns if c != target}

    def train_plan(plan: PipelinePlan) -> PlanResult:
        """Check one plan, then train all its models on the saved folds."""
        _check_plan(plan, task, train, kinds, forbidden)
        try:
            recipe = resolve_columns(plan, train, target, profile_kinds, forbidden)
        except PipelineError as error:
            raise TrainError(str(error)) from None
        started = budget.now()
        results = train_models(
            train,
            y,
            folds,
            recipe,
            plan,
            problem_type=config.problem_type,
            metric=metric,
            seed=seed,
            started=budget.started,
            time_limit_seconds=time_limit_seconds,
            n_classes=len(mapping.classes),
            budget=budget,
        )
        return PlanResult(plan, recipe, results, budget.now() - started)

    if on_stage is not None:
        on_stage("training")
    chosen = train_plan(plan or DEFAULT_PLAN)
    if improve is not None:
        context = PlanContext(
            run_dir,
            train,
            y,
            folds,
            task,
            list(mapping.classes),
            kinds,
            profile_kinds,
            dict(forbidden),
            sorted(keep),
            seed,
            budget,
        )
        chosen = improve(context, chosen, train_plan)
        # Keep time for the end of the run as the best plan needs it, not the last one.
        seconds = [r.seconds for r in best_finished(chosen.results)]
        budget.reserve = end_reserve(seconds, budget, folds)
    result = TrainResult(
        run_dir=run_dir,
        explore=explored,
        task=task,
        plan=chosen.plan,
        mapping=mapping,
        recipe=chosen.recipe,
        results=chosen.results,
        n_folds=len(folds),
        kept=sorted(keep),
        dropped=sorted(drop),
    )
    decided_by = "user"
    if auto_drop_asked:
        decided_by = f"{auto_drop_by}: ask columns dropped automatically"
    _save(result, asked, seed, time_limit_seconds, decided_by)
    return result


def never_use(
    explored: ExploreResult, kinds: dict[str, str], target: str
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Columns a model must never see (with the reason), and the leak columns to ask about."""
    forbidden: dict[str, str] = {}
    for column, kind in kinds.items():
        if kind == "id" and column != target:
            forbidden[column] = "ID column"
    for column in explored.split.not_features:
        forbidden[column] = "the group column of the split"
    for finding in explored.leakage.findings:
        if finding.action == "drop" and finding.column not in forbidden:
            forbidden[finding.column] = f"leak: {finding.detail}"
    asked: dict[str, list[str]] = {}
    for finding in explored.leakage.findings:
        if finding.action == "ask" and finding.column not in forbidden:
            asked.setdefault(finding.column, []).append(finding.detail)
    return forbidden, asked


def _check_decisions(asked: dict[str, list[str]], keep, drop) -> None:
    unknown = [c for c in [*keep, *drop] if c not in asked]
    if unknown:
        need = ", ".join(asked) or "none"
        raise TrainError(
            f"--keep and --drop are only for columns marked 'ask' by the leakage checks. "
            f"Not one of them: {', '.join(unknown)}. Columns that need a decision: {need}."
        )


def _encode(y: pd.Series, problem_type: ProblemType, positive_label: str | None):
    """Return codes, mapping and None, or (None, None, classes) if the user must choose."""
    try:
        codes, mapping = encode_target(y, problem_type, positive_label)
    except PositiveLabelNeeded as error:
        return None, None, error.classes
    except TargetError as error:
        raise TrainError(str(error)) from None
    return codes, mapping, None


def plan_problems(
    plan: PipelinePlan,
    task: TaskSpec,
    train: pd.DataFrame,
    kinds: dict[str, str],
    forbidden: dict[str, str],
) -> list[str]:
    """Every problem of a plan for these training rows. Empty: the plan can be trained."""
    errors = validate_plan(plan, task, set(map(str, train.columns)))
    errors += check_plan_against_data(plan, kinds, forbidden)
    errors += check_plan_against_rows(plan, train, task.target)
    regression = task.problem_type == "regression"  # classification: validate_plan says why
    if plan.target_transform == "log1p" and regression and (train[task.target] < 0).any():
        errors.append("target_transform: log1p needs a target without negative values")
    return errors


def _check_plan(
    plan: PipelinePlan,
    task: TaskSpec,
    train: pd.DataFrame,
    kinds: dict[str, str],
    forbidden: dict[str, str],
) -> None:
    errors = plan_problems(plan, task, train, kinds, forbidden)
    if errors:
        raise TrainError("The plan has problems:\n- " + "\n- ".join(errors))


def _save(
    result: TrainResult, asked: dict[str, list[str]], seed: int, limit: float, decided_by: str
) -> None:
    run_dir = result.run_dir
    files = {
        "task.json": result.task.model_dump_json(indent=2),
        "pipeline_plan.json": result.plan.model_dump_json(indent=2),
        "target_mapping.json": result.mapping.model_dump_json(indent=2),
        "leak_decisions.json": json.dumps(
            {"asked": asked, "keep": result.kept, "drop": result.dropped, "decided_by": decided_by},
            indent=2,
        ),
    }
    for name, text in files.items():
        (run_dir / name).write_text(text, encoding="utf-8")
    training = {
        "metric": result.task.metric,
        "metric_name": NAMES[result.task.metric],
        "note": "Scores are higher-is-better: error metrics are stored as negative numbers.",
        "seed": seed,
        "n_folds": result.n_folds,
        "fold_kind": result.explore.split.fold_kind,
        "time_limit_seconds": limit,
        "recipe": result.recipe.model_dump(),
        "models": [r.model_dump() for r in result.results],
    }
    (run_dir / "training").mkdir(exist_ok=True)
    (run_dir / "training" / "results.json").write_text(
        json.dumps(training, indent=2), encoding="utf-8"
    )
