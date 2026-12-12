"""Phase 2 from start to end, in the safe order:

load -> profile -> clean -> split -> lock the test set -> leakage checks and EDA
on the training rows only. The test set is never opened here.
"""

import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from automl_agent.data.cleaner import CleaningResult, LogEntry, clean, default_cleaning_plan
from automl_agent.data.eda import EdaSummary, run_eda
from automl_agent.data.leakage import LeakageReport, check_leakage
from automl_agent.data.loader import LoadedCsv, load_csv
from automl_agent.data.profiler import DatasetProfile, profile_dataframe
from automl_agent.data.splitter import SplitInfo, default_split, save_split
from automl_agent.schemas import CleaningPlan, ProblemType, SplitConfig, SplitType

MAX_CLASSES_FOR_NUMBERS = 10  # a numeric target with at most 10 whole values: classes


class ExploreError(ValueError):
    """The request does not fit the data. The message says why."""


@dataclass
class ExploreResult:
    run_dir: Path
    config: SplitConfig
    problem_type_guessed: bool
    rows_loaded: int
    rows_cleaned: int
    profile: DatasetProfile  # column meanings; made from all rows before the split
    cleaning_log: list[LogEntry]
    split: SplitInfo
    leakage: LeakageReport
    eda: EdaSummary
    warnings: list[str]


def explore_file(
    path: str | Path,
    target: str,
    *,
    seed: int,
    max_mb: float,
    max_rows: int,
    problem_type: ProblemType | None = None,
    split: SplitType | None = None,
    split_column: str | None = None,
    predict_file: str | Path | None = None,
    artifacts_dir: str | Path = "artifacts",
    after_split: Callable[[], None] | None = None,
    cleaning_plan: CleaningPlan | None = None,
    run_id: str | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> ExploreResult:
    """Run Phase 2 on one CSV file and save everything in a new run folder.

    after_split is called right after the split is saved (a run's clock starts there).
    cleaning_plan: the plan to apply (Phase 6: from the LLM). Default: the rule-based plan.
    run_id: the run folder name, when it was chosen earlier (Phase 6 logs LLM calls with it).
    on_stage(name) (Phase 9): called when the splitting and exploring stages start.
    """
    loaded, profile, cleaned = load_and_clean(
        path, target, max_mb=max_mb, max_rows=max_rows, cleaning_plan=cleaning_plan
    )
    data = cleaned.data
    warnings = _duplicates_without_ids(data, profile, target)

    guessed = problem_type is None
    problem_type = problem_type or guess_problem_type(data[target])
    config = _split_config(target, problem_type, split, split_column, seed)

    run_dir = Path(artifacts_dir) / "runs" / (run_id or new_run_id())
    if on_stage is not None:
        on_stage("splitting")
    result = save_split(run_dir, data, config)
    (run_dir / "cleaning_plan.json").write_text(
        cleaned.plan.model_dump_json(indent=2), encoding="utf-8"
    )
    (run_dir / "profile.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    if after_split is not None:
        after_split()
    if on_stage is not None:
        on_stage("exploring")

    predict_columns = None
    if predict_file is not None:
        predict_columns = [
            str(c) for c in load_csv(predict_file, max_mb=max_mb, max_rows=max_rows).data.columns
        ]
    leakage = check_leakage(
        result.train,
        target,
        problem_type,
        result.folds,
        seed=seed,
        not_features=result.info.not_features,
        predict_columns=predict_columns,
    )
    (run_dir / "leakage.json").write_text(leakage.model_dump_json(indent=2), encoding="utf-8")
    eda = run_eda(
        result.train,
        target,
        problem_type,
        run_dir / "eda",
        column_scores=leakage.single_column_scores,
        not_features=result.info.not_features,
    )
    return ExploreResult(
        run_dir=run_dir,
        config=config,
        problem_type_guessed=guessed,
        rows_loaded=len(loaded.data),
        rows_cleaned=len(data),
        profile=profile,
        cleaning_log=cleaned.log,
        split=result.info,
        leakage=leakage,
        eda=eda,
        warnings=warnings + result.info.warnings + eda.warnings,
    )


def load_and_clean(
    path: str | Path,
    target: str,
    *,
    max_mb: float,
    max_rows: int,
    cleaning_plan: CleaningPlan | None = None,
) -> tuple[LoadedCsv, DatasetProfile, CleaningResult]:
    """Load, profile (all rows) and clean. Learns nothing for a model.

    Without cleaning_plan the rule-based default plan is used. The benchmark calls this
    without one, so every tool gets exactly the same cleaned rows.
    """
    loaded = load_csv(path, max_mb=max_mb, max_rows=max_rows)
    if target not in loaded.data.columns:
        columns = ", ".join(map(str, loaded.data.columns[:30]))
        raise ExploreError(f"The target '{target}' is not a column. Columns: {columns}")
    profile = profile_dataframe(
        loaded.data, encoding=loaded.encoding, separator=loaded.separator, notes=loaded.notes
    )
    plan = cleaning_plan or default_cleaning_plan(profile)
    cleaned = clean(loaded.data, plan, mode="train", target=target)
    return loaded, profile, cleaned


def new_run_id() -> str:
    """Date and time, plus a random part that cannot be guessed: 20261210-153000-a1b2c3."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def guess_problem_type(y: pd.Series) -> ProblemType:
    """2 values: binary. Text, or up to 10 whole numbers: multiclass. Else regression."""
    n_values = y.nunique()
    if n_values == 2:
        return "binary"
    is_number = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    if not is_number:
        return "multiclass"
    whole = bool((y.dropna() % 1 == 0).all())
    return "multiclass" if whole and n_values <= MAX_CLASSES_FOR_NUMBERS else "regression"


def _split_config(
    target: str,
    problem_type: ProblemType,
    split: SplitType | None,
    split_column: str | None,
    seed: int,
) -> SplitConfig:
    try:
        return SplitConfig(
            target=target,
            problem_type=problem_type,
            split=split or default_split(problem_type),
            split_column=split_column,
            seed=seed,
        )
    except ValidationError as error:
        message = error.errors()[0]["msg"].removeprefix("Value error, ")
        raise ExploreError(f"Split settings: {message}.") from None


def _duplicates_without_ids(data: pd.DataFrame, profile: DatasetProfile, target: str) -> list[str]:
    """Rows that are equal when ID columns are ignored. Only a warning: they can be real."""
    ids = [c.name for c in profile.columns if c.kind == "id" and c.name != target]
    if not ids:
        return []
    count = int(data.drop(columns=ids).duplicated().sum())
    if not count:
        return []
    return [
        f"{count} rows are equal to an earlier row when the ID columns ({', '.join(ids)}) are "
        "ignored. They were kept, because they can be real (for example two equal orders). "
        "If they are the same record twice, remove them yourself."
    ]
