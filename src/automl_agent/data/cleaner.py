"""Apply a CleaningPlan, and build the default plan that needs no LLM.

Cleaning uses fixed rules only. Anything that learns from the data, such as filling
missing values with a median, belongs in the model pipeline (Phase 3).
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from automl_agent.data.formats import is_person_age, parse_date_series, parse_number_series
from automl_agent.data.profiler import DatasetProfile
from automl_agent.schemas import (
    CleaningPlan,
    CleaningStep,
    MapValues,
    ParseDate,
    ParseNumber,
    SetMissingOutsideRange,
    TreatAsMissing,
)

Mode = Literal["train", "predict"]

# An impossible-value rule that would change more than this share of a column is
# not applied: the column probably uses a different unit (for example months).
MAX_SHARE_OUTSIDE_RANGE = 0.05
AGE_RANGE = (0.0, 120.0)


class CleaningError(ValueError):
    """The data does not fit the cleaning plan."""


class LogEntry(BaseModel):
    action: str
    column: str | None = None
    cells_changed: int = 0  # real value changes, including cells that became missing
    cells_converted: int = 0  # same value, new type: text "29.85" became the number 29.85
    became_missing: int = 0
    rows_removed: int = 0
    note: str = ""
    warning: str = ""  # shown in the Warnings column of the profile


def column_warnings(log: list[LogEntry]) -> dict[str, list[str]]:
    """Warnings from cleaning, by column, for the profile's Warnings column."""
    found: dict[str, list[str]] = {}
    for entry in log:
        if entry.warning and entry.column:
            found.setdefault(entry.column, []).append(entry.warning)
    return found


@dataclass
class CleaningResult:
    data: pd.DataFrame
    log: list[LogEntry]
    plan: CleaningPlan  # the plan that was really applied: save this with the model


def default_cleaning_plan(profile: DatasetProfile) -> CleaningPlan:
    """Simple rules that work without any LLM. Every decision is stored in the plan."""
    steps: list[CleaningStep] = []
    for col in profile.columns:
        if col.label_mapping:
            steps.append(
                MapValues(
                    action="map_values",
                    column=col.name,
                    mapping=col.label_mapping,
                    reason="merge spellings of the same label",
                )
            )
    for col in profile.columns:
        if col.kind == "number" and col.number_format is not None:
            steps.append(
                ParseNumber(
                    action="parse_number",
                    column=col.name,
                    number_format=col.number_format,
                    reason="numbers are stored as text",
                )
            )
        elif col.kind == "date" and col.date_formats:
            steps.append(
                ParseDate(
                    action="parse_date",
                    column=col.name,
                    formats=col.date_formats,
                    reason="dates are stored as text",
                )
            )
    for col in profile.columns:
        if col.kind == "number" and is_person_age(col.name):
            steps.append(
                SetMissingOutsideRange(
                    action="set_missing_outside_range",
                    column=col.name,
                    minimum=AGE_RANGE[0],
                    maximum=AGE_RANGE[1],
                    reason="a person's age must be between 0 and 120",
                )
            )
    return CleaningPlan(missing_values=profile.missing_values, steps=steps)


def clean(
    df: pd.DataFrame, plan: CleaningPlan, *, mode: Mode, target: str | None = None
) -> CleaningResult:
    """Clean a table of text values with a plan.

    mode="train" may remove rows (duplicates and rows without a target) and skips an
    unsafe impossible-value rule. mode="predict" never removes a row and applies the
    saved plan exactly, because the user expects one prediction per row.
    """
    data = df.copy()
    log: list[LogEntry] = []
    _check_columns(data, plan, mode, target)

    for column in data.columns:
        if _is_text(data[column]):
            data[column] = _prepare_text(data[column], str(column), plan, log)

    applied: list[CleaningStep] = []
    for step in plan.steps:
        if step.column not in data.columns:  # the target, absent from new data
            applied.append(step)
            continue
        if _apply_step(data, step, mode, log):
            applied.append(step)

    if mode == "train":
        data = _remove_rows(data, target, log)
    return CleaningResult(data=data, log=log, plan=plan.model_copy(update={"steps": applied}))


def _check_columns(data: pd.DataFrame, plan: CleaningPlan, mode: Mode, target: str | None):
    missing = sorted({s.column for s in plan.steps} - set(data.columns))
    if mode == "predict" and target in missing:
        missing.remove(target)
    if missing:
        raise CleaningError(f"These columns are missing from the data: {', '.join(missing)}")


def _is_text(series: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(series.dtype)


def _prepare_text(
    series: pd.Series, column: str, plan: CleaningPlan, log: list[LogEntry]
) -> pd.Series:
    if plan.strip_whitespace:
        stripped = series.str.strip()
        changed = _count_changed(series, stripped)
        if changed:
            log.append(LogEntry(action="strip_whitespace", column=column, cells_changed=changed))
        series = stripped
    markers = series.isin(plan.missing_values) | (series.str.strip() == "")
    count = int(markers.fillna(False).sum())
    if count:
        log.append(
            LogEntry(
                action="treat_as_missing",
                column=column,
                cells_changed=count,
                became_missing=count,
                note="empty cells and missing-value markers",
            )
        )
    return series.mask(markers.fillna(False).astype(bool))


def _apply_step(data: pd.DataFrame, step: CleaningStep, mode: Mode, log: list[LogEntry]) -> bool:
    """Apply one step to `data` in place. Return False if the step was skipped."""
    column = step.column
    before = data[column]
    present = int(before.notna().sum())

    if isinstance(step, ParseNumber | ParseDate):
        if not _is_text(before):
            log.append(LogEntry(action=step.action, column=column, note="already converted"))
            return True
        if isinstance(step, ParseNumber):
            after = parse_number_series(before, step.number_format)
        else:
            after = parse_date_series(before, step.formats)
        lost = before.notna() & after.isna()
        note = ""
        if lost.any():
            examples = ", ".join(f"'{v}'" for v in pd.unique(before[lost])[:3])
            note = f"could not be read: {examples}"
        data[column] = after
        log.append(
            LogEntry(
                action=step.action,
                column=column,
                cells_changed=int(lost.sum()),
                cells_converted=present - int(lost.sum()),
                became_missing=int(lost.sum()),
                note=note,
            )
        )
        return True

    if isinstance(step, SetMissingOutsideRange):
        if not pd.api.types.is_numeric_dtype(before):
            raise CleaningError(f"'{column}' must be converted to numbers before a range check")
        low = before < step.minimum if step.minimum is not None else False
        high = before > step.maximum if step.maximum is not None else False
        outside = (low | high) & before.notna()
        count = int(outside.sum())
        share = count / present if present else 0.0
        if mode == "train" and share > MAX_SHARE_OUTSIDE_RANGE:
            log.append(
                LogEntry(
                    action="skipped",
                    column=column,
                    note=(
                        f"{step.action} not applied: it would change {share:.0%} of values "
                        "(more than 5%), so the unit may be different"
                    ),
                    warning=_range_warning(before[outside], step.minimum, step.maximum),
                )
            )
            return False
        data[column] = before.mask(outside)
        log.append(
            LogEntry(
                action=step.action,
                column=column,
                cells_changed=count,
                became_missing=count,
                note=step.reason,
            )
        )
        return True

    if not _is_text(before):
        raise CleaningError(f"{step.action} on '{column}' needs a text column")
    if isinstance(step, MapValues):
        if step.ignore_case:
            lookup = {m.source.casefold(): m.target for m in step.mapping}
            mapped = before.str.casefold().map(lookup)
        else:
            mapped = before.map({m.source: m.target for m in step.mapping})
        after = mapped.where(mapped.notna(), before).astype(before.dtype)
        changed = _count_changed(before, after)
        data[column] = after
        log.append(LogEntry(action=step.action, column=column, cells_changed=changed))
        return True

    if isinstance(step, TreatAsMissing):
        hits = before.isin(step.values).fillna(False).astype(bool)
        count = int(hits.sum())
        data[column] = before.mask(hits)
        log.append(
            LogEntry(action=step.action, column=column, cells_changed=count, became_missing=count)
        )
        return True
    raise CleaningError(f"unknown step {step.action}")  # pragma: no cover


def _range_warning(outside: pd.Series, minimum: float | None, maximum: float | None) -> str:
    """For example: "1 value is outside 0 to 120 (highest: 250): not changed, ..."."""
    if minimum is not None and maximum is not None:
        where = f"outside {minimum:g} to {maximum:g}"
    elif maximum is not None:
        where = f"above {maximum:g}"
    else:
        where = f"below {minimum:g}"
    if maximum is not None and (outside > maximum).any():
        extreme = f"highest: {outside.max():g}"
    else:
        extreme = f"lowest: {outside.min():g}"
    count = len(outside)
    verb = "value is" if count == 1 else "values are"
    return f"{count} {verb} {where} ({extreme}): not changed, please check the unit"


def _count_changed(before: pd.Series, after: pd.Series) -> int:
    """Cells whose value changed. Missing cells never count: in pandas NaN != NaN."""
    return int(((before != after) & before.notna()).sum())


def _remove_rows(data: pd.DataFrame, target: str | None, log: list[LogEntry]) -> pd.DataFrame:
    """Training only: remove rows without a target, then exact duplicate rows."""
    if target is not None and target in data.columns:
        no_target = data[target].isna()
        if no_target.any():
            log.append(
                LogEntry(
                    action="remove_missing_target",
                    rows_removed=int(no_target.sum()),
                    note=f"rows without a value for '{target}'",
                )
            )
            data = data[~no_target]
    duplicated = data.duplicated()
    if duplicated.any():
        log.append(
            LogEntry(
                action="remove_duplicate_rows",
                rows_removed=int(duplicated.sum()),
                note="exact copies of earlier rows",
            )
        )
        data = data[~duplicated]
    return data
