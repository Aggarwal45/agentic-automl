"""Describe every column of a table: its meaning, missing values, statistics and warnings.

The profile is made from the text that the loader returns, before any cleaning.
"""

from typing import Literal

import pandas as pd
from pydantic import BaseModel

from automl_agent.data.formats import (
    ID_WORDS,
    PLAIN_NUMBER,
    detect_date_formats,
    detect_label_mapping,
    detect_number_format,
    name_tokens,
    parse_number_series,
)
from automl_agent.schemas import DEFAULT_MISSING_VALUES, NumberFormat, ValueMapping

Kind = Literal["number", "category", "date", "text", "id", "constant"]

SAMPLE_COUNT = 5
SAMPLE_LENGTH = 60
ID_MIN_UNIQUE_SHARE = 0.95  # "nearly every value is unique"
TEXT_MIN_UNIQUE_SHARE = 0.5
TEXT_MIN_MEAN_LENGTH = 30  # characters
TEXT_MIN_MEAN_WORDS = 3  # for example full names: "Braund, Mr. Owen Harris"
HIGH_MISSING_PCT = 60


class ColumnProfile(BaseModel):
    name: str
    kind: Kind
    missing_pct: float
    n_unique: int
    samples: list[str]
    minimum: float | None = None
    maximum: float | None = None
    median: float | None = None
    skew: float | None = None
    outliers: int | None = None
    warnings: list[str] = []
    # Decisions found here are copied into the default cleaning plan.
    number_format: NumberFormat | None = None
    date_formats: list[str] | None = None
    label_mapping: list[ValueMapping] = []


class DatasetProfile(BaseModel):
    rows: int
    n_columns: int
    encoding: str = ""
    separator: str = ""
    duplicate_rows: int
    missing_values: list[str]
    notes: list[str] = []
    columns: list[ColumnProfile]


def profile_dataframe(
    df: pd.DataFrame,
    *,
    missing_values: list[str] | None = None,
    encoding: str = "",
    separator: str = "",
    notes: list[str] | None = None,
) -> DatasetProfile:
    """Profile every column of a table of text values."""
    missing = list(DEFAULT_MISSING_VALUES if missing_values is None else missing_values)
    return DatasetProfile(
        rows=len(df),
        n_columns=df.shape[1],
        encoding=encoding,
        separator=separator,
        duplicate_rows=int(df.duplicated().sum()),
        missing_values=missing,
        notes=notes or [],
        columns=[
            profile_column(df[name], str(name), missing, file_separator=separator)
            for name in df.columns
        ],
    )


def profile_column(
    raw: pd.Series, name: str, missing_values: list[str], *, file_separator: str = ""
) -> ColumnProfile:
    text = raw.astype("str")
    stripped = text.str.strip()
    is_missing = stripped.isna() | stripped.isin(missing_values) | (stripped == "")
    values = stripped[~is_missing]
    warnings = _missing_warnings(text, stripped, is_missing)
    # Real markers: "?", "NA" and similar, or cells with only spaces. Normal empty
    # cells are not markers: pandas would still read such a column as numbers.
    has_markers = bool((is_missing & text.notna() & (text != "")).any())
    missing_pct = round(100 * float(is_missing.mean()), 1) if len(raw) else 0.0
    if missing_pct > HIGH_MISSING_PCT:
        warnings.append(f"{missing_pct}% of values are missing")

    found: dict = {
        "name": name,
        "kind": "constant",
        "missing_pct": missing_pct,
        "n_unique": int(values.nunique()),
        "samples": [_short(v) for v in pd.unique(values)[:SAMPLE_COUNT]],
        "warnings": warnings,
    }
    if found["n_unique"] <= 1:
        return ColumnProfile(**found)

    date_formats, date_warnings = detect_date_formats(values)
    warnings += date_warnings
    if date_formats:
        return ColumnProfile(**{**found, "kind": "date", "date_formats": date_formats})

    number_format, number_warnings = detect_number_format(values, file_separator=file_separator)
    warnings += number_warnings
    unique_share = found["n_unique"] / len(values)
    if _looks_like_id(name, values, number_format, unique_share):
        return ColumnProfile(**{**found, "kind": "id"})
    if number_format is not None:
        return _number_profile(found, values, number_format, has_markers)
    if _looks_like_text(values, unique_share):
        return ColumnProfile(**{**found, "kind": "text"})

    mapping, label_warnings = detect_label_mapping(values)
    if mapping:
        warnings.append("similar labels will be merged: " + _mapping_examples(values, mapping))
    warnings += label_warnings
    return ColumnProfile(**{**found, "kind": "category", "label_mapping": mapping})


def _missing_warnings(text: pd.Series, stripped: pd.Series, is_missing: pd.Series) -> list[str]:
    warnings = []
    spaces_only = int(((text != "") & (stripped == "")).sum())
    if spaces_only:
        warnings.append(f"{spaces_only} cells contain only spaces: treated as missing")
    placeholders = stripped[is_missing & stripped.notna() & (stripped != "")].value_counts()
    if len(placeholders):
        listed = ", ".join(f"'{value}' ({count})" for value, count in placeholders.items())
        warnings.append(f"placeholder values treated as missing: {listed}")
    return warnings


def _number_profile(
    found: dict, values: pd.Series, number_format: NumberFormat, has_markers: bool
) -> ColumnProfile:
    numbers = parse_number_series(values, number_format).dropna()
    not_plain = values[~values.str.fullmatch(PLAIN_NUMBER).to_numpy(dtype=bool)]
    if len(not_plain):
        found["warnings"].append(
            f"numbers stored as text (for example '{not_plain.iloc[0]}'): will be converted"
        )
    elif has_markers:
        found["warnings"].append("numbers stored as text because of missing-value markers")
    skew = numbers.skew() if len(numbers) >= 3 else None
    return ColumnProfile(
        **{
            **found,
            "kind": "number",
            "number_format": number_format,
            "minimum": float(numbers.min()),
            "maximum": float(numbers.max()),
            "median": float(numbers.median()),
            "skew": None if skew is None or pd.isna(skew) else round(float(skew), 2),
            "outliers": iqr_outliers(numbers),
        }
    )


def iqr_outliers(numbers: pd.Series) -> int:
    """Values more than 1.5 times the middle spread (IQR) below Q1 or above Q3."""
    numbers = numbers.dropna()
    if numbers.empty:
        return 0
    q1, q3 = numbers.quantile([0.25, 0.75])
    spread = q3 - q1
    if spread <= 0:
        return 0
    return int(((numbers < q1 - 1.5 * spread) | (numbers > q3 + 1.5 * spread)).sum())


def _looks_like_id(
    name: str, values: pd.Series, number_format: NumberFormat | None, unique_share: float
) -> bool:
    """Nearly every value is unique AND the name or the values look like an ID."""
    if unique_share < ID_MIN_UNIQUE_SHARE:
        return False
    if set(name_tokens(name)) & ID_WORDS:
        return True
    if number_format is not None:
        # A row counter such as 1, 2, 3, ... A unique price is not an ID.
        steps = parse_number_series(values, number_format).dropna().diff().dropna()
        return len(steps) > 0 and bool((steps == 1).all())
    lengths = values.str.len()
    return bool(
        lengths.nunique() == 1
        and lengths.iloc[0] >= 4
        and values.str.fullmatch(r"[A-Za-z0-9_-]+").all()
        and values.str.contains(r"[0-9]").all()
    )


def _looks_like_text(values: pd.Series, unique_share: float) -> bool:
    """Mostly unique values that are long, or have 3 or more words, such as full names."""
    if unique_share < TEXT_MIN_UNIQUE_SHARE:
        return False
    long_enough = values.str.len().mean() >= TEXT_MIN_MEAN_LENGTH
    many_words = values.str.split().str.len().mean() >= TEXT_MIN_MEAN_WORDS
    return bool(long_enough or many_words)


def _mapping_examples(values: pd.Series, mapping: list[ValueMapping]) -> str:
    targets = {m.source: m.target for m in mapping}
    changes = [
        f"'{value}' -> '{targets[value.casefold()]}'"
        for value in pd.unique(values)
        if value.casefold() in targets and targets[value.casefold()] != value
    ]
    return ", ".join(changes[:5])


def _short(value: str) -> str:
    return value if len(value) <= SAMPLE_LENGTH else value[: SAMPLE_LENGTH - 3] + "..."
