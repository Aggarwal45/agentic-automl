"""Split cleaned rows into a training part and a locked test part, and make the CV folds once.

The test rows are written to their own file and are not kept in memory. This module
only WRITES that file. The one function that may read it is ml/evaluator.open_test_set.
Row numbers (the DataFrame index) are the rows' positions in the loaded file, so a
row can always be traced back.
"""

import hashlib
import io
import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from automl_agent.schemas import ProblemType, SplitConfig, SplitType

TEST_SHARE = 0.2
GOOD_SHARE = (0.10, 0.30)  # warn outside this test share for group and time splits
MANY_ROWS = 100_000  # above this, 3 folds instead of 5
MIN_GROUPS = 10

LOCKED_DIR = "locked"
TEST_FILE = f"{LOCKED_DIR}/test.parquet"  # only ml/evaluator.py may open it
TRAIN_FILE = "train.parquet"
FOLDS_FILE = "folds.json"
SPLIT_FILE = "split.json"
# The files with rows of the data. The public demo (Phase 11) deletes them when a run has
# ended, without having to know where the test set is.
ROW_FILES = (TRAIN_FILE, TEST_FILE)


class SplitError(ValueError):
    """The data cannot be split safely. The message says why and what to do."""


class Fold(BaseModel):
    """Row numbers of one CV fold."""

    train: list[int]
    valid: list[int]


@dataclass
class RowSplit:
    train: list[int]
    test: list[int]
    warnings: list[str]


@dataclass
class FoldPlan:
    kind: str
    folds: list[Fold]
    warnings: list[str]


class SplitInfo(BaseModel):
    """Saved as split.json. Describes the split; contains no test values."""

    config: SplitConfig
    seed: int
    rows_total: int
    rows_train: int
    rows_test: int
    test_share: float
    test_rows: list[int]
    fold_kind: str
    n_folds: int
    not_features: list[str]  # columns that Phase 3 must not train on
    class_shares: dict[str, dict[str, float]] = {}
    groups: dict[str, int] = {}
    time_range: dict[str, list[str]] = {}
    test_sha256: str
    warnings: list[str]


@dataclass
class SplitResult:
    """What the rest of the program gets: training data, folds and info. No test rows."""

    train: pd.DataFrame
    folds: list[Fold]
    info: SplitInfo


def is_classification(problem_type: ProblemType) -> bool:
    return problem_type != "regression"


def default_split(problem_type: ProblemType) -> SplitType:
    return "stratified" if is_classification(problem_type) else "random"


def n_folds(train_rows: int) -> int:
    return 3 if train_rows > MANY_ROWS else 5


def label(value) -> str:
    """A class value as text: 1.0 becomes "1"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# ---------- the split ----------


def split_rows(data: pd.DataFrame, config: SplitConfig) -> RowSplit:
    """Choose the training and test rows. Raises SplitError with a clear message."""
    _check_target(data, config)
    if config.split_column:
        _check_split_column(data, config)
    if is_classification(config.problem_type):
        check_class_sizes(data[config.target], n_folds(round(len(data) * (1 - TEST_SHARE))))

    if config.split == "time":
        parts = _time_split(data[config.split_column])
    elif config.split == "group":
        parts = _group_split(data, config)
    else:
        parts = _random_split(data, config)

    if config.split in {"group", "time"}:
        share = len(parts.test) / len(data)
        if not GOOD_SHARE[0] <= share <= GOOD_SHARE[1]:
            parts.warnings.append(
                f"The test set has {share:.0%} of the rows ({len(parts.test)} of {len(data)}), "
                f"not about 20%, because a {config.split} split keeps "
                f"{'groups' if config.split == 'group' else 'timestamps'} together."
            )
    if is_classification(config.problem_type):
        _check_classes_in_test(data.loc[parts.test, config.target], data[config.target])
    return parts


def check_class_sizes(y: pd.Series, k: int) -> None:
    """Every class needs enough rows for a 20% test set and k folds. Never delete rows."""
    needed = ceil(k / (1 - TEST_SHARE))
    counts = y.value_counts()
    small = counts[counts < needed]
    if len(small):
        listed = ", ".join(f"'{label(c)}' ({n} rows)" for c, n in small.items())
        raise SplitError(
            f"Some classes are too small for a 20% test set and {k} CV folds: {listed}. "
            f"Each class needs at least {needed} rows. Merge rare classes into a bigger one "
            "(for example 'other') or remove them yourself, then try again."
        )


def _check_target(data: pd.DataFrame, config: SplitConfig) -> None:
    target = config.target
    if target not in data.columns:
        raise SplitError(f"The target column '{target}' does not exist.")
    y = data[target]
    if y.isna().any():
        raise SplitError(f"The target '{target}' has missing values. Clean the data first.")
    n_classes = y.nunique()
    if config.problem_type == "binary" and n_classes != 2:
        raise SplitError(
            f"A binary problem needs exactly 2 classes, but '{target}' has {n_classes}."
        )
    if config.problem_type == "multiclass" and n_classes < 3:
        raise SplitError(f"'{target}' has {n_classes} classes. Use binary for 2 classes.")
    if config.problem_type == "regression" and not _is_number(y):
        raise SplitError(f"Regression needs a numeric target, but '{target}' is not numeric.")


def _check_split_column(data: pd.DataFrame, config: SplitConfig) -> None:
    column = config.split_column
    if column not in data.columns:
        raise SplitError(f"The split column '{column}' does not exist.")
    missing = int(data[column].isna().sum())
    if missing:
        raise SplitError(
            f"The split column '{column}' has {missing} missing values. A {config.split} "
            "split needs a value in every row. Fill or remove those rows yourself."
        )
    values = data[column]
    if config.split == "time" and not (
        _is_number(values) or pd.api.types.is_datetime64_any_dtype(values)
    ):
        raise SplitError(f"A time split needs a date or a number, but '{column}' is text.")


def _is_number(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def _random_split(data: pd.DataFrame, config: SplitConfig) -> RowSplit:
    stratify = data[config.target] if config.split == "stratified" else None
    train, test = train_test_split(
        data.index.to_numpy(),
        test_size=TEST_SHARE,
        shuffle=True,
        random_state=config.seed,
        stratify=stratify,
    )
    return RowSplit(sorted(train.tolist()), sorted(test.tolist()), [])


def _group_split(data: pd.DataFrame, config: SplitConfig) -> RowSplit:
    """Fold 1 of 5 group folds is the test set: about 20%, no group in both parts."""
    groups = data[config.split_column]
    n_groups = groups.nunique()
    if n_groups < MIN_GROUPS:
        raise SplitError(
            f"A group split needs at least {MIN_GROUPS} different groups in "
            f"'{config.split_column}', but there are only {n_groups}."
        )
    splits = round(1 / TEST_SHARE)
    if is_classification(config.problem_type):
        # Keeps groups apart AND keeps the class shares as equal as possible.
        splitter = StratifiedGroupKFold(splits, shuffle=True, random_state=config.seed)
    else:
        splitter = GroupKFold(splits, shuffle=True, random_state=config.seed)
    train_pos, test_pos = next(splitter.split(data, data[config.target], groups))
    ids = data.index.to_numpy()
    return RowSplit(sorted(ids[train_pos].tolist()), sorted(ids[test_pos].tolist()), [])


def _time_split(times: pd.Series) -> RowSplit:
    """The newest rows are the test set. All rows with one timestamp stay together.

    The cut is placed at the timestamp edge that gives a test share closest to 20%.
    """
    rows_per_time = times.value_counts().sort_index()  # oldest first
    if len(rows_per_time) < 2:
        raise SplitError("A time split needs at least 2 different times in the split column.")
    # rows_from[i] = number of rows at or after the i-th time
    rows_from = rows_per_time[::-1].cumsum()[::-1].to_numpy()
    shares = rows_from[1:] / len(times)  # cut before time 1, 2, ...: train never empty
    best = int(np.argmin(np.abs(shares - TEST_SHARE))) + 1
    cut = rows_per_time.index[best]
    is_test = times >= cut
    return RowSplit(
        sorted(times.index[~is_test].tolist()), sorted(times.index[is_test].tolist()), []
    )


def _check_classes_in_test(y_test: pd.Series, y_all: pd.Series) -> None:
    absent = sorted(set(y_all) - set(y_test), key=str)
    if absent:
        listed = ", ".join(f"'{label(c)}'" for c in absent)
        raise SplitError(
            f"The test set has no rows of class {listed}. Merge rare classes or use another split."
        )


# ---------- the folds ----------


def make_folds(train: pd.DataFrame, config: SplitConfig) -> FoldPlan:
    """The CV folds, made once and reused by every model. Row numbers, not positions."""
    k = n_folds(len(train))
    if config.split == "time":
        kind, folds = "TimeSeriesSplit on unique times", _time_folds(train, config, k)
    else:
        splitter = _fold_splitter(train, config, k)
        kind = type(splitter).__name__
        groups = train[config.split_column] if config.split == "group" else None
        ids = train.index.to_numpy()
        folds = [
            Fold(train=sorted(ids[a].tolist()), valid=sorted(ids[b].tolist()))
            for a, b in splitter.split(train, train[config.target], groups)
        ]
    warnings: list[str] = []
    if is_classification(config.problem_type):
        warnings = _check_fold_classes(train[config.target], folds, config.problem_type)
    return FoldPlan(kind=kind, folds=folds, warnings=warnings)


def _fold_splitter(train: pd.DataFrame, config: SplitConfig, k: int):
    seed = config.seed
    if config.split == "group":
        n_groups = train[config.split_column].nunique()
        if n_groups < k:
            raise SplitError(
                f"The training part has only {n_groups} groups, too few for {k} folds."
            )
        if is_classification(config.problem_type):
            return StratifiedGroupKFold(k, shuffle=True, random_state=seed)
        return GroupKFold(k, shuffle=True, random_state=seed)
    if config.split == "stratified":
        return StratifiedKFold(k, shuffle=True, random_state=seed)
    return KFold(k, shuffle=True, random_state=seed)


def _time_folds(train: pd.DataFrame, config: SplitConfig, k: int) -> list[Fold]:
    """TimeSeriesSplit on the sorted unique times, so one timestamp never crosses a fold edge."""
    times = train[config.split_column]
    unique = np.sort(times.unique())
    if len(unique) < k + 1:
        raise SplitError(
            f"The training part has only {len(unique)} different times, too few for {k} time folds."
        )
    folds = []
    for a, b in TimeSeriesSplit(k).split(unique):
        is_train = times <= unique[a[-1]]
        is_valid = (times >= unique[b[0]]) & (times <= unique[b[-1]])
        folds.append(
            Fold(
                train=sorted(times.index[is_train].tolist()),
                valid=sorted(times.index[is_valid].tolist()),
            )
        )
    return folds


def _check_fold_classes(y: pd.Series, folds: list[Fold], problem_type: ProblemType) -> list[str]:
    """Every class must be in every fold's training part.

    Binary: both classes must also be in every validation part, because ROC AUC needs
    both. Multiclass: a class missing from a validation part only gives a warning.
    """
    classes = set(y)
    warnings = []
    for number, fold in enumerate(folds, start=1):
        absent = sorted(classes - set(y.loc[fold.train]), key=str)
        if absent:
            raise SplitError(
                f"Fold {number} has no training rows of class "
                f"{', '.join(repr(label(c)) for c in absent)}. Merge rare classes or use "
                "another split."
            )
        absent = sorted(classes - set(y.loc[fold.valid]), key=str)
        if absent and problem_type == "binary":
            raise SplitError(
                f"The validation part of fold {number} has only one class. ROC AUC needs "
                "both classes in every validation part. Use a stratified split, or more "
                "rows of the rare class."
            )
        for c in absent:
            warnings.append(
                f"Fold {number}: class '{label(c)}' has no rows in the validation part. "
                "Scores for that fold leave it out."
            )
    return warnings


# ---------- saving ----------


def save_split(run_dir: str | Path, data: pd.DataFrame, config: SplitConfig) -> SplitResult:
    """Split, lock the test rows in their own file, and save the training rows and folds.

    Refuses a folder that already has a split, so the test file and the folds are
    never made twice or overwritten.
    """
    run_dir = Path(run_dir)
    if any((run_dir / name).exists() for name in (SPLIT_FILE, FOLDS_FILE, TEST_FILE)):
        raise SplitError(f"The folder {run_dir} already has a split. Use a new run folder.")
    parts = split_rows(data, config)
    train = data.loc[parts.train].copy()
    train.index.name = "row"
    plan = make_folds(train, config)

    run_dir.mkdir(parents=True, exist_ok=True)
    checksum = _write_locked_test(run_dir, data.loc[parts.test])
    train.to_parquet(run_dir / TRAIN_FILE)
    folds_json = {
        "kind": plan.kind,
        "seed": config.seed,
        "folds": [f.model_dump() for f in plan.folds],
    }
    (run_dir / FOLDS_FILE).write_text(json.dumps(folds_json), encoding="utf-8")

    info = _describe(data, parts, plan, config, checksum)
    (run_dir / SPLIT_FILE).write_text(info.model_dump_json(indent=2), encoding="utf-8")
    return SplitResult(train=train, folds=plan.folds, info=info)


def _write_locked_test(run_dir: Path, test: pd.DataFrame) -> str:
    """Write the test rows once ("x" mode never overwrites). Return their SHA-256."""
    test = test.copy()
    test.index.name = "row"
    buffer = io.BytesIO()
    test.to_parquet(buffer)
    content = buffer.getvalue()
    (run_dir / LOCKED_DIR).mkdir(exist_ok=True)
    with open(run_dir / TEST_FILE, "xb") as file:
        file.write(content)
    return hashlib.sha256(content).hexdigest()


def _describe(
    data: pd.DataFrame, parts: RowSplit, plan: FoldPlan, config: SplitConfig, checksum: str
) -> SplitInfo:
    train, test = data.loc[parts.train], data.loc[parts.test]
    info = SplitInfo(
        config=config,
        seed=config.seed,
        rows_total=len(data),
        rows_train=len(train),
        rows_test=len(test),
        test_share=round(len(test) / len(data), 4),
        test_rows=parts.test,
        fold_kind=plan.kind,
        n_folds=len(plan.folds),
        not_features=[config.split_column] if config.split == "group" else [],
        test_sha256=checksum,
        warnings=parts.warnings + plan.warnings,
    )
    if is_classification(config.problem_type):
        info.class_shares = {
            name: {
                label(c): round(float(s), 4)
                for c, s in part[config.target].value_counts(normalize=True).items()
            }
            for name, part in (("train", train), ("test", test))
        }
    if config.split == "group":
        info.groups = {
            "train": int(train[config.split_column].nunique()),
            "test": int(test[config.split_column].nunique()),
        }
    if config.split == "time":
        column = config.split_column
        info.time_range = {
            name: [str(part[column].min()), str(part[column].max())]
            for name, part in (("train", train), ("test", test))
        }
    return info


def load_train(run_dir: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(run_dir) / TRAIN_FILE)


def load_folds(run_dir: str | Path) -> list[Fold]:
    """The saved folds. Every model in a run uses these, so the comparison is fair."""
    saved = json.loads((Path(run_dir) / FOLDS_FILE).read_text(encoding="utf-8"))
    return [Fold(**fold) for fold in saved["folds"]]
