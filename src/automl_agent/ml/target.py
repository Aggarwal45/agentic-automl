"""Number the target classes 0, 1, 2, ... and save the mapping.

Binary: the positive class is 1. It is chosen automatically only when the answer is
clear (0/1, True/False, Yes/No, Y/N, in any capitals). Otherwise the user must choose
it with --positive-label, which always wins.
"""

import pandas as pd
from pydantic import BaseModel

from automl_agent.data.splitter import label
from automl_agent.schemas import ProblemType

CLEAR_PAIRS = {
    frozenset({"0", "1"}): "1",
    frozenset({"false", "true"}): "true",
    frozenset({"no", "yes"}): "yes",
    frozenset({"n", "y"}): "y",
}


class TargetError(ValueError):
    """The target classes cannot be numbered as asked."""


class PositiveLabelNeeded(TargetError):
    """The positive class is not clear. The user must choose one of `classes`."""

    def __init__(self, classes: list[str]):
        self.classes = classes
        listed = ", ".join(f"'{c}'" for c in classes)
        super().__init__(f"Which class is the positive one? The classes are {listed}.")


class TargetMapping(BaseModel):
    """Saved as target_mapping.json. classes[code] is the original class text."""

    problem_type: ProblemType
    classes: list[str] = []
    positive_label: str | None = None
    positive_chosen_by: str | None = None  # "user" or "automatic"


def encode_target(
    y: pd.Series, problem_type: ProblemType, positive_label: str | None = None
) -> tuple[pd.Series, TargetMapping]:
    """Return the target as codes (or numbers for regression) and the mapping."""
    if problem_type == "regression":
        if positive_label is not None:
            raise TargetError("--positive-label is only for binary problems.")
        return y.astype("float64"), TargetMapping(problem_type=problem_type)
    texts = y.map(label)
    classes = sorted(pd.unique(texts), key=_sort_key(y))
    mapping = TargetMapping(problem_type=problem_type, classes=classes)
    if problem_type == "binary":
        positive, chosen_by = _positive(classes, positive_label)
        negative = next(c for c in classes if c != positive)
        mapping.classes = [negative, positive]
        mapping.positive_label, mapping.positive_chosen_by = positive, chosen_by
    elif positive_label is not None:
        raise TargetError("--positive-label is only for binary problems.")
    codes = {c: code for code, c in enumerate(mapping.classes)}
    return texts.map(codes).astype("int64"), mapping


def _sort_key(y: pd.Series):
    """Numbers in number order (2 before 10), text in alphabetical order."""
    by_text = {label(v): v for v in pd.unique(y)}
    if pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return lambda text: by_text[text]
    return lambda text: text


def _positive(classes: list[str], chosen: str | None) -> tuple[str, str]:
    if chosen is not None:
        if chosen in classes:
            return chosen, "user"
        same = [c for c in classes if c.casefold() == chosen.casefold()]
        if len(same) == 1:
            return same[0], "user"
        listed = ", ".join(f"'{c}'" for c in classes)
        raise TargetError(f"--positive-label '{chosen}' is not a class. The classes are {listed}.")
    folded = {c.casefold(): c for c in classes}
    positive = CLEAR_PAIRS.get(frozenset(folded))
    if positive is None:
        raise PositiveLabelNeeded(classes)
    return folded[positive], "automatic"


def to_codes(values: pd.Series, mapping: TargetMapping) -> pd.Series:
    """Original target values to the codes the models use, with a saved mapping."""
    if mapping.problem_type == "regression":
        return values.astype("float64")
    codes = {c: code for code, c in enumerate(mapping.classes)}
    texts = values.map(label)
    unknown = sorted(set(texts) - set(codes))
    if unknown:
        raise TargetError(f"Unknown target classes: {', '.join(unknown)}")
    return texts.map(codes).astype("int64")


def to_labels(codes, mapping: TargetMapping) -> list[str]:
    """Codes back to the original class text, for example 1 -> "Yes"."""
    return [mapping.classes[int(code)] for code in codes]
