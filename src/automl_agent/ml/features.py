"""The feature operations of a PipelinePlan, written as scikit-learn transformers.

Every class here is a step inside the model pipeline, so cross-validation fits it
again in every fold. Only `group_mean` learns something from the data (the average
per group), and it learns it in `fit`, from the fold's training rows only.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from automl_agent.data.splitter import label

DATE_PARTS = ("year", "month", "day", "weekday")
HOUR = "hour"  # added when the date column contains times, not only days


class FeatureStep(BaseModel):
    """One new feature: a NewFeature from the plan, or an automatic date feature.

    with_hour (date_parts only) is decided once, from the training rows, when the recipe
    is made. So every fold, the final model and predictions get the same columns.
    """

    name: str
    op: str
    inputs: list[str]
    with_hour: bool = False


def has_hour(step: FeatureStep) -> bool:
    # Models saved before the hour feature existed have no with_hour: they had no hour.
    return getattr(step, "with_hour", False)


def parts_of(step: FeatureStep) -> tuple[str, ...]:
    return DATE_PARTS + (HOUR,) if has_hour(step) else DATE_PARTS


def output_names(step: FeatureStep) -> list[str]:
    """The columns a step adds. date_parts adds four (five with the hour), others one."""
    if step.op == "date_parts":
        return [f"{step.name}_{part}" for part in parts_of(step)]
    return [step.name]


def has_times(values: pd.Series) -> bool:
    """True if at least one date has a time other than midnight (00:00:00)."""
    dates = pd.to_datetime(values, errors="coerce").dropna()
    return bool((dates != dates.dt.normalize()).any())


# ---------- operations that look at one row at a time ----------


def row_feature(data: pd.DataFrame, op: str, inputs: list[str]) -> pd.Series:
    """ratio, difference, sum, product, log1p and text_length. Learns nothing."""
    a = data[inputs[0]]
    b = data[inputs[1]] if len(inputs) > 1 else None
    if op == "ratio":
        return a / b.where(b != 0)  # dividing by 0 gives a missing value
    if op == "difference":
        return a - b
    if op == "sum":
        return a + b
    if op == "product":
        return a * b
    if op == "log1p":
        return np.log1p(a.where(a >= 0))  # values below 0 give a missing value
    if op == "text_length":
        return a.astype("string").str.len().astype("float64")
    raise ValueError(f"unknown operation {op}")


def date_parts(dates: pd.Series, name: str, with_hour: bool = False) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    parts = {
        "year": dates.dt.year,
        "month": dates.dt.month,
        "day": dates.dt.day,
        "weekday": dates.dt.day_of_week,
        "hour": dates.dt.hour,
    }
    chosen = DATE_PARTS + (HOUR,) if with_hour else DATE_PARTS
    return pd.DataFrame({f"{name}_{p}": parts[p].astype("float64") for p in chosen})


# ---------- the step that makes all new features ----------


class MakeFeatures(BaseEstimator, TransformerMixin):
    """Add the new features to the table. DataFrame in, DataFrame out.

    `group_mean` with inputs [group, value] learns the average value per group in
    fit. A group that was not seen in fit, or a missing group, gets the overall average.
    """

    def __init__(self, steps: list[FeatureStep] | None = None):
        self.steps = steps

    def fit(self, X: pd.DataFrame, y=None):
        self.columns_in_ = [str(c) for c in X.columns]
        self.group_means_: dict[str, tuple[pd.Series, float]] = {}
        for step in self.steps or []:
            if step.op == "group_mean":
                group, value = step.inputs
                means = X.groupby(group, dropna=True)[value].mean()
                self.group_means_[step.name] = (means, float(X[value].mean()))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()
        for step in self.steps or []:
            if step.op == "date_parts":
                parts = date_parts(data[step.inputs[0]], step.name, has_hour(step))
                data = pd.concat([data, parts], axis=1)
            elif step.op == "group_mean":
                means, overall = self.group_means_[step.name]
                mapped = data[step.inputs[0]].map(means).astype("float64")
                data[step.name] = mapped.fillna(overall)
            else:
                data[step.name] = row_feature(data, step.op, step.inputs)
        return data

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """The input columns, then the new ones (used to name SHAP values)."""
        names = list(self.columns_in_)
        for step in self.steps or []:
            names += [n for n in output_names(step) if n not in names]
        return np.asarray(names, dtype=object)


# ---------- column helpers used by the pipeline ----------


class AsCategory(BaseEstimator, TransformerMixin):
    """Turn values into category text (1.0 becomes "1"). Missing stays missing. Learns nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        frame = pd.DataFrame(X)
        return frame.astype(object).map(lambda v: np.nan if pd.isna(v) else label(v)).to_numpy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(input_features, dtype=object)


class TextToNumbers(BaseEstimator, TransformerMixin):
    """Long text to a few numbers: TF-IDF, then a small SVD. Both are fitted in fit.

    Takes one column. On tiny data the SVD gets fewer parts, so it never crashes.
    """

    def __init__(self, n_components: int = 10, seed: int = 0):
        self.n_components = n_components
        self.seed = seed

    def fit(self, X, y=None):
        text = _as_text(X)
        self.tfidf_ = TfidfVectorizer(min_df=2, max_features=2000)
        try:
            words = self.tfidf_.fit_transform(text)
        except ValueError:  # no word appears twice: nothing to learn
            self.tfidf_ = None
            return self
        parts = min(self.n_components, words.shape[1] - 1)
        self.svd_ = TruncatedSVD(parts, random_state=self.seed) if parts >= 1 else None
        if self.svd_ is not None:
            self.svd_.fit(words)
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """'review (text part 1)', ...: the SVD parts have no meaning of their own."""
        column = str(input_features[0]) if input_features is not None else "text"
        if self.tfidf_ is None:
            count = 1
        elif self.svd_ is not None:
            count = self.svd_.n_components
        else:
            count = len(self.tfidf_.vocabulary_)
        return np.asarray([f"{column} (text part {i + 1})" for i in range(count)], dtype=object)

    def transform(self, X) -> np.ndarray:
        text = _as_text(X)
        if self.tfidf_ is None:
            return np.zeros((len(text), 1))
        words = self.tfidf_.transform(text)
        return self.svd_.transform(words) if self.svd_ is not None else words.toarray()


def _as_text(X) -> pd.Series:
    column = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
    return column.astype(object).where(column.notna(), "").astype(str)
