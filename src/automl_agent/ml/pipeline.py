"""Turn a PipelinePlan into one scikit-learn pipeline (section 6.3, extended).

Two parts:
1. resolve_columns decides, once per run, what happens to every column (the recipe):
   which columns are used, how each is imputed and encoded. It looks only at the
   training rows. It decides the recipe; it does not learn any value.
2. build_pipeline turns the recipe into a pipeline. Everything that learns from data
   (group means, imputers, encoders, TF-IDF, scaler, selection, SMOTE) is a step in
   this pipeline, so cross-validation fits it again in every fold.

Order inside the pipeline (Phase 3, step 2):
  new features -> drop -> impute -> encode -> scale -> select -> oversample -> model
"""

from typing import Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import SelectFromModel, SelectPercentile, f_classif, f_regression
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from automl_agent.ml.features import (
    AsCategory,
    FeatureStep,
    MakeFeatures,
    TextToNumbers,
    has_times,
    output_names,
)
from automl_agent.schemas import ImputeRule, PipelinePlan, ProblemType

ONEHOT_MAX_VALUES = 15  # one-hot up to 15 values, target encoding above
MAX_MISSING_SHARE = 0.6  # columns with more missing values are dropped without a rule
MISSING_LABEL = "(missing)"

ColumnKind = Literal["number", "category", "text"]


class PipelineError(ValueError):
    """The plan cannot be turned into a pipeline for this data."""


class ColumnRule(BaseModel):
    """What happens to one column that goes into the model."""

    kind: ColumnKind
    impute: str  # median, mean, most_frequent or missing_label ("" for text)
    flag: bool  # add a "was missing" column
    encode: str | None  # onehot, target, ordinal or tfidf; None for numbers
    note: str


class Recipe(BaseModel):
    """The decisions for one run. The same recipe is used in every fold and model."""

    input_columns: list[str]  # the only columns given to the pipeline
    features: list[FeatureStep]  # new features, made first
    rules: dict[str, ColumnRule]  # the model's columns, after new features and drops
    excluded: dict[str, str]  # column -> why it is not used


# ---------- 1. the recipe ----------


def resolve_columns(
    plan: PipelinePlan,
    train: pd.DataFrame,
    target: str,
    kinds: dict[str, str],
    forbidden: dict[str, str],
) -> Recipe:
    """Decide what happens to every column. `train` is the training part only.

    kinds: the column meanings from the profile. forbidden: columns that must never
    reach the pipeline (IDs, the group column, leaks), with the reason.
    """
    excluded = dict(forbidden)
    inputs: list[str] = []
    for column in train.columns:
        if column == target or column in excluded:
            continue
        if train[column].nunique(dropna=True) <= 1:
            excluded[column] = "only one value"
            continue
        inputs.append(column)
    meaning = {c: column_kind(train[c], kinds.get(c)) for c in inputs}

    features = [_feature_step(f.name, f.op, f.inputs, train) for f in plan.new_features]
    planned_dates = {c for f in plan.new_features if f.op == "date_parts" for c in f.inputs}
    dropped = {d.column: d.reason for d in plan.drop}
    impute = {r.column: r for r in plan.impute}
    encode = {r.column: r.method for r in plan.encode}

    rules: dict[str, ColumnRule] = {}
    for column in inputs:
        missing = float(train[column].isna().mean())
        if column in dropped:
            excluded[column] = f"dropped by the plan: {dropped[column]}"
        elif missing > MAX_MISSING_SHARE and column not in impute:
            excluded[column] = f"{missing:.0%} missing (more than 60%) and no impute rule"
        elif meaning[column] == "date":
            if column not in planned_dates:
                features.append(_feature_step(column, "date_parts", [column], train))
            hour = " and hour" if has_times(train[column]) else ""
            excluded[column] = f"date: used as year, month, day, weekday{hour}"
        else:
            rules[column] = _column_rule(
                train[column], meaning[column], impute.get(column), encode.get(column)
            )
    for step in features:
        for name in output_names(step):
            if name in rules or name in train.columns:
                raise PipelineError(f"The new feature '{name}' has the name of a column.")
            rules[name] = ColumnRule(
                kind="number",
                impute="median",
                flag=False,
                encode=None,
                note=f"new feature: {step.op} of {', '.join(step.inputs)}",
            )
    if not rules:
        raise PipelineError("No feature column remains. Check the plan's drop list.")
    return Recipe(input_columns=inputs, features=features, rules=rules, excluded=excluded)


def _feature_step(name: str, op: str, inputs: list[str], train: pd.DataFrame) -> FeatureStep:
    """A date gets an hour feature only if its training values contain times."""
    with_hour = op == "date_parts" and inputs[0] in train and has_times(train[inputs[0]])
    return FeatureStep(name=name, op=op, inputs=inputs, with_hour=with_hour)


def column_kind(values: pd.Series, profile_kind: str | None) -> str:
    """number, date, text or category. The stored type wins over the profile."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return "date"
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return "number"
    return "text" if profile_kind == "text" else "category"


def _column_rule(
    values: pd.Series, kind: str, impute: ImputeRule | None, encode: str | None
) -> ColumnRule:
    flag = impute.add_flag if impute else False
    if kind == "number" and encode is None:
        strategy = impute.strategy if impute else "median"
        flag = impute.add_flag if impute else True  # as in section 6.3
        note = f"number: {strategy}" + (" + missing flag (if any are missing)" if flag else "")
        return ColumnRule(kind="number", impute=strategy, flag=flag, encode=None, note=note)
    if encode == "tfidf" or (kind == "text" and encode is None):  # one text column each
        return ColumnRule(kind="text", impute="", flag=False, encode="tfidf", note="text: TF-IDF")
    strategy = impute.strategy if impute else "missing_label"
    n_values = int(values.nunique(dropna=True))
    method = encode or ("onehot" if n_values <= ONEHOT_MAX_VALUES else "target")
    note = f"category ({n_values} values): {method}, missing as {strategy}"
    note += " + missing flag (if any are missing)" if flag else ""
    return ColumnRule(kind="category", impute=strategy, flag=flag, encode=method, note=note)


# ---------- 2. the pipeline ----------


def build_pipeline(
    recipe: Recipe,
    plan: PipelinePlan,
    estimator,
    *,
    problem_type: ProblemType,
    scale: bool,
    seed: int,
):
    """One fresh, unfitted pipeline. Build a new one for every fold."""
    steps: list = [
        ("features", MakeFeatures(recipe.features)),
        ("prepare", _prepare(recipe, problem_type, seed)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    if plan.selection != "none":
        steps.append(("select", _selector(plan.selection, problem_type, seed)))
    if plan.imbalance == "oversample":
        steps.append(("oversample", RandomOverSampler(random_state=seed)))
    elif plan.imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("model", estimator))
    # imblearn's Pipeline applies over-sampling only while fitting, never while predicting.
    pipeline = Pipeline(steps)
    if plan.target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipeline, func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )
    return pipeline


def _prepare(recipe: Recipe, problem_type: ProblemType, seed: int) -> ColumnTransformer:
    """Impute and encode. Columns that are not listed here are dropped."""
    groups: dict[tuple, list[str]] = {}
    branches: list = []
    for column, rule in recipe.rules.items():
        if rule.kind == "text":
            # A single column name (not a list): TF-IDF needs one column of text.
            branches.append((f"text_{len(branches)}", TextToNumbers(seed=seed), column))
        else:
            groups.setdefault((rule.kind, rule.impute, rule.encode), []).append(column)
    for kind, impute, encode in groups:
        name = "_".join(part for part in (kind, impute, encode) if part)
        if kind == "number":
            branch = Pipeline([("impute", SimpleImputer(strategy=impute))])
        else:
            branch = _category_branch(impute, encode, problem_type, seed)
        branches.append((name, branch, groups[(kind, impute, encode)]))
    flagged = [column for column, rule in recipe.rules.items() if rule.flag]
    if flagged:
        # 0/1 "was missing" columns, only for columns that had missing values in fit.
        branches.append(("missing_flags", MissingIndicator(error_on_new=False), flagged))
    return ColumnTransformer(branches, remainder="drop", sparse_threshold=0)


def _category_branch(impute: str, encode: str, problem_type: ProblemType, seed: int) -> Pipeline:
    if impute == "most_frequent":
        imputer = SimpleImputer(strategy="most_frequent")
    else:
        imputer = SimpleImputer(strategy="constant", fill_value=MISSING_LABEL)
    if encode == "onehot":
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
            sparse_output=False,
            feature_name_combiner=onehot_name,
        )
    elif encode == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = _target_encoder(problem_type, seed)
    return Pipeline([("as_text", AsCategory()), ("impute", imputer), ("encode", encoder)])


def onehot_name(column: str, category) -> str:
    """Readable one-hot names: 'Contract = Month-to-month' (used to name SHAP values)."""
    return f"{column} = {category}"


def _target_encoder(problem_type: ProblemType, seed: int) -> TargetEncoder:
    """Target encoding with its own inner folds, so a row never sees its own answer."""
    if problem_type == "regression":
        inner = KFold(n_splits=5, shuffle=True, random_state=seed)
        return TargetEncoder(target_type="continuous", cv=inner)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return TargetEncoder(target_type=problem_type, cv=inner)


def _selector(selection: str, problem_type: ProblemType, seed: int):
    """Feature selection, fitted inside the fold like every other step."""
    classify = problem_type != "regression"
    if selection == "correlation":
        return SelectPercentile(f_classif if classify else f_regression, percentile=50)
    trees = ExtraTreesClassifier if classify else ExtraTreesRegressor
    return SelectFromModel(trees(n_estimators=100, random_state=seed), threshold="median")
