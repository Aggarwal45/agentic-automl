"""What does the model look at, and where does it make the most mistakes?

Both use TRAINING rows only, never the test set:
- importance: SHAP on at most 500 training rows. If SHAP fails, permutation importance.
  Importance shows what the model uses, not what causes the result.
- error groups: a small decision tree on the out-of-fold mistakes of the training rows
  finds groups such as "Contract = Month-to-month and tenure <= 12.5".
"""

from math import ceil

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from automl_agent.data.splitter import label
from automl_agent.ml.results import decide_outputs
from automl_agent.schemas import ProblemType

MAX_ROWS = 500
TOP_FEATURES = 15
MAX_ERROR_LENGTH = 300

TREE_DEPTH = 3
MIN_LEAF_SHARE = 0.05
MIN_LEAF_ROWS = 20
TOP_CATEGORIES = 10
TOP_GROUPS = 3


# ---------- importance ----------


def sample_rows(train: pd.DataFrame, seed: int) -> pd.DataFrame:
    """At most 500 training rows, always the same ones for the same seed."""
    return train.sample(min(MAX_ROWS, len(train)), random_state=seed).sort_index()


def importance(model, sample: pd.DataFrame, y_sample: pd.Series, seed: int) -> dict:
    """SHAP importance per feature, or permutation importance per column if SHAP fails."""
    try:
        features = shap_importance(model, sample)
        return {"method": "SHAP", "rows": len(sample), "features": features, "shap_error": ""}
    except Exception as error:  # SHAP does not support every model and version
        features = permutation(model, sample, y_sample, seed)
        message = f"{type(error).__name__}: {error}"[:MAX_ERROR_LENGTH]
        return {
            "method": "permutation importance",
            "rows": len(sample),
            "features": features,
            "shap_error": message,
        }


def shap_importance(model, sample: pd.DataFrame) -> list[dict]:
    """Average size of the SHAP values of each prepared feature."""
    pipeline = getattr(model, "regressor_", model)  # log1p target: explain the inner model
    prepare, estimator = pipeline[:-1], pipeline[-1]
    X = np.asarray(prepare.transform(sample), dtype=float)
    names = [readable(name) for name in prepare.get_feature_names_out()]
    if isinstance(estimator, LogisticRegression | Ridge):
        background = shap.maskers.Independent(X, max_samples=len(X))
        values = shap.LinearExplainer(estimator, background).shap_values(X)
    else:
        values = shap.TreeExplainer(estimator).shap_values(X, check_additivity=False)
    strength = mean_abs(values, len(names))
    return _top(dict(zip(names, strength, strict=True)))


def mean_abs(values, n_features: int) -> np.ndarray:
    """SHAP values come as (rows, features), (rows, features, classes) or a list per class."""
    if isinstance(values, list):
        values = np.stack([np.asarray(v) for v in values], axis=-1)
    values = np.abs(np.asarray(values, dtype=float))
    if values.ndim == 3:
        values = values.mean(axis=2)
    if values.ndim != 2 or values.shape[1] != n_features:
        raise ValueError(f"unexpected SHAP shape {values.shape} for {n_features} features")
    return values.mean(axis=0)


def readable(name: str) -> str:
    """'num_median__Age' -> 'Age'; 'missing_flags__missingindicator_Age' -> 'Age (was missing)'."""
    name = str(name).split("__", 1)[-1]
    if name.startswith("missingindicator_"):
        return name.removeprefix("missingindicator_") + " (was missing)"
    return name


def permutation(model, sample: pd.DataFrame, y_sample: pd.Series, seed: int) -> list[dict]:
    """How much the model's score drops when one column's values are shuffled."""
    found = permutation_importance(
        model, sample, y_sample, n_repeats=5, random_state=seed, n_jobs=1
    )
    return _top(dict(zip(sample.columns, found.importances_mean, strict=True)))


def _top(values: dict) -> list[dict]:
    ranked = sorted(values.items(), key=lambda item: -item[1])[:TOP_FEATURES]
    return [{"feature": str(name), "value": float(value)} for name, value in ranked]


# ---------- error groups ----------


def error_groups(
    train: pd.DataFrame,
    y: pd.Series,
    oof: pd.DataFrame,
    problem_type: ProblemType,
    threshold: float,
    kinds: dict[str, str],
    seed: int,
) -> dict:
    """Groups of training rows where the out-of-fold predictions are wrong most often."""
    rows = oof.index
    values, _ = decide_outputs(oof, problem_type, threshold)
    truth = y.loc[rows].to_numpy()
    if problem_type == "regression":
        error, measure = np.abs(values - truth), "average error"
    else:
        error, measure = (values != truth).astype(float), "share of wrong predictions"
    table, pairs = readable_table(train.loc[rows], kinds)
    found = {
        "made_from": "out-of-fold predictions of the training rows",
        "measure": measure,
        "rows": int(len(rows)),
        "overall": float(error.mean()),
        "groups": [],
    }
    if table.shape[1] == 0:
        return found
    min_leaf = max(MIN_LEAF_ROWS, ceil(MIN_LEAF_SHARE * len(rows)))
    tree = DecisionTreeRegressor(max_depth=TREE_DEPTH, min_samples_leaf=min_leaf, random_state=seed)
    tree.fit(table, error)
    rules = leaf_rules(tree, table, pairs)
    leaves = tree.apply(table)
    groups = []
    for leaf in np.unique(leaves):
        inside = leaves == leaf
        mean = float(error[inside].mean())
        if mean > found["overall"] and rules[leaf]:
            groups.append(
                {
                    "rule": " and ".join(rules[leaf]),
                    "rows": int(inside.sum()),
                    "share": float(inside.mean()),
                    "error": mean,
                }
            )
    found["groups"] = sorted(groups, key=lambda g: -g["error"])[:TOP_GROUPS]
    return found


def readable_table(data: pd.DataFrame, kinds: dict[str, str]):
    """Numbers as they are; each common category as a 0/1 column 'city = Pune'.

    Text and date columns are skipped: a rule on them would not be readable.
    Returns the table and, for each 0/1 column, its (column, value).
    """
    parts, pairs = {}, {}
    for column, kind in kinds.items():
        values = data[column]
        if kind == "number":
            parts[str(column)] = values.astype("float64")
        elif kind == "category":
            texts = values.map(lambda v: None if pd.isna(v) else label(v))
            for value in texts.value_counts().head(TOP_CATEGORIES).index:
                name = f"{column} = {value}"
                parts[name] = (texts == value).astype("float64")
                pairs[name] = (str(column), str(value))
    return pd.DataFrame(parts, index=data.index), pairs


def leaf_rules(tree: DecisionTreeRegressor, table: pd.DataFrame, pairs: dict) -> dict:
    """For each leaf, the conditions on the way from the top of the tree to it."""
    nodes = tree.tree_
    names = list(table.columns)
    has_missing = {n for n in names if table[n].isna().any()}
    missing_left = getattr(nodes, "missing_go_to_left", None)
    rules: dict[int, list[str]] = {}

    def walk(node: int, conditions: list[str]) -> None:
        left, right = nodes.children_left[node], nodes.children_right[node]
        if left == -1:
            rules[node] = conditions
            return
        name, cut = names[nodes.feature[node]], nodes.threshold[node]
        if name in pairs:
            column, value = pairs[name]
            go_left, go_right = f"{column} is not {value}", f"{column} = {value}"
        else:
            go_left, go_right = f"{name} <= {cut:.4g}", f"{name} > {cut:.4g}"
            if name in has_missing and missing_left is not None:
                if missing_left[node]:
                    go_left += " (or missing)"
                else:
                    go_right += " (or missing)"
        walk(left, [*conditions, go_left])
        walk(right, [*conditions, go_right])

    walk(0, [])
    return rules
