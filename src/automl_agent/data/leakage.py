"""Find columns that give away the answer. Runs on TRAINING data only.

Checks:
1. a copy of the target, or the target under another name ("yes"/"no" for 1/0, cents
   instead of dollars, log of the target)
2. one column alone predicts the target almost perfectly
3. the target is the sum, difference, product or ratio of two columns (total = a + b)
4. a column that is missing from the prediction file

Exact copies are dropped. Everything else is shown to the user ("ask").
"""

from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from automl_agent.data.splitter import Fold
from automl_agent.schemas import ProblemType

ALMOST_PERFECT = 0.99  # single-column CV score above this is suspicious
SAME_ORDER = 0.9999  # correlation of a renamed numeric target
MIN_PRESENT = 0.95  # share of rows that must have a value for the copy checks
FORMULA_FEATURES = 10  # the formula check uses the 10 strongest numeric columns
FORMULA_ROWS = 0.99  # share of the compared rows where the formula must hold
FORMULA_MIN_COMPARED = 0.5  # compared rows must be at least half of the training rows
RELATIVE_TOLERANCE = 1e-3  # 0.1%
ABSOLUTE_TOLERANCE = 1e-6  # times the spread of the target, for targets at or near 0
MISSING_TEXT = "(missing)"

Check = Literal[
    "copy_of_target",
    "renamed_target",
    "predicts_alone",
    "target_formula",
    "missing_in_prediction_file",
]


class LeakFinding(BaseModel):
    column: str
    check: Check
    detail: str
    score: float | None = None
    action: Literal["drop", "ask"]


class LeakageReport(BaseModel):
    metric: str
    findings: list[LeakFinding]
    single_column_scores: dict[str, float]  # CV score of each column alone

    def columns_to_drop(self) -> list[str]:
        return [f.column for f in self.findings if f.action == "drop"]


def check_leakage(
    train: pd.DataFrame,
    target: str,
    problem_type: ProblemType,
    folds: list[Fold],
    *,
    seed: int,
    not_features: list[str] | tuple[str, ...] = (),
    predict_columns: list[str] | None = None,
) -> LeakageReport:
    """Run every check on the training rows, using the run's saved CV folds."""
    y = train[target]
    features = [
        c for c in train.columns if c != target and c not in not_features and train[c].nunique() > 1
    ]
    findings = _copy_findings(train, y, features, problem_type)
    copies = {f.column for f in findings}

    scores = {c: _single_column_score(train[c], y, problem_type, folds, seed) for c in features}
    for column, score in scores.items():
        if score > ALMOST_PERFECT and column not in copies:
            findings.append(
                LeakFinding(
                    column=column,
                    check="predicts_alone",
                    detail=f"alone it scores {score:.3f} {metric_name(problem_type)} in CV",
                    score=round(score, 4),
                    action="ask",
                )
            )
    if problem_type == "regression":
        numeric = [c for c in features if c not in copies and _is_number(train[c])]
        findings += _formula_findings(train, y, numeric)
    if predict_columns is not None:
        findings += [
            LeakFinding(
                column=c,
                check="missing_in_prediction_file",
                detail="not in the prediction file: it may only be known after the event",
                action="ask",
            )
            for c in features
            if c not in set(predict_columns)
        ]
    rounded = {c: round(s, 4) for c, s in scores.items()}
    return LeakageReport(
        metric=metric_name(problem_type), findings=findings, single_column_scores=rounded
    )


def metric_name(problem_type: ProblemType) -> str:
    return {"binary": "ROC AUC", "multiclass": "ROC AUC (one-vs-rest)", "regression": "R2"}[
        problem_type
    ]


def _is_number(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


# ---------- 1. copies ----------


def _copy_findings(
    train: pd.DataFrame, y: pd.Series, features: list[str], problem_type: ProblemType
) -> list[LeakFinding]:
    findings = []
    for column in features:
        feature = train[column]
        if _is_exact_copy(feature, y):
            findings.append(
                LeakFinding(
                    column=column,
                    check="copy_of_target",
                    detail="exactly the same values as the target",
                    score=1.0,
                    action="drop",
                )
            )
            continue
        detail = _renamed_detail(feature, y, problem_type)
        if detail:
            findings.append(
                LeakFinding(column=column, check="renamed_target", detail=detail, action="ask")
            )
    return findings


def _is_exact_copy(feature: pd.Series, y: pd.Series) -> bool:
    if _is_number(feature) != _is_number(y):
        return False
    same = (feature == y) | (feature.isna() & y.isna())
    return bool(same.all())


def _renamed_detail(feature: pd.Series, y: pd.Series, problem_type: ProblemType) -> str:
    """Why the column looks like the target under another name, or "" if it does not."""
    pairs = pd.DataFrame({"f": feature, "y": y}).dropna()
    if len(pairs) < MIN_PRESENT * len(y):
        return ""
    if problem_type != "regression":
        # One-to-one: each feature value belongs to one class, and each class to one value.
        # Only for classes: with a continuous target, any unique ID would match.
        one_class = pairs.groupby("f")["y"].nunique().max() == 1
        one_value = pairs.groupby("y")["f"].nunique().max() == 1
        return "each value matches exactly one class" if one_class and one_value else ""
    if not _is_number(pairs["f"]):
        return ""
    pearson = abs(pairs["f"].corr(pairs["y"]))
    spearman = abs(pairs["f"].corr(pairs["y"], method="spearman"))
    if pearson >= SAME_ORDER:
        return f"a straight-line copy of the target (correlation {pearson:.4f})"
    if spearman >= SAME_ORDER:
        return f"the target in another scale, such as its log (rank correlation {spearman:.4f})"
    return ""


# ---------- 2. one column alone ----------


def _single_column_score(
    feature: pd.Series, y: pd.Series, problem_type: ProblemType, folds: list[Fold], seed: int
) -> float:
    """Average CV score of a small tree that sees only this column.

    Our own loop over the saved folds, so a validation part without some class does
    not crash. Text is target-encoded inside each fold, so the check itself cannot leak.
    """
    x = _as_model_input(feature)
    scores = []
    for fold in folds:
        model = _single_column_model(feature, problem_type, seed)
        model.fit(x.loc[fold.train], y.loc[fold.train])
        score = _fold_score(model, x.loc[fold.valid], y.loc[fold.valid], problem_type)
        if score is not None:
            scores.append(score)
    return float(np.mean(scores)) if scores else 0.0


def _as_model_input(feature: pd.Series) -> pd.DataFrame:
    if pd.api.types.is_datetime64_any_dtype(feature):
        days = (feature - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
        return days.to_frame()
    if _is_number(feature) or pd.api.types.is_bool_dtype(feature):
        return feature.astype("float64").to_frame()
    return feature.astype("object").where(feature.notna(), MISSING_TEXT).astype(str).to_frame()


def _single_column_model(feature: pd.Series, problem_type: ProblemType, seed: int):
    if problem_type == "regression":
        tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=seed)
        inner = KFold(5, shuffle=True, random_state=seed)
    else:
        tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=seed)
        inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    is_text = not (
        _is_number(feature)
        or pd.api.types.is_bool_dtype(feature)
        or pd.api.types.is_datetime64_any_dtype(feature)
    )
    return make_pipeline(TargetEncoder(cv=inner), tree) if is_text else tree


def _fold_score(model, x: pd.DataFrame, y: pd.Series, problem_type: ProblemType) -> float | None:
    if problem_type == "regression":
        return float(r2_score(y, model.predict(x)))
    proba = model.predict_proba(x)
    # One-vs-rest ROC AUC for every class with rows both in and out of the class,
    # averaged. For binary problems both classes give the same value.
    aucs = [
        roc_auc_score(y == c, proba[:, i])
        for i, c in enumerate(model.classes_)
        if 0 < (y == c).sum() < len(y)
    ]
    if not aucs:
        return None
    return float(np.mean(aucs))


# ---------- 3. target = a + b ----------

OPERATIONS = {
    "{a} + {b}": lambda a, b: a + b,
    "{a} - {b}": lambda a, b: a - b,
    "{b} - {a}": lambda a, b: b - a,
    "{a} * {b}": lambda a, b: a * b,
    "{a} / {b}": lambda a, b: a / b,
    "{b} / {a}": lambda a, b: b / a,
}


def _formula_findings(train: pd.DataFrame, y: pd.Series, numeric: list[str]) -> list[LeakFinding]:
    """Flag both columns when the target equals a simple formula of two columns."""
    strength = {c: abs(train[c].corr(y)) for c in numeric}
    strongest = sorted((c for c in numeric if pd.notna(strength[c])), key=lambda c: -strength[c])[
        :FORMULA_FEATURES
    ]
    target = y.to_numpy(dtype="float64")
    spread = float(np.nanstd(target)) or 1.0
    findings: list[LeakFinding] = []
    flagged: set[str] = set()
    for a_name, b_name in combinations(strongest, 2):
        a = train[a_name].to_numpy(dtype="float64")
        b = train[b_name].to_numpy(dtype="float64")
        # Compare only rows where both inputs and the target have a value.
        compared = np.isfinite(a) & np.isfinite(b) & np.isfinite(target)
        n_compared = int(compared.sum())
        if n_compared < FORMULA_MIN_COMPARED * len(target):
            continue  # too few rows to be sure
        a, b, t = a[compared], b[compared], target[compared]
        for text, operation in OPERATIONS.items():
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = operation(a, b)
            share = _share_equal(result, t, spread)
            if share < FORMULA_ROWS:
                continue
            formula = text.format(a=a_name, b=b_name)
            for column in (a_name, b_name):
                if column not in flagged:
                    flagged.add(column)
                    findings.append(
                        LeakFinding(
                            column=column,
                            check="target_formula",
                            detail=(
                                f"target = {formula} on {share:.1%} of the {n_compared} rows "
                                "that have all three values"
                            ),
                            score=round(share, 4),
                            action="ask",
                        )
                    )
            break
    return findings


def _share_equal(result: np.ndarray, target: np.ndarray, spread: float) -> float:
    """Share of rows where result equals the target. All inputs are present here.

    Equal means within 0.1%, or within a tiny absolute amount for targets at or near 0.
    A row where the formula gives no number (division by 0) counts as not equal.
    """
    close = np.isclose(result, target, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE * spread)
    return float((close & np.isfinite(result)).mean())
