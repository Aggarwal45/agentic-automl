"""Explore the TRAINING data: numbers and plots. The test set is never seen here.

Everything is saved in one folder: eda.json with the numbers, and PNG plots. Plot
files have neutral names (column_01.png), because column names are untrusted text.
The numbers use every training row. For large data, the plots are drawn from a random
sample of at most 50,000 training rows: they look the same and take much less time.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from automl_agent.data.profiler import iqr_outliers  # noqa: E402
from automl_agent.data.splitter import label  # noqa: E402
from automl_agent.schemas import ProblemType  # noqa: E402

MAX_COLUMN_PLOTS = 12
MAX_PLOT_ROWS = 50_000
PLOT_SAMPLE_SEED = 0  # the same sample every time: plots only, no model sees it
TOP_CORRELATIONS = 10
TOP_CATEGORIES = 10
MAX_CLASSES_IN_PLOT = 5
SMALL_CLASS_SHARE = 0.2
# Plot text comes from the data: "$" must be shown as "$", not read as a formula.
PLOT_STYLE = {"text.parse_math": False, "figure.figsize": (7, 4)}


class EdaSummary(BaseModel):
    made_from: str = "training data only"
    rows: int
    target: dict[str, float]
    class_balance: dict | None = None
    missing_pct: dict[str, float]
    outliers: dict[str, int]
    number_ranges: dict[str, list[float]]
    target_correlations: list[dict]
    feature_pairs: list[dict]
    plots: dict[str, str]  # file name -> what it shows
    plot_rows: int | None = None  # training rows the plots were drawn from
    warnings: list[str]


def run_eda(
    train: pd.DataFrame,
    target: str,
    problem_type: ProblemType,
    out_dir: str | Path,
    *,
    column_scores: dict[str, float],
    not_features: list[str] | tuple[str, ...] = (),
) -> EdaSummary:
    """Describe the training rows and save eda.json and the plots in out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = train[target]
    features = [c for c in train.columns if c != target and c not in not_features]
    numeric = [c for c in features if _is_number(train[c])]
    warnings: list[str] = []

    balance = None
    if problem_type == "regression":
        target_numbers = _describe_numbers(y)
    else:
        balance, target_numbers = _class_balance(y)
        if balance["smallest_share"] < SMALL_CLASS_SHARE:
            warnings.append(
                f"The smallest class has only {balance['smallest_share']:.0%} of the rows. "
                "Accuracy can look good while the model misses that class."
            )

    summary = EdaSummary(
        rows=len(train),
        target=target_numbers,
        class_balance=balance,
        missing_pct={c: round(100 * float(train[c].isna().mean()), 1) for c in features},
        outliers={c: iqr_outliers(train[c]) for c in numeric},
        number_ranges={
            c: [float(train[c].min()), float(train[c].max())]
            for c in numeric
            if train[c].notna().any()
        },
        target_correlations=_target_correlations(train, y, numeric, problem_type),
        feature_pairs=_feature_pairs(train, numeric),
        plots={},
        warnings=warnings,
    )
    shown = plot_sample(train)
    summary.plot_rows = len(shown)
    with plt.rc_context(PLOT_STYLE):
        summary.plots = _make_plots(
            shown, target, problem_type, summary, column_scores, features, out_dir
        )
    (out_dir / "eda.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary


def plot_sample(train: pd.DataFrame) -> pd.DataFrame:
    """All training rows, or a random sample of MAX_PLOT_ROWS of them for large data."""
    if len(train) <= MAX_PLOT_ROWS:
        return train
    return train.sample(n=MAX_PLOT_ROWS, random_state=PLOT_SAMPLE_SEED)


def _is_number(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


# ---------- numbers ----------


def _describe_numbers(values: pd.Series) -> dict[str, float]:
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    return {
        "min": float(values.min()),
        "q1": float(q1),
        "median": float(median),
        "mean": float(values.mean()),
        "q3": float(q3),
        "max": float(values.max()),
        "skew": round(float(values.skew()), 2),
    }


def _class_balance(y: pd.Series) -> tuple[dict, dict[str, float]]:
    counts = y.value_counts()
    shares = counts / len(y)
    balance = {
        "counts": {label(c): int(n) for c, n in counts.items()},
        "smallest_class": label(shares.idxmin()),
        "smallest_share": round(float(shares.min()), 4),
    }
    return balance, {f"share of {label(c)}": round(float(s), 4) for c, s in shares.items()}


def _target_correlations(
    train: pd.DataFrame, y: pd.Series, numeric: list[str], problem_type: ProblemType
) -> list[dict]:
    """Spearman correlation of each number column with the target.

    Only for number targets and binary targets (as 0 and 1). A multiclass target has
    no order, so its single-column scores (leakage.json) show the strength instead.
    """
    if problem_type == "multiclass":
        return []
    if problem_type == "binary":
        y = (y == sorted(y.unique(), key=str)[1]).astype(float)
    found = []
    for column in numeric:
        value = train[column].corr(y, method="spearman")
        if pd.notna(value):
            found.append({"column": column, "value": round(float(value), 4)})
    found.sort(key=lambda item: -abs(item["value"]))
    return found[:TOP_CORRELATIONS]


def _feature_pairs(train: pd.DataFrame, numeric: list[str]) -> list[dict]:
    """The number columns that move together most strongly (Spearman)."""
    if len(numeric) < 2:
        return []
    matrix = train[numeric].corr(method="spearman")
    pairs = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            value = matrix.loc[a, b]
            if pd.notna(value):
                pairs.append({"a": a, "b": b, "value": round(float(value), 4)})
    pairs.sort(key=lambda item: -abs(item["value"]))
    return pairs[:TOP_CORRELATIONS]


# ---------- plots ----------


def _make_plots(
    train: pd.DataFrame,
    target: str,
    problem_type: ProblemType,
    summary: EdaSummary,
    column_scores: dict[str, float],
    features: list[str],
    out_dir: Path,
) -> dict[str, str]:
    plots = {"target.png": f"distribution of the target '{target}'"}
    _plot_column(train[target], f"Target: {target}", out_dir / "target.png", None)

    missing = {c: p for c, p in summary.missing_pct.items() if p > 0}
    if missing:
        top = dict(sorted(missing.items(), key=lambda item: -item[1])[:20])
        _bar(top, "Missing values (% of training rows)", out_dir / "missing.png")
        plots["missing.png"] = "missing values per column"
    if summary.target_correlations:
        values = {item["column"]: item["value"] for item in summary.target_correlations}
        _bar(values, f"Spearman correlation with '{target}'", out_dir / "correlations.png")
        plots["correlations.png"] = "strongest correlations with the target"

    hue = train[target] if problem_type != "regression" else None
    ranked = sorted(features, key=lambda c: -column_scores.get(c, 0.0))
    for number, column in enumerate(ranked[:MAX_COLUMN_PLOTS], start=1):
        name = f"column_{number:02d}.png"
        _plot_column(train[column], column, out_dir / name, hue)
        plots[name] = column
    return plots


def _plot_column(values: pd.Series, title: str, path: Path, hue: pd.Series | None) -> None:
    """Histogram for numbers and dates (one colour per class), bars for categories."""
    figure, axes = plt.subplots()
    present = values.dropna()
    if _is_number(values) or pd.api.types.is_datetime64_any_dtype(values):
        if hue is not None and hue.nunique() <= MAX_CLASSES_IN_PLOT:
            classes = sorted(hue.unique(), key=str)
            parts = [present[hue.loc[present.index] == value] for value in classes]
            # One call, so all classes share the same bins.
            axes.hist(
                parts, bins=30, histtype="stepfilled", alpha=0.5, label=[label(c) for c in classes]
            )
            axes.legend(title="class")
        else:
            axes.hist(present, bins=30)
        axes.set_ylabel("rows")
    else:
        counts = present.astype(str).value_counts().head(TOP_CATEGORIES)[::-1]
        axes.barh([str(v) for v in counts.index], counts.to_numpy())
        axes.set_xlabel("rows")
    axes.set_title(title)
    _save(figure, path)


def _bar(values: dict[str, float], title: str, path: Path) -> None:
    figure, axes = plt.subplots()
    names = list(values)[::-1]
    axes.barh(names, [values[n] for n in names])
    axes.set_title(title)
    _save(figure, path)


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)
