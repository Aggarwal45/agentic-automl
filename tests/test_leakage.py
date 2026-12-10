import numpy as np
import pandas as pd
import pytest

from automl_agent.data.leakage import check_leakage
from automl_agent.data.splitter import make_folds
from automl_agent.schemas import SplitConfig

N = 400


def run(train: pd.DataFrame, problem_type: str, **options):
    split = "random" if problem_type == "regression" else "stratified"
    cfg = SplitConfig(target="y", problem_type=problem_type, split=split, seed=0)
    folds = make_folds(train, cfg).folds
    return check_leakage(train, "y", problem_type, folds, seed=0, **options)


def flagged(report, check: str | None = None) -> set[str]:
    return {f.column for f in report.findings if check is None or f.check == check}


@pytest.fixture
def classes() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    y = rng.permutation(np.repeat([0, 1], N // 2))
    return pd.DataFrame(
        {
            "y": y,
            "y_copy": y,
            "y_text": pd.Series(np.where(y == 1, "yes", "no"), dtype="str"),
            "leaky": y * 10 + rng.normal(size=N),
            "honest": y + rng.normal(scale=0.7, size=N),  # ROC AUC about 0.85
            "noise": rng.normal(size=N),
            "city": pd.Series(rng.choice(["Pune", "Delhi", "Goa"], size=N), dtype="str"),
            "customer_id": pd.Series([f"C{i:05d}" for i in range(N)], dtype="str"),
            "row_number": np.arange(N),
        }
    )


@pytest.fixture
def numbers() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    a = rng.uniform(10, 100, size=N)
    b = rng.uniform(10, 100, size=N)
    total = a + b
    return pd.DataFrame(
        {
            "y": total,
            "a": a,
            "b": b,
            "honest": total + rng.normal(scale=18, size=N),  # R² about 0.8
            "noise": rng.normal(size=N),
            "row_number": np.arange(N),
        }
    )


def test_exact_copy_of_the_target_is_dropped(classes):
    report = run(classes, "binary")
    copy = [f for f in report.findings if f.column == "y_copy"]
    assert len(copy) == 1
    assert copy[0].check == "copy_of_target" and copy[0].action == "drop"


def test_renamed_copy_of_the_target_is_flagged(classes):
    report = run(classes, "binary")
    assert "y_text" in flagged(report, "renamed_target")
    assert all(f.action == "ask" for f in report.findings if f.column == "y_text")


def test_one_column_that_predicts_almost_perfectly_is_flagged(classes):
    report = run(classes, "binary")
    assert "leaky" in flagged(report, "predicts_alone")
    assert report.single_column_scores["leaky"] > 0.99


def test_strong_but_honest_columns_are_not_flagged(classes, numbers):
    for report, honest_score in (
        (run(classes, "binary"), (0.75, 0.95)),
        (run(numbers, "regression"), (0.6, 0.9)),
    ):
        assert not flagged(report) & {"honest", "noise", "city", "customer_id", "row_number"}
        low, high = honest_score
        assert low < report.single_column_scores["honest"] < high


def test_total_equal_to_a_plus_b_flags_both_columns(numbers):
    report = run(numbers, "regression")
    assert flagged(report, "target_formula") == {"a", "b"}
    detail = next(f.detail for f in report.findings if f.column == "a")
    assert "a + b" in detail


def test_formula_check_works_when_the_target_is_zero():
    """0.1 + 0.2 - 0.3 is 5.6e-17, not 0. Only an absolute tolerance accepts it."""
    rng = np.random.default_rng(3)
    a = rng.uniform(1, 5, size=N)
    b = rng.uniform(1, 5, size=N)
    a[: N // 2] = 0.1 + 0.2
    b[: N // 2] = -0.3
    total = np.where(np.arange(N) < N // 2, 0.0, a + b)
    data = pd.DataFrame({"y": total, "a": a, "b": b, "noise": rng.normal(size=N)})
    report = run(data, "regression")
    assert flagged(report, "target_formula") == {"a", "b"}


def test_total_with_10_percent_missing_in_a_is_flagged(numbers):
    # Rows without a cannot be compared, so they do not count against the formula.
    numbers.loc[::10, "a"] = np.nan
    report = run(numbers, "regression")
    assert flagged(report, "target_formula") == {"a", "b"}
    detail = next(f.detail for f in report.findings if f.column == "a")
    assert "100.0% of the 360 rows" in detail


def test_formula_that_fits_only_a_few_rows_is_not_flagged(numbers):
    # a is missing on 60% of rows: the formula fits every other row, but those are
    # only 40% of the training rows, which is too few to be sure.
    numbers.loc[: int(N * 0.6) - 1, "a"] = np.nan
    report = run(numbers, "regression")
    assert not flagged(report, "target_formula")


def test_division_by_zero_counts_as_not_equal(numbers):
    # b is 0 on most rows, so a / b is infinite there; on the other rows y = a / b.
    numbers["b"] = 0.0
    numbers.loc[:9, "b"] = numbers.loc[:9, "a"] / numbers.loc[:9, "y"]
    report = run(numbers, "regression")
    assert not flagged(report, "target_formula")


@pytest.mark.parametrize(("name", "make"), [("cents", lambda y: y * 100), ("log", np.log)])
def test_renamed_numeric_target_is_flagged(numbers, name, make):
    numbers[name] = make(numbers["y"] ** 3)  # skewed, so log() is not a straight line
    numbers["y"] = numbers["y"] ** 3
    numbers = numbers.drop(columns=["a", "b"])
    report = run(numbers, "regression")
    assert name in flagged(report, "renamed_target")
    assert all(f.action == "ask" for f in report.findings if f.column == name)


def test_column_missing_from_the_prediction_file_is_flagged(classes):
    predict_columns = [c for c in classes.columns if c not in {"y", "noise"}]
    report = run(classes, "binary", predict_columns=predict_columns)
    assert flagged(report, "missing_in_prediction_file") == {"noise"}


def test_columns_that_are_not_features_are_skipped(classes):
    report = run(classes, "binary", not_features=["y_copy"])
    assert "y_copy" not in flagged(report)
    assert "y_copy" not in report.single_column_scores


def test_multiclass_fold_without_a_class_does_not_crash():
    rng = np.random.default_rng(4)
    y = pd.Series(rng.choice(["a", "b"], size=N), dtype="str")
    y[:20] = "c"  # class "c" only in the first rows: absent from later validation parts
    data = pd.DataFrame({"y": y, "x": rng.normal(size=N), "t": np.arange(N)})
    cfg = SplitConfig(target="y", problem_type="multiclass", split="time", split_column="t", seed=0)
    plan = make_folds(data, cfg)
    assert plan.warnings
    report = check_leakage(data, "y", "multiclass", plan.folds, seed=0, not_features=[])
    assert 0 <= report.single_column_scores["x"] <= 1


def test_missing_values_and_dates_are_handled(classes):
    classes.loc[:50, "honest"] = np.nan
    classes.loc[:30, "city"] = pd.NA
    classes["when"] = pd.date_range("2024-01-01", periods=N, freq="h")
    report = run(classes, "binary")
    assert {"honest", "city", "when"} <= set(report.single_column_scores)


def test_same_seed_gives_the_same_scores(classes):
    assert (
        run(classes, "binary").single_column_scores == run(classes, "binary").single_column_scores
    )
