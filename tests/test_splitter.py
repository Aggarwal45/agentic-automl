import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from automl_agent.data.splitter import (
    SplitError,
    default_split,
    load_folds,
    load_train,
    make_folds,
    n_folds,
    save_split,
    split_rows,
)
from automl_agent.schemas import SplitConfig


def config(**changes) -> SplitConfig:
    values = {"target": "y", "problem_type": "binary", "split": "stratified", "seed": 42}
    return SplitConfig(**{**values, **changes})


def classes(n: int = 200, share_of_ones: float = 0.3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (np.arange(n) < n * share_of_ones).astype(int)
    return pd.DataFrame({"x": rng.normal(size=n), "y": rng.permutation(y)})


def numbers(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": 3 * x + rng.normal(size=n)})


def grouped(n_groups: int = 60, rows_per_group: int = 5, seed: int = 0) -> pd.DataFrame:
    """Each customer has several rows; about 30% of customers have class 1."""
    rng = np.random.default_rng(seed)
    customer = np.repeat(np.arange(n_groups), rows_per_group)
    label = rng.random(n_groups) < 0.3
    return pd.DataFrame(
        {
            "customer": [f"c{c}" for c in customer],
            "x": rng.normal(size=len(customer)),
            "y": label[customer].astype(int),
        }
    )


def dated(n_days: int = 50, rows_per_day: int = 8, seed: int = 0) -> pd.DataFrame:
    """Many rows share the same timestamp."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days, freq="D")
    when = np.repeat(days, rows_per_day)
    data = pd.DataFrame({"when": when, "x": rng.normal(size=len(when))})
    data["y"] = (rng.random(len(when)) < 0.4).astype(int)
    return data.sample(frac=1, random_state=seed)  # rows are not in time order


ALL_SPLITS = [
    (classes, {"split": "stratified"}),
    (numbers, {"problem_type": "regression", "split": "random"}),
    (grouped, {"split": "group", "split_column": "customer"}),
    (dated, {"split": "time", "split_column": "when"}),
]


# ---------- the split itself ----------


@pytest.mark.parametrize(("make", "changes"), ALL_SPLITS)
def test_no_row_is_in_both_parts(make, changes):
    data = make()
    parts = split_rows(data, config(**changes))
    assert set(parts.train).isdisjoint(parts.test)
    assert sorted(parts.train + parts.test) == sorted(data.index)


@pytest.mark.parametrize(("make", "changes"), ALL_SPLITS)
def test_test_share_is_about_20_percent(make, changes):
    data = make()
    parts = split_rows(data, config(**changes))
    assert 0.15 <= len(parts.test) / len(data) <= 0.25


def test_defaults_are_stratified_for_classes_and_random_for_numbers():
    assert default_split("binary") == "stratified"
    assert default_split("multiclass") == "stratified"
    assert default_split("regression") == "random"


def test_stratified_split_keeps_class_shares():
    data = classes(n=500, share_of_ones=0.3)
    parts = split_rows(data, config())
    train_share = data.loc[parts.train, "y"].mean()
    test_share = data.loc[parts.test, "y"].mean()
    assert abs(train_share - 0.3) <= 0.01
    assert abs(test_share - 0.3) <= 0.01


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_no_group_is_in_both_parts(problem_type):
    data = grouped()
    parts = split_rows(
        data, config(problem_type=problem_type, split="group", split_column="customer")
    )
    train_groups = set(data.loc[parts.train, "customer"])
    test_groups = set(data.loc[parts.test, "customer"])
    assert train_groups.isdisjoint(test_groups)


def test_group_split_for_classes_keeps_class_shares_close():
    data = grouped(n_groups=200)
    parts = split_rows(data, config(split="group", split_column="customer"))
    overall = data["y"].mean()
    assert abs(data.loc[parts.test, "y"].mean() - overall) <= 0.05


def test_time_split_puts_newest_rows_in_test_and_never_splits_a_timestamp():
    data = dated()
    parts = split_rows(data, config(split="time", split_column="when"))
    train_times = data.loc[parts.train, "when"]
    test_times = data.loc[parts.test, "when"]
    assert train_times.max() < test_times.min()
    assert set(train_times).isdisjoint(set(test_times))


def test_time_split_cuts_at_the_edge_closest_to_20_percent():
    # 10 rows at day 1, 70 at day 2, 20 at day 3: the edge before day 3 gives exactly 20%.
    when = pd.to_datetime(["2024-01-01"] * 10 + ["2024-01-02"] * 70 + ["2024-01-03"] * 20)
    data = pd.DataFrame({"when": when, "x": range(100), "y": [0, 1] * 50})
    parts = split_rows(data, config(split="time", split_column="when"))
    assert len(parts.test) == 20
    assert not parts.warnings


def test_time_split_warns_when_the_share_is_far_from_20_percent():
    # Only one edge keeps both parts: 60 rows then 40 rows, so the test share is 40%.
    when = pd.to_datetime(["2024-01-01"] * 60 + ["2024-01-02"] * 40)
    data = pd.DataFrame({"when": when, "x": range(100), "y": [0, 1] * 50})
    parts = split_rows(data, config(split="time", split_column="when"))
    assert len(parts.test) == 40
    assert len(parts.train) > 0
    assert any("40%" in warning for warning in parts.warnings)


def test_time_split_with_one_timestamp_stops():
    data = pd.DataFrame({"when": pd.to_datetime(["2024-01-01"] * 50), "x": range(50)})
    data["y"] = [0, 1] * 25
    with pytest.raises(SplitError, match="different times"):
        split_rows(data, config(split="time", split_column="when"))


def test_group_split_warns_when_the_share_is_far_from_20_percent():
    # One huge customer with 300 of 324 rows: whichever part gets it is far from 20%.
    data = grouped(n_groups=12, rows_per_group=2)
    big = pd.DataFrame({"customer": ["big"] * 300, "x": 0.0, "y": [0, 1] * 150})
    data = pd.concat([data, big], ignore_index=True)
    parts = split_rows(
        data, config(problem_type="regression", split="group", split_column="customer")
    )
    share = len(parts.test) / len(data)
    assert share < 0.10 or share > 0.30
    assert any(f"{share:.0%}" in warning for warning in parts.warnings)


# ---------- clear stops ----------


def test_rare_class_stops_with_a_clear_message():
    data = classes(n=100)
    data.loc[:2, "y"] = 2  # class 2 has only 3 rows
    with pytest.raises(SplitError) as error:
        split_rows(data, config(problem_type="multiclass"))
    message = str(error.value)
    assert "'2'" in message and "3 rows" in message and "merge" in message.lower()


def test_class_large_enough_for_the_split_but_not_the_folds_stops():
    data = classes(n=100)
    data.loc[:5, "y"] = 2  # 6 rows: one goes to the test set, 5 are too few for 5 folds
    with pytest.raises(SplitError, match="(?i)merge"):
        split_rows(data, config(problem_type="multiclass"))


def test_binary_with_three_classes_stops():
    data = classes(n=90)
    data.loc[:29, "y"] = 2
    with pytest.raises(SplitError, match="exactly 2"):
        split_rows(data, config())


def test_regression_needs_a_numeric_target():
    data = pd.DataFrame({"x": range(50), "y": ["a", "b"] * 25})
    with pytest.raises(SplitError, match="numeric"):
        split_rows(data, config(problem_type="regression", split="random"))


def test_missing_values_in_the_split_column_stop():
    data = grouped()
    data.loc[3, "customer"] = np.nan
    with pytest.raises(SplitError, match="missing"):
        split_rows(data, config(split="group", split_column="customer"))


def test_unknown_split_column_stops():
    with pytest.raises(SplitError, match="not_there"):
        split_rows(grouped(), config(split="group", split_column="not_there"))


def test_time_column_must_be_a_date_or_number():
    data = dated()
    data["when"] = data["when"].dt.strftime("%B").astype("str")  # month names: text
    with pytest.raises(SplitError, match="date or a number"):
        split_rows(data, config(split="time", split_column="when"))


def test_too_few_groups_stop():
    with pytest.raises(SplitError, match="groups"):
        cfg = config(problem_type="regression", split="group", split_column="customer")
        split_rows(grouped(n_groups=4), cfg)


def test_split_config_checks_the_combination():
    with pytest.raises(ValidationError, match="split_column"):
        config(split="group")
    with pytest.raises(ValidationError, match="classification"):
        config(problem_type="regression", split="stratified")
    with pytest.raises(ValidationError, match="only used"):
        config(split="random", split_column="x")


# ---------- folds ----------


def test_n_folds_is_3_above_100000_rows():
    assert n_folds(100_000) == 5
    assert n_folds(100_001) == 3


@pytest.mark.parametrize(("make", "changes"), ALL_SPLITS[:3])
def test_each_training_row_is_validated_exactly_once(make, changes):
    data = make()
    cfg = config(**changes)
    train = data.loc[split_rows(data, cfg).train]
    folds = make_folds(train, cfg).folds
    assert len(folds) == 5
    valid = [row for fold in folds for row in fold.valid]
    assert sorted(valid) == sorted(train.index)
    for fold in folds:
        assert set(fold.train).isdisjoint(fold.valid)


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_no_group_is_in_both_parts_of_any_fold(problem_type):
    data = grouped()
    cfg = config(problem_type=problem_type, split="group", split_column="customer")
    train = data.loc[split_rows(data, cfg).train]
    for fold in make_folds(train, cfg).folds:
        train_groups = set(train.loc[fold.train, "customer"])
        assert train_groups.isdisjoint(set(train.loc[fold.valid, "customer"]))


def test_time_folds_never_split_a_timestamp():
    data = dated()
    cfg = config(split="time", split_column="when")
    train = data.loc[split_rows(data, cfg).train]
    for fold in make_folds(train, cfg).folds:
        train_times = train.loc[fold.train, "when"]
        valid_times = train.loc[fold.valid, "when"]
        assert train_times.max() < valid_times.min()


def test_binary_fold_without_both_classes_in_validation_stops():
    # 60 days: the training part has 48 days, and the time folds validate on 8 days each.
    # Days 9 to 24 have only class 0, so the first two folds validate on one class.
    data = dated(n_days=60, rows_per_day=5)
    data.loc[(data["when"] >= "2024-01-09") & (data["when"] < "2024-01-25"), "y"] = 0
    cfg = config(split="time", split_column="when")
    train = data.loc[split_rows(data, cfg).train]
    with pytest.raises(SplitError, match="validation"):
        make_folds(train, cfg)


def test_multiclass_fold_without_a_class_in_validation_only_warns():
    data = dated(n_days=60, rows_per_day=5)
    data["y"] = np.where(data["y"] == 1, "b", "a")
    # class "c" appears early (so every fold trains on it) but never later
    early = data.index[data["when"] < "2024-01-05"]
    data.loc[early, "y"] = "c"
    late = data.index[data["when"] >= "2024-02-20"][:8]
    data.loc[late, "y"] = "c"
    cfg = config(problem_type="multiclass", split="time", split_column="when")
    train = data.loc[split_rows(data, cfg).train]
    plan = make_folds(train, cfg)
    assert any("'c'" in warning and "validation" in warning for warning in plan.warnings)


# ---------- the same seed gives the same split ----------


@pytest.mark.parametrize(("make", "changes"), ALL_SPLITS)
def test_same_seed_gives_the_same_split_and_folds(make, changes):
    data = make()
    first = split_rows(data, config(**changes))
    second = split_rows(data, config(**changes))
    assert first.train == second.train and first.test == second.test
    train = data.loc[first.train]
    assert make_folds(train, config(**changes)).folds == make_folds(train, config(**changes)).folds


@pytest.mark.parametrize(("make", "changes"), ALL_SPLITS[:3])
def test_another_seed_gives_another_split(make, changes):
    data = make()
    first = split_rows(data, config(**changes, seed=1))
    second = split_rows(data, config(**changes, seed=2))
    assert set(first.test) != set(second.test)


# ---------- saving ----------


def test_save_split_writes_train_folds_and_info_but_returns_no_test_rows(tmp_path):
    data = classes()
    result = save_split(tmp_path, data, config(seed=7))
    info = json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))
    assert info["seed"] == 7
    assert info["rows_test"] == len(data) - len(result.train)
    assert set(info["test_rows"]).isdisjoint(result.train.index)
    assert not hasattr(result, "test")
    pd.testing.assert_frame_equal(load_train(tmp_path), result.train)
    assert load_folds(tmp_path) == result.folds


def test_folds_are_made_once_and_never_overwritten(tmp_path):
    save_split(tmp_path, classes(), config(seed=1))
    with pytest.raises(SplitError, match="already"):
        save_split(tmp_path, classes(), config(seed=2))


def test_group_column_is_saved_as_not_a_feature(tmp_path):
    save_split(tmp_path, grouped(), config(split="group", split_column="customer"))
    info = json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))
    assert info["not_features"] == ["customer"]


def test_saved_row_numbers_survive_a_round_trip(tmp_path):
    data = classes().iloc[5:]  # row numbers start at 5, as after cleaning removed rows
    result = save_split(tmp_path, data, config())
    assert set(load_train(tmp_path).index) <= set(data.index)
    assert load_train(tmp_path).index.name == "row"
    assert all(set(f.train) | set(f.valid) <= set(result.train.index) for f in result.folds)
