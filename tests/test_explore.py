import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.data.explore import ExploreError, explore_file, guess_problem_type


def explore(path, target="y", **options):
    return explore_file(
        path,
        target,
        seed=0,
        max_mb=10,
        max_rows=10_000,
        artifacts_dir=path.parent / "out",
        **options,
    )


@pytest.fixture
def orders_csv(tmp_path):
    """Orders with an ID column. Some orders are equal apart from their ID."""
    rng = np.random.default_rng(0)
    n = 200
    frame = pd.DataFrame(
        {
            "order_id": [f"ORD{i:05d}" for i in range(n)],
            "amount": rng.integers(1, 5, size=n),
            "city": rng.choice(["Pune", "Goa"], size=n),
            "y": rng.choice(["yes", "no"], size=n),
        }
    )
    path = tmp_path / "orders.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0, 1, 1, 0], "binary"),
        (["a", "b", "c", "a"], "multiclass"),
        ([1, 2, 3, 4, 5, 1], "multiclass"),
        ([0.5, 1.7, 2.2, 3.9, 8.1], "regression"),
        (list(range(50)), "regression"),
    ],
)
def test_problem_type_is_guessed(values, expected):
    assert guess_problem_type(pd.Series(values)) == expected


def test_order_is_clean_then_split_then_checks_on_training_rows(orders_csv):
    result = explore(orders_csv)
    run = result.run_dir
    for name in [
        "cleaning_plan.json",
        "profile.json",
        "split.json",
        "folds.json",
        "train.parquet",
        "leakage.json",
    ]:
        assert (run / name).is_file()
    assert (run / "eda" / "eda.json").is_file()
    assert result.eda.rows == result.split.rows_train
    assert not (run / "locked" / "opened.json").exists()


def test_duplicates_apart_from_the_id_are_counted_but_kept(orders_csv):
    # amount (4 values) x city (2) x y (2) = 16 combinations for 200 rows: many repeats
    result = explore(orders_csv)
    warning = next(w for w in result.warnings if "ID columns (order_id)" in w)
    assert "kept" in warning
    assert result.rows_cleaned == result.rows_loaded == 200


def test_unknown_target_gives_a_clear_error(orders_csv):
    with pytest.raises(ExploreError, match="not a column"):
        explore(orders_csv, target="nope")


def test_bad_split_settings_give_a_clear_error(orders_csv):
    with pytest.raises(ExploreError, match="split_column"):
        explore(orders_csv, split="group")


def test_group_split_marks_the_group_column(tmp_path):
    rng = np.random.default_rng(1)
    customer = np.repeat(np.arange(40), 5)
    frame = pd.DataFrame(
        {"customer": customer, "x": rng.normal(size=200), "y": rng.normal(size=200)}
    )
    path = tmp_path / "g.csv"
    frame.to_csv(path, index=False)
    result = explore(path, split="group", split_column="customer")
    saved = json.loads((result.run_dir / "split.json").read_text(encoding="utf-8"))
    assert saved["not_features"] == ["customer"]
    assert "customer" not in result.leakage.single_column_scores


def test_the_clock_hook_runs_right_after_the_split(orders_csv):
    seen = {}

    def after_split():
        run = next((orders_csv.parent / "out" / "runs").iterdir())
        seen["split"] = (run / "split.json").is_file() and (run / "train.parquet").is_file()
        seen["leakage"] = (run / "leakage.json").exists()

    explore(orders_csv, after_split=after_split)
    assert seen == {"split": True, "leakage": False}  # before the leakage checks and EDA
