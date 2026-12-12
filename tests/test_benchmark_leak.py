"""Phase 5: the Bike Sharing leak (casual + registered = count) is caught automatically."""

import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.runner import leaks_caught
from automl_agent.ml.train_run import DecisionsNeeded, train_file
from automl_agent.schemas import PipelinePlan


def bike_data(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Hourly rentals. count = casual + registered, as in the Kaggle data."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2011-01-01", periods=n, freq="h")
    temp = rng.uniform(0, 35, n).round(2)
    hour = times.hour.to_numpy()
    casual = rng.poisson(5 + temp / 3)
    registered = rng.poisson(20 + 10 * ((hour >= 7) & (hour <= 19)) + temp / 2)
    return pd.DataFrame(
        {
            "datetime": times.strftime("%Y-%m-%d %H:%M:%S"),
            "temp": temp,
            "humidity": rng.integers(20, 100, n),
            "casual": casual,
            "registered": registered,
            "count": casual + registered,
        }
    )


@pytest.fixture
def bike_csv(tmp_path):
    path = tmp_path / "bike.csv"
    bike_data().to_csv(path, index=False)
    return path


def train(path, tmp_path, **options):
    return train_file(
        path,
        "count",
        seed=1,
        max_mb=10,
        max_rows=10_000,
        time_limit_seconds=600,
        plan=PipelinePlan(models=["linear"], rationale="test"),
        problem_type="regression",
        split="time",
        split_column="datetime",
        metric="rmsle",
        artifacts_dir=tmp_path / "out",
        **options,
    )


@pytest.mark.slow
def test_normal_mode_asks_about_casual_and_registered(bike_csv, tmp_path):
    with pytest.raises(DecisionsNeeded) as needed:
        train(bike_csv, tmp_path)
    assert {"casual", "registered"} <= set(needed.value.leak_columns)


@pytest.mark.slow
def test_benchmark_mode_drops_them_and_logs_it(bike_csv, tmp_path):
    result = train(bike_csv, tmp_path, auto_drop_asked=True)
    assert {"casual", "registered"} <= set(result.dropped)
    assert "casual" not in result.recipe.input_columns
    assert "registered" not in result.recipe.input_columns
    decisions = json.loads((result.run_dir / "leak_decisions.json").read_text())
    assert decisions["decided_by"].startswith("benchmark")
    assert {"casual", "registered"} <= set(decisions["drop"])


def test_expected_leaks_are_only_checked_never_used_to_drop():
    dataset = Dataset(
        name="bike",
        source="kaggle_competition",
        ref="bike-sharing-demand",
        file="train.csv",
        target="count",
        problem_type="regression",
        metric="rmsle",
        split="time",
        split_column="datetime",
        what_it_tests="leak",
        licence="test",
        expected_leaks=["casual", "registered"],
        batch=2,
    )
    found = {"casual": "leak marked 'ask': ...", "registered": "leak marked 'ask': ..."}
    assert leaks_caught(dataset, found) == "yes"
    assert leaks_caught(dataset, {"casual": "leak: ..."}) == "no"
