import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.data import eda as eda_module
from automl_agent.data.eda import MAX_COLUMN_PLOTS, plot_sample, run_eda
from automl_agent.data.splitter import save_split, split_rows
from automl_agent.schemas import SplitConfig

N = 300


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    columns = {f"num_{i}": rng.normal(size=N) for i in range(15)}
    columns["city"] = pd.Series(rng.choice(["Pune", "Delhi", "Goa"], size=N), dtype="str")
    columns["price $x^2$"] = rng.lognormal(size=N)  # "$" must not break the plot titles
    columns["when"] = pd.date_range("2024-01-01", periods=N, freq="D")
    frame = pd.DataFrame(columns)
    frame.loc[:40, "num_0"] = np.nan
    frame["y"] = (frame["num_1"] + rng.normal(size=N) > 0).astype(int)
    return frame


def explore(data: pd.DataFrame, tmp_path, problem_type="binary"):
    split = "stratified" if problem_type != "regression" else "random"
    cfg = SplitConfig(target="y", problem_type=problem_type, split=split, seed=0)
    result = save_split(tmp_path / "run", data, cfg)
    scores = {c: float(i) for i, c in enumerate(data.columns.drop("y"))}
    summary = run_eda(
        result.train, "y", problem_type, tmp_path / "run" / "eda", column_scores=scores
    )
    return result, summary


@pytest.mark.slow
def test_plots_and_numbers_are_saved(data, tmp_path):
    result, summary = explore(data, tmp_path)
    eda = tmp_path / "run" / "eda"
    saved = json.loads((eda / "eda.json").read_text(encoding="utf-8"))
    assert saved["made_from"] == "training data only"
    assert saved["rows"] == len(result.train)
    for name in ["target.png", "missing.png", "correlations.png"]:
        assert (eda / name).is_file()
    assert saved["missing_pct"]["num_0"] > 0
    assert saved["target_correlations"][0]["column"] == "num_1"
    assert saved["class_balance"]["smallest_share"] > 0.3
    assert set(saved["plots"]) == {p.name for p in eda.glob("*.png")}


@pytest.mark.slow
def test_at_most_12_column_plots_chosen_by_score(data, tmp_path):
    _, summary = explore(data, tmp_path)
    column_plots = sorted((tmp_path / "run" / "eda").glob("column_*.png"))
    assert len(column_plots) == MAX_COLUMN_PLOTS == 12
    # The last column ("when") has the highest score, so it gets the first plot.
    assert summary.plots["column_01.png"] == "when"


@pytest.mark.slow
def test_eda_uses_training_rows_only(data, tmp_path):
    # A marker value placed only in rows that end in the test set never reaches the EDA.
    cfg = SplitConfig(target="y", problem_type="binary", split="stratified", seed=0)
    test_rows = split_rows(data, cfg).test
    data.loc[test_rows, "num_2"] = 999_999.0
    _, summary = explore(data, tmp_path)
    assert summary.rows == N - len(test_rows)
    assert summary.number_ranges["num_2"][1] < 999_999
    assert "999999" not in (tmp_path / "run" / "eda" / "eda.json").read_text(encoding="utf-8")


@pytest.mark.slow
def test_small_class_share_gives_a_warning(data, tmp_path):
    data["y"] = (np.arange(N) % 10 == 0).astype(int)  # 10% ones
    _, summary = explore(data, tmp_path)
    assert any("10%" in warning for warning in summary.warnings)


@pytest.mark.slow
def test_regression_target_is_described(data, tmp_path):
    data["y"] = data["num_1"] * 3 + 10
    _, summary = explore(data, tmp_path, problem_type="regression")
    assert summary.class_balance is None
    assert summary.target["median"] == pytest.approx(data["y"].median(), rel=0.2)
    assert summary.outliers["price $x^2$"] > 0


@pytest.mark.slow
def test_large_data_is_plotted_from_a_sample_and_described_from_all_rows(
    data, tmp_path, monkeypatch
):
    monkeypatch.setattr(eda_module, "MAX_PLOT_ROWS", 100)  # stands for 50,000
    result, summary = explore(data, tmp_path)
    assert summary.plot_rows == 100
    assert summary.rows == len(result.train)  # the numbers use every training row
    saved = json.loads((tmp_path / "run" / "eda" / "eda.json").read_text(encoding="utf-8"))
    assert saved["plot_rows"] == 100


def test_the_plot_sample_is_the_same_every_time_and_small_data_is_kept(data, monkeypatch):
    monkeypatch.setattr(eda_module, "MAX_PLOT_ROWS", 100)
    first, second = plot_sample(data), plot_sample(data)
    assert len(first) == 100 and first.index.equals(second.index)
    small = data.head(80)
    assert plot_sample(small) is small  # 80 rows: all of them


def test_the_limit_is_50000_rows():
    assert eda_module.MAX_PLOT_ROWS == 50_000
