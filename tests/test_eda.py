import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.data.eda import MAX_COLUMN_PLOTS, run_eda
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


def test_at_most_12_column_plots_chosen_by_score(data, tmp_path):
    _, summary = explore(data, tmp_path)
    column_plots = sorted((tmp_path / "run" / "eda").glob("column_*.png"))
    assert len(column_plots) == MAX_COLUMN_PLOTS == 12
    # The last column ("when") has the highest score, so it gets the first plot.
    assert summary.plots["column_01.png"] == "when"


def test_eda_uses_training_rows_only(data, tmp_path):
    # A marker value placed only in rows that end in the test set never reaches the EDA.
    cfg = SplitConfig(target="y", problem_type="binary", split="stratified", seed=0)
    test_rows = split_rows(data, cfg).test
    data.loc[test_rows, "num_2"] = 999_999.0
    _, summary = explore(data, tmp_path)
    assert summary.rows == N - len(test_rows)
    assert summary.number_ranges["num_2"][1] < 999_999
    assert "999999" not in (tmp_path / "run" / "eda" / "eda.json").read_text(encoding="utf-8")


def test_small_class_share_gives_a_warning(data, tmp_path):
    data["y"] = (np.arange(N) % 10 == 0).astype(int)  # 10% ones
    _, summary = explore(data, tmp_path)
    assert any("10%" in warning for warning in summary.warnings)


def test_regression_target_is_described(data, tmp_path):
    data["y"] = data["num_1"] * 3 + 10
    _, summary = explore(data, tmp_path, problem_type="regression")
    assert summary.class_balance is None
    assert summary.target["median"] == pytest.approx(data["y"].median(), rel=0.2)
    assert summary.outliers["price $x^2$"] > 0
