"""Phase 5: both tools get the same rows, columns, metric and time limit, and AutoGluon
never sees the test rows while it trains. AutoGluon itself is replaced by a fake that
runs in this environment and records what it was given."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl_agent.benchmark import datasets as datasets_module
from automl_agent.benchmark import runner
from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.results import read_results
from automl_agent.schemas import PipelinePlan

TARGET = "bought"


def shop_dataset(name: str = "shop") -> Dataset:
    return Dataset(
        name=name,
        source="kaggle_dataset",
        ref="someone/shop",
        file="shop.csv",
        target=TARGET,
        problem_type="binary",
        positive_label="1",
        metric="roc_auc",
        split="stratified",
        what_it_tests="test",
        licence="made up",
        batch=1,
    )


def shop_data(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """An ID column, honest features, and a column that gives the answer away."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=0.8, size=n) > 0).astype(int)
    return pd.DataFrame(
        {
            "order_id": [f"O{i:05d}" for i in range(n)],
            "x": x.round(4),
            "city": rng.choice(["Pune", "Goa", "Delhi"], n),
            "refund_code": (y * 10 + rng.integers(0, 3, n)).astype(int),  # predicts alone
            TARGET: y,
        }
    )


class FakeAutoGluon:
    """Writes what AutoGluon would write. The 'model' is the training class shares."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, step: str, spec_file: Path, log_file: Path, timeout: float) -> None:
        spec = json.loads(Path(spec_file).read_text(encoding="utf-8"))
        test_file = Path(spec["test_features_file"])
        call = {"step": step, "spec": spec, "test_features_existed": test_file.exists()}
        self.calls.append(call)
        if step == "fit":
            train = pd.read_parquet(spec["train_file"])
            call["train_index"] = list(train.index)
            call["train_columns"] = list(train.columns)
            Path(spec["model_dir"]).mkdir()
            shares = train[spec["target"]].value_counts(normalize=True).sort_index()
            (Path(spec["model_dir"]) / "shares.json").write_text(json.dumps(shares.tolist()))
            info = {
                "autogluon_version": "fake",
                "best_model": "Fake",
                "val_score": 0.5,
                "seed_setting": "fake",
            }
            Path(spec["fit_info_file"]).write_text(json.dumps(info))
        else:
            features = pd.read_parquet(test_file)
            call["test_columns"] = list(features.columns)
            shares = json.loads((Path(spec["model_dir"]) / "shares.json").read_text())
            pred = pd.DataFrame(index=features.index)
            pred["predicted"] = int(np.argmax(shares))
            for code, share in enumerate(shares):
                pred[f"p{code}"] = share
            pred.to_parquet(spec["predictions_file"])


@pytest.fixture(scope="module")
def benchmark_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bench")
    fake = FakeAutoGluon()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets_module, "DATA_DIR", folder / "data")
        patch.setattr(runner, "DEFAULT_PLAN", PipelinePlan(models=["linear"], rationale="test"))
        dataset = shop_dataset()
        dataset.files_dir.mkdir(parents=True)
        shop_data().to_csv(dataset.csv, index=False)
        settings = runner.BenchmarkSettings(
            our_seeds=[1],
            ag_seeds=[1, 2],
            minutes=1,
            max_mb=10,
            max_rows=10_000,
            n_trials=2,
            results_file=folder / "results.csv",
            artifacts=folder / "artifacts",
            lock_file=folder / "artifacts" / "lock",
            free_memory=lambda: 10**12,  # plenty: the memory check has its own test
        )
        runner.run_benchmark([dataset], settings, step_runner=fake, log=lambda m: None)
        rows = read_results(settings.results_file)
        calls_after_first = len(fake.calls)
        runner.run_benchmark([dataset], settings, step_runner=fake, log=lambda m: None)
        rows_after_resume = read_results(settings.results_file)
        # Phase 12 later: our seed 2 runs, on the same rows AutoGluon seed 2 had.
        settings.our_seeds = [1, 2]
        runner.run_benchmark([dataset], settings, step_runner=fake, log=lambda m: None)
    return {
        "rows": rows[rows["seed"] == 1],
        "seed_2_rows": rows[rows["seed"] == 2],
        "rows_later": read_results(settings.results_file),
        "rows_after_resume": rows_after_resume,
        "fake": fake,
        "calls_after_first": calls_after_first,
        "settings": settings,
    }


def by_tool(rows: pd.DataFrame) -> dict[str, dict]:
    return {r["tool"]: r for _, r in rows.iterrows()}


def test_both_runs_finish_with_one_row_each(benchmark_run):
    rows = benchmark_run["rows"]
    assert sorted(rows["tool"]) == ["autogluon", "ours"]
    assert set(rows["status"]) == {"ok"}, rows["error"].tolist()


def test_same_rows_for_both_tools(benchmark_run):
    rows = by_tool(benchmark_run["rows"])
    ours, ag = rows["ours"], rows["autogluon"]
    assert ours["train_rows_hash"] == ag["train_rows_hash"]
    assert ours["test_rows_hash"] == ag["test_rows_hash"]
    our_train = pd.read_parquet(Path(ours["run_dir"]) / "train.parquet")
    fit = benchmark_run["fake"].calls[0]
    assert fit["train_index"] == list(our_train.index)


def test_autogluon_never_trains_on_test_rows(benchmark_run):
    rows = by_tool(benchmark_run["rows"])
    split = json.loads((Path(rows["autogluon"]["run_dir"]) / "split.json").read_text())
    fit = benchmark_run["fake"].calls[0]
    assert fit["step"] == "fit"
    assert not set(fit["train_index"]) & set(split["test_rows"])
    assert fit["test_features_existed"] is False  # the test rows did not exist yet


def test_test_features_have_no_target(benchmark_run):
    predict = benchmark_run["fake"].calls[1]
    assert predict["step"] == "predict"
    assert TARGET not in predict["test_columns"]


def test_same_dropped_columns_for_both_tools(benchmark_run):
    rows = by_tool(benchmark_run["rows"])
    dropped = json.loads(rows["ours"]["dropped_columns"])
    assert dropped == json.loads(rows["autogluon"]["dropped_columns"])
    assert "order_id" in dropped  # ID
    assert "refund_code" in dropped  # leak marked "ask", dropped automatically
    assert json.loads(rows["ours"]["ask_columns_dropped"]) == ["refund_code"]
    fit = benchmark_run["fake"].calls[0]
    assert "order_id" not in fit["train_columns"]
    assert "refund_code" not in fit["train_columns"]
    our_recipe = json.loads(
        (Path(rows["ours"]["run_dir"]) / "training" / "results.json").read_text()
    )["recipe"]
    assert "refund_code" not in our_recipe["input_columns"]


def test_ask_columns_are_logged_as_dropped_by_the_benchmark(benchmark_run):
    run_dir = Path(by_tool(benchmark_run["rows"])["ours"]["run_dir"])
    decisions = json.loads((run_dir / "leak_decisions.json").read_text())
    assert decisions["drop"] == ["refund_code"]
    assert decisions["decided_by"].startswith("benchmark")


def test_same_metric_and_time_limit_and_preset_recorded(benchmark_run):
    rows = by_tool(benchmark_run["rows"])
    spec = benchmark_run["fake"].calls[0]["spec"]
    our_run = json.loads((Path(rows["ours"]["run_dir"]) / "run.json").read_text())
    assert spec["metric"] == "roc_auc" == rows["ours"]["metric"] == rows["autogluon"]["metric"]
    assert spec["time_limit"] == our_run["time_limit_seconds"] == 60
    assert rows["autogluon"]["preset"] == "best_quality"
    assert spec["preset"] == "best_quality"


def test_autogluon_test_set_opened_once_and_dummy_matches(benchmark_run):
    rows = by_tool(benchmark_run["rows"])
    assert (Path(rows["autogluon"]["run_dir"]) / "locked" / "opened.json").is_file()
    assert rows["ours"]["dummy_score"] == pytest.approx(rows["autogluon"]["dummy_score"])
    # The fake predicts class shares only, so it scores like the dummy.
    assert rows["autogluon"]["score"] == pytest.approx(0.5)


def test_a_second_start_skips_finished_runs(benchmark_run):
    assert len(benchmark_run["rows_after_resume"]) == 4
    assert len(benchmark_run["fake"].calls) == benchmark_run["calls_after_first"]


def test_other_tool_gets_no_test_rows_before_its_model_is_saved(tmp_path):
    from automl_agent.data.splitter import save_split
    from automl_agent.ml.final_test import FinalTestError, open_for_other_tool
    from automl_agent.schemas import SplitConfig

    data = shop_data(100)
    config = SplitConfig(target=TARGET, problem_type="binary", split="stratified", seed=1)
    save_split(tmp_path, data, config)
    with pytest.raises(FinalTestError, match="must be saved"):
        open_for_other_tool(tmp_path, tmp_path / "no_model", TARGET)
    assert not (tmp_path / "locked" / "opened.json").exists()  # still unopened
    (tmp_path / "model").mkdir()
    features, target = open_for_other_tool(tmp_path, tmp_path / "model", TARGET)
    assert TARGET not in features.columns and len(features) == len(target) == 20


def test_benchmark_mode_skips_shap_and_the_report_but_keeps_scores(benchmark_run):
    run_dir = Path(by_tool(benchmark_run["rows"])["ours"]["run_dir"])
    assert (run_dir / "test" / "scores.json").is_file()
    for skipped in ("explain.json", "error_groups.json", "threshold_table.json", "report.html"):
        assert not (run_dir / skipped).exists(), skipped
    assert json.loads((run_dir / "run.json").read_text())["full_report"] is False


def test_our_seed_2_is_marked_for_phase_12_and_autogluon_still_runs(benchmark_run):
    rows = by_tool(benchmark_run["seed_2_rows"])
    assert rows["ours"]["status"] == "deferred"
    assert "Phase 12" in rows["ours"]["error"]
    assert rows["autogluon"]["status"] == "ok", rows["autogluon"]["error"]
    dropped = json.loads(rows["autogluon"]["dropped_columns"])
    assert {"order_id", "refund_code"} <= set(dropped)  # the same rules as our runs


def test_our_seed_2_later_gets_the_same_rows_as_autogluon_seed_2(benchmark_run):
    later = benchmark_run["rows_later"]
    seed_2 = later[later["seed"] == 2]
    ours = seed_2[seed_2["tool"] == "ours"].iloc[-1]
    ag = seed_2[seed_2["tool"] == "autogluon"].iloc[-1]
    assert ours["status"] == "ok"
    assert ours["test_rows_hash"] == ag["test_rows_hash"]
    assert ours["train_rows_hash"] == ag["train_rows_hash"]
    assert ours["dropped_columns"] == ag["dropped_columns"]


def test_time_limit_rule():
    assert runner.rule_minutes(19_999) == 5
    assert runner.rule_minutes(20_000) == 10


def test_real_seconds_of_both_tools_are_recorded(benchmark_run):
    rows = by_tool(benchmark_run["rows"])
    ours, ag = rows["ours"], rows["autogluon"]
    assert ours["limit_kind"] == "firm, from the split"
    # Our clock starts after loading, cleaning and the split, like AutoGluon's.
    run = json.loads((Path(ours["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert ours["tool_seconds"] == run["seconds_on_clock"]
    assert run["seconds_before_clock"] > 0
    assert 0 < ours["tool_seconds"] < ours["seconds"]
    assert ag["limit_kind"] == "AutoGluon's own"
    assert 0 < ag["tool_seconds"] <= ag["seconds"]  # only its fit and predict steps
    for row in (ours, ag):
        assert row["over_limit"] == "no"
        assert row["tool_seconds"] <= 1.1 * row["time_limit_seconds"]


def busy(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_a_short_step_is_timed_to_the_millisecond():
    """Bug: time.monotonic moves only every 15.6 ms on Windows, and rows were rounded to
    0.1 s, so a quick AutoGluon step was recorded as 0.0 seconds."""
    timer = runner.StepTimer(lambda *args: busy(0.003))
    timer("fit", Path("spec.json"), Path("fit.log"), 10)
    assert 0.002 < timer.seconds < 0.5
    row = {"time_limit_seconds": 60}
    runner._finish_row(row, time.perf_counter() - 1, timer.seconds)
    assert 0.002 <= row["tool_seconds"] < row["seconds"]
    assert row["over_limit"] == "no"


@pytest.mark.slow
def test_a_dataset_without_enough_memory_is_skipped_and_the_others_go_on(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_module, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(runner, "DEFAULT_PLAN", PipelinePlan(models=["linear"], rationale="t"))
    big, small = shop_dataset("big"), shop_dataset("small")
    for dataset in (big, small):
        dataset.files_dir.mkdir(parents=True)
        shop_data().to_csv(dataset.csv, index=False)
    free = iter([1024**3, 10**12])  # 1 GB free before "big", plenty before "small"
    fake = FakeAutoGluon()
    settings = runner.BenchmarkSettings(
        our_seeds=[1],
        ag_seeds=[1],
        minutes=1,
        max_mb=10,
        max_rows=10_000,
        n_trials=2,
        results_file=tmp_path / "results.csv",
        artifacts=tmp_path / "artifacts",
        lock_file=tmp_path / "lock",
        free_memory=lambda: next(free),
    )
    said = []
    skipped = runner.run_benchmark([big, small], settings, step_runner=fake, log=said.append)
    assert skipped == ["big"]
    rows = read_results(settings.results_file)
    assert set(rows["dataset"]) == {"small"}  # no row, not even a sampled one, for "big"
    assert sorted(rows["tool"]) == ["autogluon", "ours"]
    assert any(m.startswith("SKIPPED: big") and "not sampled" in m for m in said)
    assert said[-1] == "Skipped for lack of free memory (no rows sampled): big"
    assert not settings.lock_file.exists()  # the lock is given back
