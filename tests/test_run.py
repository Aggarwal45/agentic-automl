"""Phase 4 from a CSV file to a saved model and a report, with the rules of section 4 checked."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from automl_agent.data.explore import explore_file
from automl_agent.ml import evaluator, report, run
from automl_agent.ml.final_test import FinalTestError, run_final_test
from automl_agent.ml.run import RunError, finish_run
from automl_agent.schemas import PipelinePlan
from tests.conftest import POSITIVE

SRC = Path(__file__).parent.parent / "src" / "automl_agent"


def read(folder: Path, name: str):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def forbid_test_set(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the test set was opened again")

    monkeypatch.setattr(evaluator, "open_test_set", forbidden)


# ---------- the order: choose and save, then test once ----------


def test_the_winner_is_saved_before_the_test_set_is_opened(finished_run):
    assert finished_run.open_calls == [{"winner_saved": True, "model_saved": True}]
    winner = read(finished_run.run_dir, "winner.json")
    assert winner["model"] in {"linear", "lightgbm"}
    assert {"params", "threshold", "model_sha256", "seed"} <= set(winner)


def test_the_test_set_was_opened_exactly_once(finished_run):
    assert len(finished_run.open_calls) == 1
    assert (finished_run.run_dir / "locked" / "opened.json").is_file()
    assert read(finished_run.run_dir, "run.json")["stage"] == "done"


def test_the_threshold_search_sees_only_training_rows_and_comes_before_the_test(finished_run):
    [call] = finished_run.threshold_calls
    split = read(finished_run.run_dir, "split.json")
    train_rows = set(pd.read_parquet(finished_run.run_dir / "train.parquet").index)
    assert not call["test_was_opened"]
    assert set(call["rows"]) == train_rows  # out-of-fold rows: every training row once
    assert not set(call["rows"]) & set(split["test_rows"])
    details = read(finished_run.run_dir, "winner.json")["threshold_details"]
    assert details["searched"] is True  # the metric is F1


def test_only_the_tuned_top_two_models_and_the_reason_are_saved(finished_run):
    tuning = read(finished_run.run_dir, "tuning/results.json")
    assert {t["model"] for t in tuning} == {"linear", "lightgbm"}  # never the dummy
    assert all(len(t["trials"]) == 3 for t in tuning)
    assert read(finished_run.run_dir, "winner.json")["reason"]


def test_predictions_keep_original_labels_and_every_test_row(finished_run):
    pred = pd.read_parquet(finished_run.run_dir / "test" / "predictions.parquet")
    split = read(finished_run.run_dir, "split.json")
    assert sorted(pred.index) == sorted(split["test_rows"])
    assert set(pred["actual"]) == {POSITIVE, "stayed"}
    assert set(pred["predicted"]) <= {POSITIVE, "stayed"}
    assert "sensitive:city" in pred.columns


def test_everything_for_reuse_is_exported(finished_run):
    folder = finished_run.run_dir
    for name in [
        "model.joblib",
        "cleaning_plan.json",
        "task.json",
        "pipeline_plan.json",
        "columns.json",
        "versions.json",
        "winner.json",
        "test/scores.json",
        "explain.json",
        "error_groups.json",
        "fairness.json",
        "report.html",
    ]:
        assert (folder / name).is_file(), name
    assert read(folder, "versions.json")["scikit-learn"]
    assert read(folder, "report_problems.json") == []


def test_test_scores_have_a_range_extras_and_the_simple_guess(finished_run):
    scores = read(finished_run.run_dir, "test/scores.json")
    low, high = scores["interval"]
    assert low <= scores["shown"] <= high
    assert set(scores["extra"]) == {"roc_auc", "accuracy"}  # F1 is the main metric
    assert len(scores["confusion"]) == 2
    assert scores["dummy_shown"] is not None


# ---------- a failing step never stops the run, and the report can be built again ----------


def test_a_failing_chart_is_listed_and_the_report_is_still_written(run_copy, monkeypatch):
    forbid_test_set(monkeypatch)

    def broken(data):
        raise RuntimeError("no fonts")

    monkeypatch.setattr(report, "_chart_importance", broken)
    problems, path = finish_run(run_copy)
    assert problems == ["chart 'importance': RuntimeError: no fonts"]
    html = path.read_text(encoding="utf-8")
    assert "could not be made" in html and "no fonts" in html

    monkeypatch.undo()
    forbid_test_set(monkeypatch)
    problems, path = finish_run(run_copy)
    assert problems == []
    assert "could not be made" not in path.read_text(encoding="utf-8")


def test_a_failed_step_is_made_again_later_without_opening_the_test_set(run_copy, monkeypatch):
    forbid_test_set(monkeypatch)
    (run_copy / "explain.json").unlink()
    (run_copy / "report.html").unlink()

    def broken(context):
        raise ValueError("SHAP broke")

    monkeypatch.setattr(run, "_make_importance", broken)
    problems, path = finish_run(run_copy)
    assert problems == ["importance (SHAP): ValueError: SHAP broke"]
    assert path.is_file() and not (run_copy / "explain.json").exists()
    assert read(run_copy, "report_problems.json") == problems

    monkeypatch.undo()
    forbid_test_set(monkeypatch)
    problems, _ = finish_run(run_copy)
    assert problems == []
    assert read(run_copy, "explain.json")["features"]


def test_a_run_without_saved_predictions_cannot_be_finished(run_copy):
    (run_copy / "test" / "predictions.parquet").unlink()
    with pytest.raises(RunError, match="opened, but its predictions were not saved"):
        finish_run(run_copy)


def test_the_final_test_refuses_to_run_before_the_winner_is_saved(tmp_path):
    frame = pd.DataFrame({"x": range(100), "y": [0, 1] * 50})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    explored = explore_file(path, "y", seed=0, max_mb=10, max_rows=1000, artifacts_dir=tmp_path)
    with pytest.raises(FinalTestError, match="must be saved before the test set is opened"):
        run_final_test(explored.run_dir, [])
    assert not (explored.run_dir / "locked" / "opened.json").exists()


@pytest.mark.slow
def test_an_unknown_sensitive_column_stops_before_tuning(tmp_path):
    from tests.conftest import churn_data

    path = tmp_path / "churn.csv"
    churn_data(n=200).to_csv(path, index=False)
    with pytest.raises(RunError, match="--sensitive must name a column"):
        run.run_file(
            path,
            "y",
            seed=0,
            max_mb=10,
            max_rows=10_000,
            time_limit_seconds=600,
            sensitive=["gender"],
            positive_label=POSITIVE,
            plan=PipelinePlan(models=["linear"], rationale="test"),
            artifacts_dir=tmp_path / "out",
        )
    assert not list((tmp_path / "out").rglob("tuning"))


# ---------- guard: who may open the test set ----------


def test_only_the_final_test_module_calls_open_test_set():
    callers = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if re.search(r"open_test_set\(", path.read_text(encoding="utf-8"))
    }
    assert callers == {"ml/evaluator.py", "ml/final_test.py"}


# ---------- the threshold table: out-of-fold information only ----------


def test_the_threshold_table_uses_out_of_fold_training_rows_only(finished_run):
    folder = finished_run.run_dir
    table = read(folder, "threshold_table.json")
    train = pd.read_parquet(folder / "train.parquet")
    oof = pd.read_parquet(folder / "oof.parquet")
    split = read(folder, "split.json")
    assert [row["threshold"] for row in table] == [0.2, 0.3, 0.4, 0.5, 0.6]
    positive = (train.loc[oof.index, "y"] == POSITIVE).to_numpy()
    for row in table:
        said = (oof["1"] >= row["threshold"]).to_numpy()
        assert row["rows"] == len(train) != split["rows_test"]
        assert row["real_positives"] == int(positive.sum())
        assert row["found"] == int((said & positive).sum())
        assert row["answered"] == int(said.sum())


def test_rebuilding_the_threshold_table_changes_neither_the_threshold_nor_the_test_score(
    run_copy, monkeypatch
):
    forbid_test_set(monkeypatch)
    winner = (run_copy / "winner.json").read_bytes()
    scores = (run_copy / "test" / "scores.json").read_bytes()
    (run_copy / "threshold_table.json").unlink()
    problems, path = finish_run(run_copy)
    assert problems == []
    assert (run_copy / "threshold_table.json").is_file()
    assert (run_copy / "winner.json").read_bytes() == winner
    assert (run_copy / "test" / "scores.json").read_bytes() == scores
    assert "What if the model said" in path.read_text(encoding="utf-8")


@pytest.mark.slow
def test_a_regression_run_has_no_threshold_table(tmp_path):
    import numpy as np

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=150), "city": rng.choice(["A", "B"], 150)})
    frame["price"] = (3 * frame["x"] + rng.normal(size=150)).round(3)
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False)
    result = run.run_file(
        path,
        "price",
        seed=0,
        max_mb=10,
        max_rows=10_000,
        time_limit_seconds=600,
        n_trials=2,
        plan=PipelinePlan(models=["linear"], rationale="test"),
        artifacts_dir=tmp_path / "out",
    )
    assert result.problems == []
    assert not (result.run_dir / "threshold_table.json").exists()
    html = result.report.read_text(encoding="utf-8")
    assert "What if the model said" not in html
    assert "largest errors" in html


def test_benchmark_mode_gives_the_same_scores_without_the_report(finished_run, tmp_path):
    from automl_agent.ml import run
    from automl_agent.schemas import PipelinePlan

    result = run.run_file(
        finished_run.csv,
        "y",
        seed=0,
        max_mb=10,
        max_rows=10_000,
        time_limit_seconds=600,
        n_trials=3,
        sensitive=["city"],
        plan=PipelinePlan(models=["linear", "lightgbm"], rationale="test"),
        metric="f1",
        positive_label=POSITIVE,
        artifacts_dir=tmp_path / "out",
        full_report=False,
    )
    full = json.loads((finished_run.run_dir / "test" / "scores.json").read_text())
    fast = json.loads((result.run_dir / "test" / "scores.json").read_text())
    assert fast == full
    assert result.report is None
    assert not (result.run_dir / "explain.json").exists()
    assert not (result.run_dir / "report.html").exists()
