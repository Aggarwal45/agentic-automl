import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from automl_agent import __version__, cli
from automl_agent.config import Settings
from tests.conftest import MESSY


@pytest.fixture(autouse=True)
def settings_without_env_file(monkeypatch):
    """The CLI must not read the real .env file during tests."""
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))


def run(*args: str):
    return CliRunner().invoke(cli.app, list(args))


def test_version_command_prints_version():
    result = run("version")
    assert result.exit_code == 0
    assert __version__ in result.output


def test_profile_shows_columns_and_cleaning_log():
    result = run("profile", str(MESSY))
    assert result.exit_code == 0, result.output
    for text in ["TotalCharges", "customerID", "Default cleaning plan", "parse_number"]:
        assert text in result.output


def test_profile_shows_skipped_rule_in_warnings(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "400")  # wide enough that no message is wrapped
    ages = [str(age) for age in range(20, 30)] + ["250"]
    csv = tmp_path / "ages.csv"
    csv.write_text("age,city\n" + "".join(f"{age},Pune\n" for age in ages), encoding="utf-8")
    result = run("profile", str(csv))
    assert result.exit_code == 0, result.output
    assert "1 value is outside 0 to 120 (highest: 250): not changed, please check the unit" in (
        result.output
    )
    assert "Type converted" in result.output


def test_profile_of_a_bad_file_gives_a_message_not_a_crash(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"only\n1\n")
    result = run("profile", str(bad))
    assert result.exit_code == 1
    assert "only one column" in result.output
    assert "Traceback" not in result.output


# ---------- explore ----------


def write_csv(path, frame):
    frame.to_csv(path, index=False)
    return str(path)


def formula_frame(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.uniform(10, 100, size=n).round(2)
    b = rng.uniform(10, 100, size=n).round(2)
    total = (a + b).round(2)
    honest = (total + rng.normal(scale=18, size=n)).round(2)
    return pd.DataFrame(
        {"a": a, "b": b, "honest": honest, "noise": rng.normal(size=n), "total": total}
    )


@pytest.mark.slow
def test_explore_catches_the_total_equals_a_plus_b_trap(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    csv = write_csv(tmp_path / "sales.csv", formula_frame())
    result = run("explore", csv, "--target", "total", "--out", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert "problem type: regression" in result.output
    assert "target = a + b" in result.output
    leakage = next((tmp_path / "out" / "runs").glob("*/leakage.json")).read_text(encoding="utf-8")
    flagged = {f["column"] for f in json.loads(leakage)["findings"]}
    assert flagged == {"a", "b"}
    assert "It was not opened" in result.output
    assert not list((tmp_path / "out").rglob("opened.json"))


@pytest.mark.slow
def test_explore_options_for_type_split_column_and_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    frame = formula_frame().drop(columns=["a", "b"])
    frame["day"] = pd.date_range("2024-01-01", periods=len(frame), freq="D").strftime("%Y-%m-%d")
    csv = write_csv(tmp_path / "days.csv", frame)
    args = ["explore", csv, "--target", "total", "--problem-type", "regression"]
    args += ["--split", "time", "--split-column", "day", "--seed", "7"]
    result = run(*args, "--out", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert "Split: time, column 'day', seed 7" in result.output
    assert "TimeSeriesSplit" in result.output


def test_explore_with_a_bad_target_gives_a_message_not_a_crash(tmp_path):
    csv = write_csv(tmp_path / "sales.csv", formula_frame())
    result = run("explore", csv, "--target", "nope", "--out", str(tmp_path / "out"))
    assert result.exit_code == 1
    assert "not a column" in result.output
    assert "Traceback" not in result.output


def test_explore_with_a_rare_class_stops_with_advice(tmp_path):
    frame = formula_frame()
    frame["kind"] = ["big"] * 150 + ["small"] * 147 + ["rare"] * 3
    csv = write_csv(tmp_path / "kinds.csv", frame)
    result = run("explore", csv, "--target", "kind", "--out", str(tmp_path / "out"))
    assert result.exit_code == 1
    assert "'rare' (3 rows)" in result.output
    assert "Merge rare classes" in result.output
    assert not (tmp_path / "out").exists()  # nothing saved when the split is refused


# ---------- train ----------


def churn_frame(n: int = 200, labels=("left", "stayed")) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x.round(4),
            "city": rng.choice(["Pune", "Goa"], n),
            "y": np.where(x + rng.normal(scale=0.8, size=n) > 0, *labels),
        }
    )


def write_plan(path, **parts) -> str:
    path.write_text(json.dumps({"models": ["linear"], "rationale": "test", **parts}))
    return str(path)


@pytest.mark.slow
def test_train_prints_the_comparison_table(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    csv = write_csv(tmp_path / "churn.csv", churn_frame(labels=("yes", "no")))
    plan = write_plan(tmp_path / "plan.json")
    result = run("train", csv, "--target", "y", "--plan", plan, "--out", str(tmp_path / "out"))
    assert result.exit_code == 0, result.output
    assert "0 = 'no', 1 = 'yes'; positive class: 'yes' (chosen automatically)" in result.output
    assert "Model comparison: ROC AUC on 5 CV folds" in result.output
    assert "dummy" in result.output and "linear" in result.output
    assert "Test set locked and not opened" in result.output
    assert not list((tmp_path / "out").rglob("opened.json"))


@pytest.mark.slow
def test_train_stops_and_prints_the_exact_command_for_the_positive_class(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    csv = write_csv(tmp_path / "churn.csv", churn_frame())
    out = str(tmp_path / "out")
    result = run("train", csv, "--target", "y", "--seed", "3", "--out", out)
    assert result.exit_code == 2
    assert "Which class is the positive one" in result.output
    expected = f"uv run automl train {csv} --target y --seed 3 --out {out} --positive-label left"
    assert expected in result.output
    assert "Traceback" not in result.output


@pytest.mark.slow
def test_train_stops_and_prints_the_command_for_a_suspicious_column(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    frame = churn_frame(labels=("yes", "no"))
    frame["after"] = (frame["y"] == "yes") * 10 + np.random.default_rng(0).uniform(size=200)
    csv = write_csv(tmp_path / "churn.csv", frame)
    out = str(tmp_path / "out")
    result = run("train", csv, "--target", "y", "--out", out)
    assert result.exit_code == 2
    assert "after: alone it scores 1.000 ROC AUC in CV" in result.output
    assert f"uv run automl train {csv} --target y --out {out} --drop after" in result.output
    assert "change its --drop to --keep" in result.output


@pytest.mark.slow
def test_train_with_a_bad_plan_or_metric_gives_a_message_not_a_crash(tmp_path):
    csv = write_csv(tmp_path / "churn.csv", churn_frame(labels=("yes", "no")))
    bad = write_plan(tmp_path / "bad.json", models=["svm"])
    result = run("train", csv, "--target", "y", "--plan", bad, "--out", str(tmp_path / "o"))
    assert result.exit_code == 1
    assert "The plan file is not valid" in result.output
    result = run("train", csv, "--target", "y", "--metric", "rmse", "--out", str(tmp_path / "o"))
    assert result.exit_code == 1
    assert "does not fit a binary problem" in result.output
    assert "Traceback" not in result.output


# ---------- run, predict, report ----------


@pytest.mark.slow
def test_run_then_predict_then_report(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    frame = churn_frame(n=240, labels=("yes", "no"))
    csv = write_csv(tmp_path / "churn.csv", frame)
    plan = write_plan(tmp_path / "plan.json", models=["linear", "lightgbm"])
    out = tmp_path / "out"
    args = ["run", csv, "--target", "y", "--plan", plan, "--trials", "2", "--out", str(out)]
    result = run(*args, "--sensitive", "city")
    assert result.exit_code == 0, result.output
    for text in ["Tuning on the same CV folds", "Winner:", "Test ROC AUC:", "Report:"]:
        assert text in result.output
    assert "The test set was opened once" in result.output
    run_dir = next((out / "runs").iterdir())
    opened = (run_dir / "locked" / "opened.json").read_text(encoding="utf-8")

    new = tmp_path / "new.csv"
    frame.drop(columns="y").head(25).to_csv(new, index=False)
    result = run("predict", str(run_dir), str(new))
    assert result.exit_code == 0, result.output
    assert "25 rows predicted, in the same order as new.csv" in result.output
    saved = pd.read_csv(tmp_path / "new_predictions.csv", dtype=str)
    assert len(saved) == 25
    assert set(saved["prediction"]) <= {"yes", "no"}
    assert list(saved.columns) == ["x", "city", "prediction", "probability_no", "probability_yes"]

    result = run("report", str(run_dir))
    assert result.exit_code == 0, result.output
    assert "The test set was not opened again" in result.output
    assert (run_dir / "locked" / "opened.json").read_text(encoding="utf-8") == opened


def test_run_stops_and_prints_the_run_command_for_the_positive_class(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    csv = write_csv(tmp_path / "churn.csv", churn_frame())
    out = str(tmp_path / "out")
    result = run("run", csv, "--target", "y", "--trials", "5", "--sensitive", "city", "--out", out)
    assert result.exit_code == 2
    expected = (
        f"uv run automl run {csv} --target y --sensitive city --trials 5 --out {out} "
        "--positive-label left"
    )
    assert expected in result.output


@pytest.mark.slow
def test_predict_with_a_missing_column_gives_a_message_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    frame = churn_frame(labels=("yes", "no"))
    csv = write_csv(tmp_path / "churn.csv", frame)
    plan = write_plan(tmp_path / "plan.json")
    out = tmp_path / "out"
    result = run("run", csv, "--target", "y", "--plan", plan, "--trials", "1", "--out", str(out))
    assert result.exit_code == 0, result.output
    new = write_csv(tmp_path / "new.csv", frame[["x"]].assign(note="a"))
    result = run("predict", str(next((out / "runs").iterdir())), new)
    assert result.exit_code == 1
    assert "missing 1 column(s) that the model needs: city" in result.output
    assert "Traceback" not in result.output


def test_report_of_a_folder_without_a_test_gives_a_message(tmp_path):
    result = run("report", str(tmp_path))
    assert result.exit_code == 1
    assert "has no test predictions" in result.output
