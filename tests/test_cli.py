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
