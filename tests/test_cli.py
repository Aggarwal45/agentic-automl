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
