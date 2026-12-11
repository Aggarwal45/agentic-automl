"""Phase 5: downloads. No network: the Kaggle command is replaced by a fake."""

import subprocess
import zipfile

import pytest

from automl_agent.benchmark import datasets as datasets_module
from automl_agent.benchmark.datasets import load_datasets
from automl_agent.benchmark.download import (
    DownloadError,
    download,
    kaggle_command,
    safe_unzip,
)


@pytest.fixture
def known(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_module, "DATA_DIR", tmp_path / "data")
    return load_datasets()


def test_kaggle_command_is_a_list_with_six_and_a_pinned_version(known, tmp_path):
    command = kaggle_command(known["titanic"], tmp_path)
    assert command[:4] == ["uvx", "--with", "six", "kaggle==2.2.5"]
    assert command[4:7] == ["competitions", "download", "titanic"]
    assert kaggle_command(known["telco"], tmp_path)[4] == "datasets"
    assert not any("TOKEN" in part.upper() for part in command)


def fake_kaggle(returncode=0, output="", members=None):
    calls = []

    def runner(command):
        calls.append(command)
        folder = command[command.index("-p") + 1]
        if members is not None:
            with zipfile.ZipFile(f"{folder}/data.zip", "w") as zipped:
                for name, text in members.items():
                    zipped.writestr(name, text)
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr=output)

    runner.calls = calls
    return runner


def test_download_unpacks_into_its_own_folder(known):
    runner = fake_kaggle(members={"train.csv": "a,b\n1,2\n", "test.csv": "a\n1\n"})
    path = download(known["titanic"], runner=runner)
    assert path == known["titanic"].csv
    assert path.read_text() == "a,b\n1,2\n"
    assert path.parent.name == "files"
    # Already there: nothing is downloaded again.
    download(known["titanic"], runner=runner)
    assert len(runner.calls) == 1


def test_forbidden_competition_names_the_rules_page(known):
    runner = fake_kaggle(returncode=1, output="403 Client Error: Forbidden for url")
    with pytest.raises(DownloadError) as error:
        download(known["otto"], runner=runner)
    rules = "https://www.kaggle.com/competitions/otto-group-product-classification-challenge/rules"
    assert rules in str(error.value)
    assert "accept the competition rules" in str(error.value)


def test_unauthorized_says_check_the_token_without_showing_it(known):
    runner = fake_kaggle(returncode=1, output="401 Client Error: Unauthorized")
    with pytest.raises(DownloadError, match="KAGGLE_API_TOKEN"):
        download(known["titanic"], runner=runner)


def test_missing_file_in_download_is_reported(known):
    runner = fake_kaggle(members={"other.csv": "a\n1\n"})
    with pytest.raises(DownloadError, match="other.csv"):
        download(known["titanic"], runner=runner)


def test_a_zip_inside_the_download_is_unpacked_too(known, tmp_path):
    import io

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as zipped:
        zipped.writestr("train.csv", "a,b\n1,2\n")
    runner = fake_kaggle(members={"train.csv.zip": inner.getvalue(), "test.csv": "a\n1\n"})
    path = download(known["otto"], runner=runner)
    assert path.read_text() == "a,b\n1,2\n"
    assert not list(path.parent.glob("*.zip"))


@pytest.mark.parametrize("name", ["../evil.txt", "a/../../evil.txt", "/abs.txt", "C:/x.txt"])
def test_unsafe_zip_members_are_refused(tmp_path, name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(name, "x")
    with pytest.raises(DownloadError, match="Unsafe"):
        safe_unzip(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
