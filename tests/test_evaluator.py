"""The locked test set: one reader, one use per run, also after a restart."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl_agent.data.splitter import save_split
from automl_agent.ml.evaluator import TestSetError, open_test_set
from automl_agent.schemas import SplitConfig

SRC = Path(__file__).parent.parent / "src" / "automl_agent"
OPENED = Path("locked") / "opened.json"


def make_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "x": rng.normal(size=100),
            "city": pd.Series(rng.choice(["Pune", "Delhi"], size=100), dtype="str"),
            "y": rng.permutation([0] * 70 + [1] * 30),
        }
    )


@pytest.fixture
def run_dir(tmp_path) -> Path:
    cfg = SplitConfig(target="y", problem_type="binary", split="stratified", seed=3)
    save_split(tmp_path / "run", make_data(), cfg)
    return tmp_path / "run"


def test_first_open_returns_exactly_the_test_rows_and_records_the_time(run_dir):
    original = make_data()
    info = json.loads((run_dir / "split.json").read_text(encoding="utf-8"))
    test = open_test_set(run_dir)
    assert sorted(test.index) == sorted(info["test_rows"])
    expected = original.loc[test.index]
    pd.testing.assert_frame_equal(test, expected, check_names=False)
    record = json.loads((run_dir / OPENED).read_text(encoding="utf-8"))
    assert record["opened_at"]
    assert record["rows"] == len(test)


def test_second_open_raises(run_dir):
    open_test_set(run_dir)
    with pytest.raises(TestSetError, match="already opened"):
        open_test_set(run_dir)


@pytest.mark.slow
def test_second_open_raises_after_a_restart(run_dir):
    """Each call runs in a new Python process, so nothing is remembered in memory."""
    script = (
        "import sys; from automl_agent.ml.evaluator import open_test_set; "
        "open_test_set(sys.argv[1])"
    )

    def fresh_process():
        return subprocess.run(
            [sys.executable, "-c", script, str(run_dir)], capture_output=True, text=True
        )

    first = fresh_process()
    assert first.returncode == 0, first.stderr
    second = fresh_process()
    assert second.returncode != 0
    assert "already opened" in second.stderr


def test_a_changed_test_file_is_refused(run_dir):
    test_file = run_dir / "locked" / "test.parquet"
    pd.DataFrame({"x": [1.0], "city": ["Pune"], "y": [1]}).to_parquet(test_file)
    with pytest.raises(TestSetError, match="changed"):
        open_test_set(run_dir)


def test_a_folder_without_a_split_is_refused(tmp_path):
    with pytest.raises(TestSetError, match="no locked test set"):
        open_test_set(tmp_path)


def test_saving_the_split_does_not_open_the_test_set(run_dir):
    assert (run_dir / "locked" / "test.parquet").is_file()
    assert not (run_dir / OPENED).exists()


# ---------- guard: no other module may touch the test file ----------

WRITER = "data/splitter.py"
READER = "ml/evaluator.py"
TEST_FILE_WORDS = re.compile(r"TEST_FILE|LOCKED_DIR|test\.parquet|[\"']locked[\"']")


def source_files() -> dict[str, str]:
    return {
        path.relative_to(SRC).as_posix(): path.read_text(encoding="utf-8")
        for path in SRC.rglob("*.py")
    }


def test_only_the_splitter_and_the_evaluator_know_where_the_test_set_is():
    files = source_files()
    assert WRITER in files and READER in files
    mentions = {name for name, text in files.items() if TEST_FILE_WORDS.search(text)}
    assert mentions == {WRITER, READER}


def test_the_splitter_only_writes_the_test_set():
    lines = source_files()[WRITER].splitlines()
    for line in lines:
        if TEST_FILE_WORDS.search(line):
            assert "read" not in line.lower(), line


def test_the_evaluator_has_exactly_one_public_function():
    text = source_files()[READER]
    public = re.findall(r"^def ([a-z]\w*)", text, flags=re.MULTILINE)
    assert public == ["open_test_set"]


# ---------- Linux: no crash at exit (Phase 11) ----------

PYTHON_FILE_READ = re.compile(r"read_(parquet|table)\(\s*(io\.)?BytesIO")


def test_the_test_set_is_read_without_a_python_file_object(run_dir, monkeypatch):
    """Bug found on Linux CI: with io.BytesIO, pyarrow's background threads call back into
    Python, and the process sometimes crashed at exit ("terminate called without an active
    exception", code -6). pa.BufferReader keeps the whole read inside pyarrow."""
    import pyarrow as pa

    from automl_agent.ml import evaluator

    seen = []
    real = evaluator.pd.read_parquet

    def spy(source, *args, **options):
        seen.append(source)
        return real(source, *args, **options)

    monkeypatch.setattr(evaluator.pd, "read_parquet", spy)
    test = open_test_set(run_dir)
    assert len(test) > 0
    (source,) = seen
    assert isinstance(source, pa.BufferReader)


def test_no_module_reads_parquet_from_a_python_file_object():
    found = [name for name, text in source_files().items() if PYTHON_FILE_READ.search(text)]
    assert found == []
