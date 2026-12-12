"""Phase 11: the finished examples in demo_runs/ are safe to share in Git.

Only the shareable samples (made-up churn and delivery, Wine under CC BY 4.0), no data
rows, no paths of the computer that made them, and a model file that was not changed.
"""

import hashlib
import json
from pathlib import Path

import pytest

from automl_agent.services import demo

EXAMPLES = sorted(demo.EXAMPLES_DIR.glob(f"*/{demo.EXAMPLE_FILE}"))
TEXT_TYPES = {".json", ".html", ".txt", ".md", ".csv"}
PRIVATE = ["C:\\\\", "C:/", "/home/", "/Users/", "\\\\Users\\\\"]


def test_demo_runs_holds_only_example_folders():
    for path in demo.EXAMPLES_DIR.iterdir():
        assert path.name == ".gitkeep" or (path / demo.EXAMPLE_FILE).is_file(), path


@pytest.mark.parametrize("example_file", EXAMPLES, ids=lambda p: p.parent.name)
def test_an_example_is_a_shareable_sample_without_data_rows(example_file: Path):
    example = json.loads(example_file.read_text(encoding="utf-8"))
    assert example["run"]["file_name"] in demo.SHAREABLE_FILES
    assert example_file.parent.name == demo.SHAREABLE_FILES[example["run"]["file_name"]]
    assert example["run"]["status"] == "done"
    files = example_file.parent / "files"
    for name in demo.DATA_ROW_FILES:
        assert not (files / name).exists(), f"{name} holds data rows"
    for hidden in ("upload_path", "run_dir", "worker_id", "heartbeat_at"):
        assert example["run"][hidden] is None


@pytest.mark.parametrize("example_file", EXAMPLES, ids=lambda p: p.parent.name)
def test_an_example_holds_no_path_of_the_computer_that_made_it(example_file: Path):
    for path in example_file.parent.rglob("*"):
        if path.suffix in TEXT_TYPES:
            content = path.read_text(encoding="utf-8")
            for private in PRIVATE:
                assert private not in content, f"{private!r} in {path}"


@pytest.mark.parametrize("example_file", EXAMPLES, ids=lambda p: p.parent.name)
def test_an_example_model_file_matches_its_saved_hash(example_file: Path):
    files = example_file.parent / "files"
    winner = json.loads((files / "winner.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((files / "model.joblib").read_bytes()).hexdigest()
    assert digest == winner["model_sha256"]
