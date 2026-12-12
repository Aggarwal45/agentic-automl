"""Phase 12: a big hidden dataset uses ONE fixed sample, the same for every tool."""

import json

import pandas as pd

from automl_agent.benchmark import datasets as datasets_module
from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.download import download, make_sample, sample_note


def hidden(n_sample: int = 100) -> Dataset:
    return Dataset(
        name="hidden",
        source="kaggle_competition",
        ref="playground-series-test",
        file="train.csv",
        target="y",
        problem_type="regression",
        metric="rmse",
        split="random",
        what_it_tests="test",
        licence="made up",
        hidden=True,
        sample_rows=n_sample,
        batch=3,
    )


def write_source(dataset: Dataset, n: int) -> pd.DataFrame:
    data = pd.DataFrame(
        {"id": range(n), "text": [f"0{i}" if i % 7 else "" for i in range(n)], "y": range(n)}
    )
    dataset.files_dir.mkdir(parents=True)
    data.to_csv(dataset.source_csv, index=False)
    return data


def test_the_sample_is_fixed_keeps_the_order_and_saves_its_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_module, "DATA_DIR", tmp_path / "data")
    dataset = hidden()
    write_source(dataset, 250)
    first = make_sample(dataset, tmp_path / "samples")
    rows_first = dataset.csv.read_text(encoding="utf-8")
    second = make_sample(dataset, tmp_path / "samples")
    assert rows_first == dataset.csv.read_text(encoding="utf-8")  # the same every time
    assert first == second
    assert first["sampled"] and first["sample_rows"] == 100 and first["source_rows"] == 250
    assert first["row_numbers"] == sorted(first["row_numbers"])  # original order kept
    sample = pd.read_csv(dataset.csv, dtype=str, keep_default_na=False)
    assert sample["id"].astype(int).tolist() == first["row_numbers"]
    assert set(sample["text"]) <= {f"0{i}" for i in range(250)} | {""}  # text kept exactly
    saved = json.loads((tmp_path / "samples" / "hidden_rows.json").read_text(encoding="utf-8"))
    assert saved["row_numbers"] == first["row_numbers"]
    note = sample_note(dataset, tmp_path / "samples")
    assert note.startswith("100 of 250 rows, seed 0, rows ") and first["rows_hash"] in note


def test_a_small_file_is_not_sampled(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_module, "DATA_DIR", tmp_path / "data")
    dataset = hidden(n_sample=500)
    write_source(dataset, 250)
    info = make_sample(dataset, tmp_path / "samples")
    assert not info["sampled"] and info["sample_rows"] == 250
    assert sample_note(dataset, tmp_path / "samples") == "all 250 rows (not sampled)"


def test_every_tool_reads_the_sample_and_a_download_makes_it(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_module, "DATA_DIR", tmp_path / "data")
    dataset = hidden()
    assert dataset.csv.name == "sample_100.csv" and dataset.source_csv.name == "train.csv"
    write_source(dataset, 250)

    def no_network(command):
        raise AssertionError("the file is already there: nothing is downloaded")

    path = download(dataset, runner=no_network, samples_dir=tmp_path / "samples")
    assert path == dataset.csv and len(pd.read_csv(path)) == 100
