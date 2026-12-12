"""Download the benchmark datasets into data/benchmark/<name>/.

Kaggle: the kaggle command runs as a separate process through uvx, with `six` added
(kaggle 2.2.5 needs it but does not install it). That process finds the token in the
environment by itself. This module never reads, prints, logs or passes the token.

Downloaded files are untrusted data: each zip is unpacked into a new, empty folder,
and a file whose path would leave that folder is refused.

Phase 12: a dataset with `sample_rows` and more labelled rows than that uses ONE fixed
random sample (seed 0), the same for every version and for AutoGluon. Its row numbers
are saved in benchmarks/results/samples/, so the sample can be checked and repeated.
"""

import json
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pandas as pd

from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.fair import rows_hash

SAMPLES_DIR = Path("benchmarks/results/samples")
SAMPLE_SEED = 0

KAGGLE_VERSION = "2.2.5"
KAGGLE_COMMAND = ["uvx", "--with", "six", f"kaggle=={KAGGLE_VERSION}"]
DOWNLOAD_TIMEOUT = 30 * 60  # seconds

Runner = Callable[[list[str]], subprocess.CompletedProcess]


class DownloadError(RuntimeError):
    """A download failed. The message says what to do."""


def run_command(command: list[str]) -> subprocess.CompletedProcess:
    """Run a command (a list of arguments, never a shell string) and capture its output."""
    return subprocess.run(
        command, capture_output=True, text=True, timeout=DOWNLOAD_TIMEOUT, check=False
    )


def kaggle_command(dataset: Dataset, folder: Path) -> list[str]:
    kind = "competitions" if dataset.source == "kaggle_competition" else "datasets"
    return [*KAGGLE_COMMAND, kind, "download", dataset.ref, "-p", str(folder), "-q"]


def rules_page(dataset: Dataset) -> str:
    return f"https://www.kaggle.com/competitions/{dataset.ref}/rules"


def download(
    dataset: Dataset,
    *,
    force: bool = False,
    runner: Runner = run_command,
    samples_dir: Path = SAMPLES_DIR,
) -> Path:
    """Download one dataset if its CSV is not there yet (and make its fixed sample).
    Returns the path every tool reads."""
    if dataset.source_csv.is_file() and not force:
        if dataset.sample_rows is not None and not dataset.csv.is_file():
            make_sample(dataset, samples_dir)
        return dataset.csv
    if dataset.folder.exists():
        shutil.rmtree(dataset.folder)
    if dataset.source in {"kaggle_competition", "kaggle_dataset"}:
        _download_kaggle(dataset, runner)
    elif dataset.source == "sklearn":
        _download_sklearn(dataset)
    else:
        _download_openml(dataset)
    if not dataset.source_csv.is_file():
        found = sorted(p.name for p in dataset.files_dir.glob("*"))
        raise DownloadError(
            f"{dataset.name}: the download has no file '{dataset.file}'. Found: "
            f"{', '.join(found) or 'nothing'}."
        )
    if dataset.sample_rows is not None:
        make_sample(dataset, samples_dir)
    return dataset.csv


def sample_file(dataset: Dataset, samples_dir: Path = SAMPLES_DIR) -> Path:
    return samples_dir / f"{dataset.name}_rows.json"


def make_sample(dataset: Dataset, samples_dir: Path = SAMPLES_DIR) -> dict:
    """Write dataset.csv: a fixed random sample of `sample_rows` rows (all rows if the file
    has no more than that). The original row order is kept, and the text of every cell is
    copied as it is. Saves the row numbers (0 = the first data row) and returns the info.
    Only counts are returned: no row is ever printed."""
    data = pd.read_csv(dataset.source_csv, dtype=str, keep_default_na=False, na_filter=False)
    n = len(data)
    if n > dataset.sample_rows:
        chosen = data.sample(n=dataset.sample_rows, random_state=SAMPLE_SEED).sort_index()
    else:
        chosen = data
    chosen.to_csv(dataset.csv, index=False)
    numbers = [int(i) for i in chosen.index]
    info = {
        "dataset": dataset.name,
        "source_file": dataset.file,
        "source_rows": n,
        "sample_rows": len(numbers),
        "sampled": n > dataset.sample_rows,
        "seed": SAMPLE_SEED,
        "rows_hash": rows_hash(numbers),
        "row_numbers": numbers,
    }
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_file(dataset, samples_dir).write_text(json.dumps(info), encoding="utf-8")
    return info


def sample_note(dataset: Dataset, samples_dir: Path = SAMPLES_DIR) -> str:
    """One line for the results: which rows this dataset uses."""
    if dataset.sample_rows is None:
        return ""
    info = json.loads(sample_file(dataset, samples_dir).read_text(encoding="utf-8"))
    if not info["sampled"]:
        return f"all {info['source_rows']} rows (not sampled)"
    return (
        f"{info['sample_rows']} of {info['source_rows']} rows, seed {info['seed']}, "
        f"rows {info['rows_hash']} ({sample_file(dataset, samples_dir).as_posix()})"
    )


def _download_kaggle(dataset: Dataset, runner: Runner) -> None:
    zips = dataset.folder / "download"
    zips.mkdir(parents=True)
    result = runner(kaggle_command(dataset, zips))
    if result.returncode != 0:
        raise DownloadError(kaggle_error(dataset, f"{result.stdout}\n{result.stderr}"))
    archives = sorted(zips.glob("*.zip"))
    if not archives:
        raise DownloadError(f"{dataset.name}: Kaggle finished, but no zip file was downloaded.")
    for archive in archives:
        safe_unzip(archive, dataset.files_dir)
    # Some competitions zip each file again (train.csv.zip inside the download): one level.
    for inner in sorted(dataset.files_dir.glob("*.zip")):
        safe_unzip(inner, dataset.files_dir)
        inner.unlink()


def kaggle_error(dataset: Dataset, output: str) -> str:
    """A clear message. Kaggle's own output never contains the token."""
    text = output.strip()[-500:]
    if "403" in text or "Forbidden" in text:
        if dataset.source == "kaggle_competition":
            return (
                f"{dataset.name}: Kaggle refused the download (403). Open {rules_page(dataset)} "
                "while logged in, accept the competition rules, then run the download again."
            )
        return f"{dataset.name}: Kaggle refused the download (403). Open the dataset page once."
    if "401" in text or "Unauthorized" in text:
        return (
            f"{dataset.name}: Kaggle did not accept the token (401). Check that "
            "KAGGLE_API_TOKEN is set to a valid token (it was not read here)."
        )
    if "404" in text or "Not Found" in text:
        return f"{dataset.name}: Kaggle has no '{dataset.ref}' (404). Check the name."
    return f"{dataset.name}: the Kaggle download failed:\n{text}"


def safe_unzip(archive: Path, target: Path) -> list[Path]:
    """Unpack into `target`. Refuse any member that would land outside it."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    written = []
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            name = PurePosixPath(member.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or ":" in member.filename:
                raise DownloadError(f"Unsafe file name in {archive.name}: {member.filename!r}")
            destination = (root / Path(*name.parts)).resolve()
            if not destination.is_relative_to(root):
                raise DownloadError(f"Unsafe file name in {archive.name}: {member.filename!r}")
            if member.is_dir():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(member) as source, open(destination, "wb") as out:
                shutil.copyfileobj(source, out)
            written.append(destination)
    return written


def _download_sklearn(dataset: Dataset) -> None:
    from sklearn import datasets as sk_datasets

    if dataset.ref != "fetch_california_housing":
        raise DownloadError(f"{dataset.name}: unknown scikit-learn dataset '{dataset.ref}'.")
    frame = sk_datasets.fetch_california_housing(as_frame=True).frame
    dataset.files_dir.mkdir(parents=True)
    frame.to_csv(dataset.source_csv, index=False)


def _download_openml(dataset: Dataset) -> None:
    from sklearn.datasets import fetch_openml

    frame = fetch_openml(data_id=int(dataset.ref), as_frame=True).frame
    dataset.files_dir.mkdir(parents=True)
    frame.to_csv(dataset.source_csv, index=False)
