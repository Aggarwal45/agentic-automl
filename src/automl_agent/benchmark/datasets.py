"""The benchmark datasets, read from benchmarks/datasets.yaml and checked with Pydantic.

The file describes the task of each dataset (target, problem type, metric, split).
It never holds a pipeline plan: every dataset uses the same default plan.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError, model_validator

from automl_agent.schemas import ALLOWED_METRICS, Metric, ProblemType, SplitType, Strict

DATASETS_FILE = Path("benchmarks/datasets.yaml")
DATA_DIR = Path("data/benchmark")

Source = Literal["kaggle_competition", "kaggle_dataset", "openml", "sklearn"]


class DatasetError(ValueError):
    """The datasets file is wrong, or a name is unknown."""


class Submission(Strict):
    """The format of a Kaggle submission file."""

    id_column: str
    kind: Literal["label", "number", "probabilities"]
    column: str | None = None  # the prediction column (not used for probabilities)

    @model_validator(mode="after")
    def check_column(self) -> "Submission":
        if self.kind != "probabilities" and not self.column:
            raise ValueError(f"a '{self.kind}' submission needs 'column'")
        return self


class Dataset(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    source: Source
    ref: str
    file: str
    target: str
    problem_type: ProblemType
    positive_label: str | None = None
    metric: Metric
    split: SplitType
    split_column: str | None = None
    what_it_tests: str
    licence: str
    kaggle_test_file: str | None = None
    submission: Submission | None = None
    percentile: bool = False
    expected_leaks: list[str] = []
    batch: int = Field(ge=1, le=3)
    # Phase 12: kept hidden until the final benchmark (never used to change the project)
    hidden: bool = False
    # Phase 12: a file with more labelled rows uses one fixed random sample of this size
    sample_rows: int | None = Field(default=None, ge=100)

    @model_validator(mode="after")
    def check_task(self) -> "Dataset":
        if self.metric not in ALLOWED_METRICS[self.problem_type]:
            raise ValueError(f"the metric {self.metric} does not fit {self.problem_type}")
        if self.split in {"group", "time"} and not self.split_column:
            raise ValueError(f"a {self.split} split needs split_column")
        if self.split in {"random", "stratified"} and self.split_column:
            raise ValueError("split_column is only for a group or time split")
        if self.split == "stratified" and self.problem_type == "regression":
            raise ValueError("a stratified split is only for classification")
        if (self.positive_label is not None) != (self.problem_type == "binary"):
            raise ValueError("positive_label is needed for binary problems, and only for them")
        if (self.submission is None) != (self.kaggle_test_file is None):
            raise ValueError("kaggle_test_file and submission go together")
        if self.submission and self.source != "kaggle_competition":
            raise ValueError("submissions are only for Kaggle competitions")
        return self

    @property
    def folder(self) -> Path:
        return DATA_DIR / self.name

    @property
    def files_dir(self) -> Path:
        """The unpacked files. Downloaded data is untrusted: it gets its own folder."""
        return self.folder / "files"

    @property
    def source_csv(self) -> Path:
        """The downloaded file with the labelled rows."""
        return self.files_dir / self.file

    @property
    def csv(self) -> Path:
        """The file every tool reads: the fixed sample if there is one, else the download."""
        if self.sample_rows is not None:
            return self.folder / f"sample_{self.sample_rows}.csv"
        return self.source_csv

    @property
    def kaggle_test_csv(self) -> Path | None:
        return self.files_dir / self.kaggle_test_file if self.kaggle_test_file else None


def load_datasets(path: str | Path = DATASETS_FILE) -> dict[str, Dataset]:
    """All datasets by name. A problem in the file gives a clear message."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise DatasetError(f"The datasets file cannot be read: {error}") from None
    found: dict[str, Dataset] = {}
    for number, entry in enumerate(raw.get("datasets", []), start=1):
        try:
            dataset = Dataset.model_validate(entry)
        except ValidationError as error:
            lines = [
                f"{'.'.join(map(str, e['loc'])) or 'entry'}: {e['msg']}" for e in error.errors()
            ]
            raise DatasetError(f"Dataset {number} is not valid:\n- " + "\n- ".join(lines)) from None
        if dataset.name in found:
            raise DatasetError(f"The dataset name '{dataset.name}' appears twice.")
        found[dataset.name] = dataset
    return found


def pick(datasets: dict[str, Dataset], names: list[str]) -> list[Dataset]:
    """The datasets with these names, in the order given."""
    unknown = [n for n in names if n not in datasets]
    if unknown:
        raise DatasetError(
            f"Unknown dataset(s): {', '.join(unknown)}. Known: {', '.join(datasets)}."
        )
    return [datasets[n] for n in names]
