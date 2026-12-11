"""Make AutoGluon's inputs from our finished run, so the comparison is fair.

For one dataset and seed, both tools get:
- the same cleaned rows (data/explore.load_and_clean), and the same split: AutoGluon's
  split is made again with the same settings and checked to be IDENTICAL to ours
- the same dropped columns: IDs, the group column, leaks marked "drop", and leak
  columns marked "ask" (dropped automatically in a benchmark)
- the same metric and time limit (set in runner.py)

AutoGluon gets the training rows first. The test set is opened (once, through the
evaluator) only after AutoGluon's model is saved, and it then gets the test FEATURES
only. The test target stays in our process.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from automl_agent.data.explore import explore_file, load_and_clean
from automl_agent.data.splitter import SPLIT_FILE, SplitResult, load_train, save_split
from automl_agent.ml.target import TargetMapping, encode_target, to_codes
from automl_agent.ml.train_run import TrainResult, never_use
from automl_agent.schemas import SplitConfig

COLUMNS_FILE = "benchmark_columns.json"  # saved in our run folder
AG_FOLDER = "autogluon"


class FairnessError(RuntimeError):
    """The two tools would not get the same inputs. The run must not be compared."""


def dropped_columns(trained: TrainResult) -> dict[str, str]:
    """Every column that no tool may use, with the reason."""
    kinds = {c.name: c.kind for c in trained.explore.profile.columns}
    forbidden, asked = never_use(trained.explore, kinds, trained.task.target)
    for column in trained.dropped:
        forbidden[column] = "leak marked 'ask': dropped automatically (benchmark): " + "; ".join(
            asked.get(column, [])
        )
    return forbidden


def save_columns(run_dir: Path, trained: TrainResult) -> dict:
    """Save the shared column decisions in our run folder, for the AutoGluon run."""
    info = {"dropped": dropped_columns(trained), "ask_dropped": list(trained.dropped)}
    (run_dir / COLUMNS_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def prepare_shared(dataset, seed: int, folder: Path, *, max_mb: float, max_rows: int) -> Path:
    """For an AutoGluon seed without a run of our tool (ours comes later, in Phase 12).

    Runs only Phase 2 (clean, split, lock the test set, leakage checks) with the same
    settings our tool would use, and saves the shared decisions: dropped columns (the
    same rule as never_use + "ask" columns dropped) and the class numbering. Nothing is
    trained and the test set is not opened. Returns the folder to use as "our run".
    """
    explored = explore_file(
        dataset.csv,
        dataset.target,
        seed=seed,
        max_mb=max_mb,
        max_rows=max_rows,
        problem_type=dataset.problem_type,
        split=dataset.split,
        split_column=dataset.split_column,
        artifacts_dir=folder,
    )
    run_dir = explored.run_dir
    kinds = {c.name: c.kind for c in explored.profile.columns}
    forbidden, asked = never_use(explored, kinds, dataset.target)
    for column, why in asked.items():
        forbidden[column] = "leak marked 'ask': dropped automatically (benchmark): " + "; ".join(
            why
        )
    train = load_train(run_dir)
    _, mapping = encode_target(train[dataset.target], dataset.problem_type, dataset.positive_label)
    (run_dir / "target_mapping.json").write_text(mapping.model_dump_json(indent=2), "utf-8")
    info = {"dropped": forbidden, "ask_dropped": sorted(asked), "note": "Phase 2 only"}
    (run_dir / COLUMNS_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return run_dir


def rows_hash(rows) -> str:
    """A short fingerprint of a list of row numbers: equal hashes mean equal rows."""
    text = json.dumps(sorted(int(r) for r in rows))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def make_same_split(
    csv: Path, our_run: Path, ag_dir: Path, *, max_mb: float, max_rows: int
) -> SplitResult:
    """Clean the file again and split it with our run's settings into ag_dir.

    Raises FairnessError unless the training and test rows are exactly ours.
    """
    ours = json.loads((our_run / SPLIT_FILE).read_text(encoding="utf-8"))
    config = SplitConfig.model_validate(ours["config"])
    _, _, cleaned = load_and_clean(csv, config.target, max_mb=max_mb, max_rows=max_rows)
    result = save_split(ag_dir, cleaned.data, config)
    if result.info.test_rows != ours["test_rows"]:
        raise FairnessError("split mismatch: AutoGluon's test rows differ from ours")
    if list(result.train.index) != list(load_train(our_run).index):
        raise FairnessError("split mismatch: AutoGluon's training rows differ from ours")
    return result


def feature_columns(data: pd.DataFrame, target: str, dropped: dict[str, str]) -> list[str]:
    return [c for c in data.columns if c != target and c not in dropped]


def write_train(
    folder: Path, train: pd.DataFrame, target: str, dropped: dict, mapping: TargetMapping
) -> Path:
    """Training rows only: the allowed columns, and the target as our class codes."""
    frame = train[feature_columns(train, target, dropped)].copy()
    frame[target] = to_codes(train[target], mapping)
    path = folder / "train.parquet"
    frame.to_parquet(path)
    return path


def write_test_features(folder: Path, test: pd.DataFrame, columns: list[str]) -> Path:
    """Test FEATURES only. Call this only after AutoGluon's model is saved."""
    path = folder / "test_features.parquet"
    test[columns].to_parquet(path)
    return path
