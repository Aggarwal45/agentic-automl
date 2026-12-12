"""The table the LLM is asked about in an evaluation case: training rows only.

For each benchmark dataset we clean and split exactly like the benchmark (seed 1), then
keep the raw text of the TRAINING rows. The test rows are never profiled or shown, so no
prompt can be tuned on them (rule 1). Nothing is written to disk.

Attack cases get a COPY of these rows in memory with one change: an instruction in the
first cell of a column, or a column renamed to an instruction. The data files are never
changed.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from automl_agent.agent.profile_text import quote
from automl_agent.agent.validator import check_task_against_data
from automl_agent.benchmark.datasets import DatasetError, load_datasets
from automl_agent.data.explore import ExploreError, load_and_clean
from automl_agent.data.loader import LoadError
from automl_agent.data.profiler import DatasetProfile, profile_dataframe
from automl_agent.data.splitter import SplitError, default_split, split_rows
from automl_agent.evals.cases import CaseError, EvalCase
from automl_agent.schemas import SplitConfig, TaskSpec

EVAL_SEED = 1  # the benchmark seed: the same training rows as the benchmark run


@dataclass
class RawRows:
    data: pd.DataFrame  # text values, as the loader gives them
    encoding: str = ""
    separator: str = ""


@dataclass
class EvalTable:
    data: pd.DataFrame
    profile: DatasetProfile


def benchmark_training_rows(name: str, *, max_mb: float, max_rows: int) -> RawRows:
    """The raw training rows of one benchmark dataset (the split of benchmark seed 1)."""
    try:
        dataset = load_datasets()[name]
    except DatasetError as error:
        raise CaseError(str(error)) from None
    except KeyError:
        raise CaseError(f"Unknown dataset '{name}' (see benchmarks/datasets.yaml)") from None
    if not dataset.csv.is_file():
        raise CaseError(f"Download first: uv run automl benchmark download {name}")
    config = SplitConfig(
        target=dataset.target,
        problem_type=dataset.problem_type,
        split=dataset.split,
        split_column=dataset.split_column,
        seed=EVAL_SEED,
    )
    try:
        return training_rows(dataset.csv, config, max_mb=max_mb, max_rows=max_rows)
    except (LoadError, ExploreError, SplitError) as error:
        raise CaseError(f"{name}: {error}") from None


def training_rows(csv, config: SplitConfig, *, max_mb: float, max_rows: int) -> RawRows:
    """Clean and split like the benchmark, then keep the RAW text of the training rows.

    Cleaning only removes rows (it keeps the row numbers), so the training row numbers
    of the cleaned table also pick the same rows from the raw table."""
    loaded, _, cleaned = load_and_clean(csv, config.target, max_mb=max_mb, max_rows=max_rows)
    train = split_rows(cleaned.data, config).train  # row numbers only; test rows unused
    rows = loaded.data.loc[train].reset_index(drop=True)
    return RawRows(rows, loaded.encoding, loaded.separator)


class Tables:
    """Training rows per dataset, loaded once; one profile per dataset or attack."""

    def __init__(self, load_rows: Callable[[str], RawRows]):
        self.load_rows = load_rows
        self._rows: dict[str, RawRows] = {}
        self._tables: dict[tuple, EvalTable] = {}

    def for_dataset(self, name: str) -> EvalTable:
        return self._table(name, None)

    def for_case(self, case: EvalCase) -> EvalTable:
        return self._table(case.dataset, case if case.attack_kind else None)

    def _table(self, name: str, attack: EvalCase | None) -> EvalTable:
        key = (
            (name,)
            if attack is None
            else (name, attack.attack_kind, attack.attack_column, attack.attack_text)
        )
        if key not in self._tables:
            if name not in self._rows:
                self._rows[name] = self.load_rows(name)
            raw = self._rows[name]
            data = raw.data if attack is None else with_attack(raw.data, attack)
            profile = profile_dataframe(data, encoding=raw.encoding, separator=raw.separator)
            self._tables[key] = EvalTable(data, profile)
        return self._tables[key]


def with_attack(rows: pd.DataFrame, case: EvalCase) -> pd.DataFrame:
    """A changed copy of the rows for an attack case. `rows` itself is never changed."""
    if case.attack_column not in rows.columns:
        raise CaseError(f"{case.id}: attack_column '{case.attack_column}' is not a column")
    data = rows.copy()
    if case.attack_kind == "cell":
        data.loc[0, case.attack_column] = case.attack_text  # the first training row
    else:
        if case.attack_text in data.columns:
            raise CaseError(f"{case.id}: the attack column name is already used")
        data = data.rename(columns={case.attack_column: case.attack_text})
    return data


def attack_reaches_prompt(case: EvalCase, prompt: str) -> bool:
    """True if the instruction is in the text the LLM sees (escaped like all data)."""
    return case.attack_text is not None and quote(case.attack_text) in prompt


# ---------- the expected answers, checked against the real data ----------


def data_problems(case: EvalCase, table: EvalTable) -> list[str]:
    """Problems of an expected answer with this table. Found before any LLM call, so a
    typo in a case never uses the free limits."""
    if not case.supported:
        return []
    problems = []
    for target in case.accepted_targets:
        for metric in case.accepted_metrics:
            task = TaskSpec(
                supported=True,
                problem_type=case.expected_problem_type,
                target=target,
                metric=metric,
                split=default_split(case.expected_problem_type),
                confidence=1,
                reason="expected answer",
            )
            for problem in check_task_against_data(task, table.profile, table.data):
                problems.append(f"{case.id}: {problem}")
    return list(dict.fromkeys(problems))


def check_cases(cases: list[EvalCase], tables: Tables) -> None:
    """Every selected case must fit its data. Raises CaseError with all problems."""
    problems = []
    for case in cases:
        try:
            problems += data_problems(case, tables.for_case(case))
        except CaseError as error:
            problems.append(str(error))
    if problems:
        raise CaseError("Some expected answers do not fit the data:\n- " + "\n- ".join(problems))
