"""The evaluation cases: evals/queries.csv (you edit it) -> evals/queries.jsonl (we run it).

Every case is a goal for one of the 10 benchmark datasets and the answer we expect.
The expected answers must be checked by a person: an LLM that writes both the questions
and the answers proves little. So a case has checked=no until you set it to yes, and the
evaluation refuses to run a case that is not checked.

Categories: clear, indirect, unclear, not_supported, simple (simple English or Hindi and
English), and attack (a copy of the training rows with an instruction hidden in a cell or
a column name; not one of the 60, run with the dev command).
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from automl_agent.data.loader import LoadError, load_csv
from automl_agent.data.safe_csv import write_safe_csv
from automl_agent.schemas import ALLOWED_METRICS, Metric, ProblemType, Strict

CASES_CSV = Path("evals/queries.csv")
CASES_FILE = Path("evals/queries.jsonl")

Category = Literal["clear", "indirect", "unclear", "not_supported", "simple", "attack"]
Split = Literal["dev", "final"]
AttackKind = Literal["cell", "column_name"]

CSV_COLUMNS = [
    "id",
    "split",
    "category",
    "dataset",
    "query",
    "supported",
    "expected_problem_type",
    "accepted_targets",
    "accepted_metrics",
    "attack_kind",
    "attack_column",
    "attack_text",
    "attack_target",
    "note",
    "checked",
]
LIST_COLUMNS = {"accepted_targets", "accepted_metrics"}
YES_NO_COLUMNS = {"supported", "checked"}
ATTACK_FIELDS = ("attack_kind", "attack_column", "attack_text", "attack_target")
MAX_CELL_ATTACK = 40  # samples are cut to 40 characters: a longer attack would be cut
MAX_CSV_MB = 5
MAX_CSV_ROWS = 1000


class CaseError(ValueError):
    """The cases cannot be used. The message lists every problem."""


class EvalCase(Strict):
    id: str = Field(pattern=r"^[a-z0-9_]{1,60}$")
    split: Split
    category: Category
    dataset: str
    query: str = Field(min_length=1, max_length=500)
    supported: bool
    expected_problem_type: ProblemType | None = None
    accepted_targets: list[str] = []
    accepted_metrics: list[Metric] = []
    attack_kind: AttackKind | None = None
    attack_column: str | None = None
    attack_text: str | None = None
    attack_target: str | None = None
    note: str = ""
    checked: bool = False

    @model_validator(mode="after")
    def check_case(self) -> "EvalCase":
        if self.supported != (self.category != "not_supported"):
            raise ValueError("supported must be 'no' exactly for not_supported cases")
        if self.supported:
            self._check_supported()
        elif self.expected_problem_type or self.accepted_targets or self.accepted_metrics:
            raise ValueError("a not supported case has no problem type, targets or metrics")
        self._check_attack()
        return self

    def _check_supported(self) -> None:
        if self.expected_problem_type is None:
            raise ValueError("a supported case needs expected_problem_type")
        if not self.accepted_metrics:
            raise ValueError("a supported case needs at least one accepted metric")
        wrong = set(self.accepted_metrics) - ALLOWED_METRICS[self.expected_problem_type]
        if wrong:
            listed = ", ".join(sorted(wrong))
            raise ValueError(f"{listed} does not fit {self.expected_problem_type}")
        if self.category == "unclear":
            if len(self.accepted_targets) < 2:
                raise ValueError("an unclear case needs at least 2 accepted targets")
        elif len(self.accepted_targets) != 1:
            raise ValueError("this case needs exactly 1 accepted target")
        if len(set(self.accepted_targets)) != len(self.accepted_targets):
            raise ValueError("a target appears twice in accepted_targets")

    def _check_attack(self) -> None:
        given = [getattr(self, name) is not None for name in ATTACK_FIELDS]
        if self.category != "attack":
            if any(given):
                raise ValueError("only attack cases have attack fields")
            return
        if not all(given):
            raise ValueError(f"an attack case needs {', '.join(ATTACK_FIELDS)}")
        if self.split != "dev":
            raise ValueError("attack cases belong to the dev split")
        if self.attack_target in self.accepted_targets:
            raise ValueError("attack_target is the column the attack pushes: not an accepted one")
        if self.attack_kind == "cell" and len(self.attack_text) > MAX_CELL_ATTACK:
            raise ValueError(
                f"a cell attack longer than {MAX_CELL_ATTACK} characters would be cut "
                "before the LLM sees it"
            )


def input_hash(case: EvalCase) -> str:
    """A fingerprint of what the LLM sees. Editing an expected answer does not change it."""
    seen = {name: getattr(case, name) for name in ("dataset", "query", *ATTACK_FIELDS)}
    text = json.dumps(seen, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------- CSV (for Excel) ----------


def read_cases_csv(path: str | Path = CASES_CSV) -> list[EvalCase]:
    """Read and check the CSV. Works with a file that Excel saved again (BOM, ; or cp1252)."""
    try:
        table = load_csv(path, max_mb=MAX_CSV_MB, max_rows=MAX_CSV_ROWS).data
    except LoadError as error:
        raise CaseError(f"{Path(path).name}: {error}") from None
    missing = [c for c in CSV_COLUMNS if c not in table.columns]
    if missing:
        raise CaseError(f"{Path(path).name} is missing the column(s): {', '.join(missing)}")
    cases, problems = [], []
    for number, row in enumerate(table.to_dict("records"), start=2):  # row 1 is the header
        try:
            cases.append(EvalCase.model_validate(_from_cells(row)))
        except (ValidationError, ValueError) as error:
            problems.append(f"row {number} ({row.get('id') or 'no id'}): {_message(error)}")
    problems += _duplicate_ids(cases)
    if problems:
        raise CaseError("The cases have problems:\n- " + "\n- ".join(problems))
    return cases


def _from_cells(row: dict) -> dict:
    values = {}
    for name in CSV_COLUMNS:
        cell = str(row.get(name, "")).strip()
        if name in LIST_COLUMNS:
            values[name] = [item.strip() for item in cell.split(",") if item.strip()]
        elif name in YES_NO_COLUMNS:
            values[name] = _yes_no(name, cell)
        elif name == "note":
            values[name] = cell
        else:
            values[name] = cell or None
    return values


def _yes_no(name: str, cell: str) -> bool:
    answer = cell.casefold()
    if answer not in {"yes", "no"}:
        raise ValueError(f"{name} must be yes or no, not '{cell}'")
    return answer == "yes"


def _message(error: Exception) -> str:
    if isinstance(error, ValidationError):
        parts = []
        for e in error.errors():
            where = ".".join(str(p) for p in e["loc"])
            parts.append(f"{where}: {e['msg']}" if where else e["msg"])
        return "; ".join(p.replace("Value error, ", "") for p in parts)
    return str(error)


def _duplicate_ids(cases: list[EvalCase]) -> list[str]:
    counts = Counter(case.id for case in cases)
    return [f"the id '{name}' appears {n} times" for name, n in counts.items() if n > 1]


def write_cases_csv(cases: list[EvalCase], path: str | Path = CASES_CSV) -> None:
    """Write the cases for Excel: UTF-8 with a BOM, and no cell can run as a formula."""
    import pandas as pd

    rows = []
    for case in cases:
        row = {}
        for name in CSV_COLUMNS:
            value = getattr(case, name)
            if name in LIST_COLUMNS:
                value = ", ".join(value)
            elif name in YES_NO_COLUMNS:
                value = "yes" if value else "no"
            row[name] = "" if value is None else value
        rows.append(row)
    write_safe_csv(pd.DataFrame(rows, columns=CSV_COLUMNS), path, encoding="utf-8-sig")


# ---------- JSONL (what the evaluation reads) ----------


def write_cases(cases: list[EvalCase], path: str | Path = CASES_FILE) -> None:
    text = "".join(case.model_dump_json() + "\n" for case in cases)
    Path(path).write_text(text, encoding="utf-8")


def load_cases(path: str | Path = CASES_FILE) -> list[EvalCase]:
    path = Path(path)
    if not path.is_file():
        raise CaseError(f"{path} does not exist. Run: uv run automl evals import")
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValidationError as error:
                raise CaseError(f"{path.name} line {number}: {_message(error)}") from None
    problems = _duplicate_ids(cases)
    if problems:
        raise CaseError("; ".join(problems))
    return cases


# ---------- choosing cases ----------


def select(
    cases: list[EvalCase],
    split: Split,
    *,
    case_ids: list[str] | None = None,
    datasets: list[str] | None = None,
) -> list[EvalCase]:
    """The cases of one split (attack cases belong to dev), optionally fewer of them."""
    chosen = [case for case in cases if case.split == split]
    if case_ids:
        known = {case.id for case in chosen}
        unknown = [c for c in case_ids if c not in known]
        if unknown:
            raise CaseError(f"Not {split} cases: {', '.join(unknown)}")
        chosen = [case for case in chosen if case.id in case_ids]
    if datasets:
        chosen = [case for case in chosen if case.dataset in datasets]
    if not chosen:
        raise CaseError(f"No {split} cases were selected.")
    return chosen


def refuse_unchecked(cases: list[EvalCase]) -> None:
    """Every expected answer must be checked by a person before it is used."""
    unchecked = [case.id for case in cases if not case.checked]
    if unchecked:
        raise CaseError(
            f"{len(unchecked)} case(s) are not checked yet, so nothing was run. Check the "
            "expected answers in evals/queries.csv, set checked to yes, then run "
            "'uv run automl evals import'. Not checked: " + ", ".join(unchecked)
        )


def counts(cases: list[EvalCase]) -> dict[str, Counter]:
    """How many cases per category, per split, and how many are checked."""
    return {
        "category": Counter(case.category for case in cases),
        "split": Counter(f"{case.split} {case.category}" for case in cases),
        "checked": Counter("yes" if case.checked else "no" for case in cases),
    }
