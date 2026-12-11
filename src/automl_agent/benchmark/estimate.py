"""How long will a benchmark take on this computer? Printed before a long run.

Our time limit is firm: from the end of the split, the leakage checks, EDA, training,
tuning, the final fit and the test end within it (at most 10% late). Loading, cleaning
and the split come before it and grow with the rows (about 0.7 s per 1,000 rows, as
measured on Credit Card Fraud). AutoGluon's run is its limit plus a part for starting,
loading and predicting that grows with the rows, and it can end later, so "at most"
adds 50%.
When finished runs of the same dataset and tool exist, their real time is used instead.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from automl_agent.benchmark.datasets import Dataset
from automl_agent.benchmark.results import is_done, latest

FIXED_SECONDS = {"ours": 0, "autogluon": 60}
SECONDS_PER_1000_ROWS = {"ours": 0.7, "autogluon": 0.5}
WORST_FACTOR = {"ours": 1.1, "autogluon": 1.5}


@dataclass
class Estimate:
    runs_left: int
    likely_seconds: float
    worst_seconds: float
    lines: list[str]


def run_seconds(tool: str, limit: float, n_rows: int) -> float:
    return limit + FIXED_SECONDS[tool] + SECONDS_PER_1000_ROWS[tool] * n_rows / 1000


def estimate(
    datasets: list[Dataset],
    our_seeds: list[int],
    ag_seeds: list[int],
    rows: pd.DataFrame,
    limit_for: Callable[[Dataset], float],
    rows_in: Callable[[Dataset], int],
    retry_failed: bool = False,
) -> Estimate:
    likely = worst = 0.0
    left = 0
    lines = []
    for dataset in datasets:
        limit, n_rows = limit_for(dataset), rows_in(dataset)
        for tool, seeds in (("ours", our_seeds), ("autogluon", ag_seeds)):
            todo = [s for s in seeds if not is_done(rows, dataset.name, s, tool, retry_failed)]
            if not todo:
                continue
            limits = set()
            for seed in todo:
                own_limit = _limit_of_our_run(rows, dataset, seed, tool) or limit
                limits.add(own_limit / 60)
                each = _past_seconds(rows, dataset.name, tool)
                each = each if each is not None else run_seconds(tool, own_limit, n_rows)
                likely += each
                worst += max(each, run_seconds(tool, own_limit, n_rows)) * WORST_FACTOR[tool]
            left += len(todo)
            shown_limits = "/".join(f"{m:g}" for m in sorted(limits))
            lines.append(
                f"{dataset.name:<18} {n_rows:>7,} rows  {tool:<10} seeds "
                f"{','.join(map(str, todo)):<6} limit {shown_limits} min  "
                f"~{each / 60:4.1f} min each"
            )
    return Estimate(left, likely, worst, lines)


def _limit_of_our_run(rows, dataset: Dataset, seed: int, tool: str) -> float | None:
    """AutoGluon always gets exactly the limit our run of that seed had."""
    if tool != "autogluon":
        return None
    ours = latest(rows, dataset.name, seed, "ours")
    if ours is None or ours["status"] != "ok":
        return None
    return float(ours["time_limit_seconds"])


def _past_seconds(rows: pd.DataFrame, dataset: str, tool: str) -> float | None:
    done = rows[(rows["dataset"] == dataset) & (rows["tool"] == tool) & (rows["status"] == "ok")]
    if done.empty:
        return None
    return float(pd.to_numeric(done["seconds"]).mean())


def as_text(found: Estimate) -> str:
    if not found.runs_left:
        return "Nothing left to run: every run already has a row in the results file."
    return "\n".join(
        [
            *found.lines,
            f"{found.runs_left} runs left. Likely {found.likely_seconds / 3600:.1f} hours, "
            f"at most about {found.worst_seconds / 3600:.1f} hours.",
            "Runs go one after another, so the tools never share the CPU.",
        ]
    )
