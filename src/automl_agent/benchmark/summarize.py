"""The benchmark table: dummy, ours and AutoGluon on the same rows, per dataset.

Failed runs are counted, never hidden. The normalized score is computed per seed and
then averaged. CV scores stand next to test scores, so a weak result can be explained
with CV results only, without looking at the test set again.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from automl_agent.benchmark.results import FIRM, OVER_LIMIT, SOFT_OLD
from automl_agent.benchmark.scoring import normalized
from automl_agent.ml.metrics import NAMES, shown

WEAK = 0.8  # below this, the dataset gets a closer look (CV only)
NOT_MEANINGFUL = "not meaningful"
NUMBERS = [
    "score",
    "score_shown",
    "dummy_score",
    "dummy_shown",
    "cv_score",
    "cv_spread",
    "seconds",
    "tool_seconds",
    "time_limit_seconds",
]
TOOL_NAMES = {"ours": "ours", "autogluon": "AutoGluon"}


@dataclass
class PairResult:
    dataset: str
    seed: int
    metric: str
    ours: float | None
    autogluon: float | None
    dummy: float | None
    normalized: float | None  # None: not meaningful, or a run failed
    note: str


def newest_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The newest row of each (dataset, seed, tool): a retried run replaces the failed one."""
    rows = rows.copy()
    for column in NUMBERS:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["seed"] = rows["seed"].astype(int)
    return rows.groupby(["dataset", "seed", "tool"], sort=False).tail(1)


def pairs(rows: pd.DataFrame) -> list[PairResult]:
    found = []
    newest = newest_rows(rows)
    for (dataset, seed), part in newest.groupby(["dataset", "seed"], sort=False):
        by_tool = {r["tool"]: r for _, r in part.iterrows()}
        ours, ag = by_tool.get("ours"), by_tool.get("autogluon")
        metric = (ours if ours is not None else ag)["metric"]
        ok = {t: r for t, r in by_tool.items() if r["status"] == "ok"}
        dummy = next((ok[t]["dummy_score"] for t in ("ours", "autogluon") if t in ok), None)
        value, note = None, ""
        if "ours" in ok and "autogluon" in ok:
            value = normalized(ok["ours"]["score"], ok["autogluon"]["score"], dummy)
            note = NOT_MEANINGFUL if value is None else ""
            if not np.isclose(ok["autogluon"]["dummy_score"], dummy, rtol=1e-6, atol=1e-9):
                note = "dummy differs between tools: check the split"
        elif ours is not None and ours["status"] == "deferred":
            note = "ours: planned for Phase 12"
        else:
            failed = [t for t in ("ours", "autogluon") if t not in ok]
            note = "failed or missing: " + ", ".join(failed)
        found.append(
            PairResult(
                dataset=dataset,
                seed=int(seed),
                metric=metric,
                ours=ok["ours"]["score"] if "ours" in ok else None,
                autogluon=ok["autogluon"]["score"] if "autogluon" in ok else None,
                dummy=dummy,
                normalized=value,
                note=note,
            )
        )
    return found


def _mean_spread(values: list[float]) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{np.mean(values):.4f} +/- {np.std(values):.4f}"


def dataset_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per dataset: mean +/- spread over seeds, shown values (RMSE as positive)."""
    newest = newest_rows(rows)
    lines = []
    all_pairs = pairs(rows)
    for dataset, part in newest.groupby("dataset", sort=False):
        metric = part["metric"].iloc[0]
        ok = part[part["status"] == "ok"]
        ours, ag = ok[ok["tool"] == "ours"], ok[ok["tool"] == "autogluon"]
        mine = [p for p in all_pairs if p.dataset == dataset]

        def failed(tool: str, part=part) -> int:
            return int(((part["tool"] == tool) & (part["status"] == "failed")).sum())

        values = [p.normalized for p in mine if p.normalized is not None]
        not_meaningful = sum(p.note == NOT_MEANINGFUL for p in mine)
        norm = _mean_spread(values)
        if not values and not_meaningful:
            norm = NOT_MEANINGFUL
        elif not_meaningful:
            norm += f" ({not_meaningful} seed(s) not meaningful)"
        lines.append(
            {
                "dataset": dataset,
                "metric": NAMES[metric],
                "seeds ok (ours / AG)": f"{len(ours)} / {len(ag)}",
                "failed (ours / AG)": f"{failed('ours')} / {failed('autogluon')}",
                "ours deferred to Phase 12": int(
                    ((part["tool"] == "ours") & (part["status"] == "deferred")).sum()
                ),
                "dummy (test)": _mean_spread(list(ours["dummy_shown"])),
                "ours (test)": _mean_spread(list(ours["score_shown"])),
                "AutoGluon (test)": _mean_spread(list(ag["score_shown"])),
                "ours (CV)": _mean_spread([shown(metric, v) for v in ours["cv_score"]]),
                "AutoGluon (own validation)": _mean_spread(
                    [shown(metric, v) for v in ag["cv_score"]]
                ),
                "normalized": norm,
                "weak (< 0.8)": "yes" if values and np.mean(values) < WEAK else "",
                "our winners": ", ".join(sorted(set(ours["model"]))),
            }
        )
    return pd.DataFrame(lines)


def average_normalized(rows: pd.DataFrame) -> float | None:
    """Mean over datasets of each dataset's mean normalized score (meaningful seeds only)."""
    by_dataset: dict[str, list[float]] = {}
    for p in pairs(rows):
        if p.normalized is not None:
            by_dataset.setdefault(p.dataset, []).append(p.normalized)
    if not by_dataset:
        return None
    return float(np.mean([np.mean(v) for v in by_dataset.values()]))


def seed_table(rows: pd.DataFrame) -> pd.DataFrame:
    lines = []
    for p in pairs(rows):

        def show(value, metric=p.metric):
            return "-" if value is None else f"{shown(metric, value):.4f}"

        lines.append(
            {
                "dataset": p.dataset,
                "seed": p.seed,
                "dummy": show(p.dummy),
                "ours": show(p.ours),
                "AutoGluon": show(p.autogluon),
                "normalized": "-" if p.normalized is None else f"{p.normalized:.3f}",
                "note": p.note,
            }
        )
    return pd.DataFrame(lines)


# ---------- time ----------


def time_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Real seconds per tool and kind of limit, over the newest run of each seed."""
    newest = newest_rows(rows)
    timed = newest[newest["tool_seconds"].notna()]
    lines = []
    for (tool, kind), part in timed.groupby(["tool", "limit_kind"], sort=False):
        share = part["tool_seconds"] / part["time_limit_seconds"]
        lines.append(
            {
                "tool": TOOL_NAMES.get(tool, tool),
                "limit": kind,
                "runs": len(part),
                "average real seconds": f"{part['tool_seconds'].mean():.0f}",
                "average share of the limit": f"{share.mean():.0%}",
                "longest": f"{part['tool_seconds'].max():.0f} s ({share.max():.0%})",
                "over limit + 10%": int((part["over_limit"] == "yes").sum()),
            }
        )
    return pd.DataFrame(lines)


def late_runs(rows: pd.DataFrame) -> list[str]:
    newest = newest_rows(rows)
    late = newest[newest["over_limit"] == "yes"]
    return [
        f"- {r['dataset']} seed {r['seed']}, {TOOL_NAMES.get(r['tool'], r['tool'])}: "
        f"{r['tool_seconds']:.0f} s for a {r['time_limit_seconds']:.0f} s limit ({r['limit_kind']})"
        for _, r in late.iterrows()
    ]


def soft_limit_note(rows: pd.DataFrame) -> list[str]:
    newest = newest_rows(rows)
    old = newest[(newest["tool"] == "ours") & (newest["limit_kind"] == SOFT_OLD)]
    if old.empty:
        return []
    names = ", ".join(dict.fromkeys(old["dataset"]))
    return [
        f"Note: our runs on {names} (the first batch) used the old soft time limit. Tuning",
        "could start a new trial shortly before its deadline, and the winner's final fit and",
        "the test came on top, so these runs took up to "
        f"{old['tool_seconds'].max():.0f} s. Their scores are kept as they were.",
        "Since then our limit is firm: training, tuning, the final fit and the test end within",
        "the limit. Our tool runs these datasets again in Phase 12.",
    ]


def whole_run_note(rows: pd.DataFrame) -> list[str]:
    newest = newest_rows(rows)
    old = newest[(newest["tool"] == "ours") & (newest["limit_kind"] == FIRM)]
    if old.empty:
        return []
    names = ", ".join(dict.fromkeys(old["dataset"]))
    return [
        "",
        f"Note: our runs on {names} (the second batch) had a firm limit whose clock started",
        "before loading the CSV, so loading, cleaning and the split were inside their limit",
        "and their tool seconds are the whole run. Since then our clock starts after the",
        "split, like AutoGluon's.",
    ]


def time_section(rows: pd.DataFrame) -> list[str]:
    late = late_runs(rows) or ["- none"]
    return [
        "## Time",
        "",
        "Real seconds of each tool itself. Ours (firm, from the split): from the end of the",
        "split to the saved test scores (leakage checks, EDA, training, tuning, final fit,",
        "test). AutoGluon: its fit and predict steps, with starting Python and loading",
        "AutoGluon. Loading, cleaning and the split are done once for both tools and are not",
        "counted for either.",
        "",
        markdown_table(time_table(rows)),
        "",
        f"Runs more than {OVER_LIMIT - 1:.0%} over their limit:",
        "",
        *late,
        "",
        *soft_limit_note(rows),
        *whole_run_note(rows),
    ]


def markdown(rows: pd.DataFrame) -> str:
    """The summary file. Numbers come from the results CSV only."""
    average = average_normalized(rows)
    parts = [
        "# Phase 5 benchmark summary",
        "",
        "Same cleaned rows, same split, same dropped columns, same metric and the same time",
        "limit for both tools. Test scores are shown in normal units (lower is better for",
        "log loss, RMSE and RMSLE). Mean +/- spread over the seeds.",
        "",
        "normalized = (ours - dummy) / (AutoGluon - dummy): 0 = dummy, 1 = equal to AutoGluon.",
        "",
        "## Per dataset",
        "",
        markdown_table(dataset_table(rows)),
        "",
        "## Per seed",
        "",
        markdown_table(seed_table(rows)),
        "",
        "Average normalized score over datasets: " + ("-" if average is None else f"{average:.3f}"),
        "",
        *time_section(rows),
        "",
    ]
    return "\n".join(parts)


def markdown_table(frame: pd.DataFrame) -> str:
    """A simple Markdown table (no extra package needed)."""
    if frame.empty:
        return "(no results yet)"
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])
