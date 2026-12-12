"""Phase 12: the summary of final_results.csv, written to final_summary.md.

Every number comes from the results file. Failed runs are counted, never hidden.
normalized = (ours - dummy) / (AutoGluon - dummy), per seed, then averaged.
A win against AutoGluon is a normalized score above 1.01, a loss below 0.99, else a tie.
"""

import json

import numpy as np
import pandas as pd

from automl_agent.benchmark.scoring import normalized
from automl_agent.benchmark.summarize import NOT_MEANINGFUL, markdown_table
from automl_agent.ml.metrics import NAMES

NUMBERS = [
    "score",
    "score_shown",
    "dummy_score",
    "dummy_shown",
    "cv_score",
    "time_limit_seconds",
    "tool_seconds",
    "llm_calls",
    "llm_tokens",
    "llm_seconds",
    "rounds_done",
    "best_round",
    "trials",
]
TIE = 0.01  # normalized within 1 +/- this: a tie with AutoGluon
AUTOGLUON, AUTOGLUON_LONG = "AG", "AG30"


def _prepared(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    for column in NUMBERS:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["seed"] = rows["seed"].astype(int)
    return rows.groupby(["dataset", "seed", "variant"], sort=False).tail(1)


def _mean_spread(values) -> str:
    values = [v for v in values if v is not None and not pd.isna(v)]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{np.mean(values):.4f} +/- {np.std(values):.4f}"


def per_seed(rows: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    """One line per dataset, seed and variant, with its normalized score."""
    found = []
    for (dataset, seed), part in rows.groupby(["dataset", "seed"], sort=False):
        by_variant = {r["variant"]: r for _, r in part.iterrows()}
        ag = by_variant.get(AUTOGLUON)
        for variant in variants:
            row = by_variant.get(variant)
            if row is None:
                continue
            value = None
            if row["status"] == "ok" and ag is not None and ag["status"] == "ok":
                value = normalized(row["score"], ag["score"], row["dummy_score"])
            found.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "variant": variant,
                    "status": row["status"],
                    "score": row["score_shown"],
                    "cv": row["cv_score"],
                    "normalized": value,
                    "ag_ok": ag is not None and ag["status"] == "ok",
                }
            )
    return pd.DataFrame(found)


def dataset_table(rows: pd.DataFrame, seeds: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    lines = []
    for dataset, part in rows.groupby("dataset", sort=False):
        metric = NAMES.get(part["metric"].iloc[0], part["metric"].iloc[0])
        ag = part[(part["variant"] == AUTOGLUON) & (part["status"] == "ok")]
        line = {
            "dataset": dataset,
            "metric": metric,
            "dummy": _mean_spread(part.loc[part["status"] == "ok", "dummy_shown"].unique()),
            "AutoGluon": _mean_spread(ag["score_shown"]),
        }
        for variant in variants:
            mine = part[part["variant"] == variant]
            ok = mine[mine["status"] == "ok"]
            norm = seeds[(seeds["dataset"] == dataset) & (seeds["variant"] == variant)]
            values = [v for v in norm["normalized"] if v is not None and not pd.isna(v)]
            no_meaning = not norm.empty and len(values) == 0 and norm["ag_ok"].any()
            line[f"{variant} (test)"] = _mean_spread(ok["score_shown"])
            line[f"{variant} normalized"] = NOT_MEANINGFUL if no_meaning else _mean_spread(values)
            line[f"{variant} ok/failed"] = f"{len(ok)}/{len(mine) - len(ok)}"
        lines.append(line)
    return pd.DataFrame(lines)


def differences(seeds: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Mean normalized difference per dataset, over the seeds where both finished."""
    lines = []
    for dataset, part in seeds.groupby("dataset", sort=False):
        line = {"dataset": dataset}
        for first, second in pairs:
            a = part[part["variant"] == first].set_index("seed")["normalized"]
            b = part[part["variant"] == second].set_index("seed")["normalized"]
            both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            gap = both["a"] - both["b"]
            line[f"{first} - {second}"] = _mean_spread(gap.tolist()) if len(gap) else "-"
        lines.append(line)
    return pd.DataFrame(lines)


def wins(seeds: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    lines = []
    for variant in variants:
        values = seeds.loc[seeds["variant"] == variant, "normalized"].dropna()
        lines.append(
            {
                "variant": variant,
                "wins": int((values > 1 + TIE).sum()),
                "ties": int(((values >= 1 - TIE) & (values <= 1 + TIE)).sum()),
                "losses": int((values < 1 - TIE).sum()),
                "runs compared": len(values),
            }
        )
    return pd.DataFrame(lines)


def llm_table(rows: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    lines = []
    for variant in variants:
        mine = rows[(rows["variant"] == variant) & (rows["status"] == "ok")]
        if mine.empty:
            continue
        kept = (mine["best_round"] > 0).sum()
        lines.append(
            {
                "variant": variant,
                "runs": len(mine),
                "LLM calls per run": f"{mine['llm_calls'].mean():.2f}",
                "tokens per run": f"{mine['llm_tokens'].mean():.0f}",
                "LLM seconds per run": f"{mine['llm_seconds'].mean():.1f}",
                "minutes per run": f"{mine['tool_seconds'].mean() / 60:.1f}",
                "LLM rounds tried per run": f"{mine['rounds_done'].mean():.2f}",
                "runs where an LLM round won": int(kept),
                "tuning trials per run": f"{mine['trials'].mean():.0f}",
            }
        )
    return pd.DataFrame(lines)


def stop_codes(rows: pd.DataFrame, variants: list[str]) -> list[str]:
    lines = []
    for variant in variants:
        mine = rows[(rows["variant"] == variant) & (rows["status"] == "ok")]
        if not mine.empty and (mine["llm_model"] != "").any():
            counts = mine["stop_code"].value_counts()
            lines.append(f"- {variant}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return lines


def same_inputs_problems(rows: pd.DataFrame) -> list[str]:
    """Any variant or AutoGluon row whose rows or dropped columns differ from C's."""
    problems = []
    for (dataset, seed), part in rows.groupby(["dataset", "seed"], sort=False):
        ok = part[part["status"] == "ok"]
        base = ok[ok["variant"] == "C"]
        if base.empty:
            continue
        reference = base.iloc[0]
        for _, row in ok.iterrows():
            if row["variant"] == AUTOGLUON_LONG:
                continue
            same = row["train_rows_hash"] == reference["train_rows_hash"]
            same = same and row["test_rows_hash"] == reference["test_rows_hash"]
            same = same and set(json.loads(row["dropped_columns"] or "{}")) == set(
                json.loads(reference["dropped_columns"] or "{}")
            )
            if not same:
                problems.append(f"- {dataset} seed {seed} {row['variant']}: other inputs than C")
    return problems


def failures(rows: pd.DataFrame) -> list[str]:
    failed = rows[rows["status"] != "ok"]
    return [
        f"- {r['dataset']} seed {r['seed']} {r['variant']}: {r['error']}"
        for _, r in failed.iterrows()
    ]


def long_table(rows: pd.DataFrame, phase5: pd.DataFrame) -> pd.DataFrame:
    """AutoGluon with its Phase 5 limit and with 30 minutes, next to ours and the dummy."""
    lines = []
    long = rows[rows["variant"] == AUTOGLUON_LONG]
    for _, row in long.iterrows():
        dataset, seed = row["dataset"], int(row["seed"])
        old = phase5[
            (phase5["dataset"] == dataset)
            & (phase5["seed"].astype(int) == seed)
            & (phase5["tool"] == "autogluon")
        ]
        ours5 = phase5[
            (phase5["dataset"] == dataset)
            & (phase5["seed"].astype(int) == seed)
            & (phase5["tool"] == "ours")
        ]
        mine = rows[(rows["dataset"] == dataset) & (rows["seed"] == seed)]
        line = {
            "dataset": dataset,
            "seed": seed,
            "dummy": _first(ours5, "dummy_shown"),
            "ours, Phase 5": _first(ours5, "score_shown"),
        }
        for variant in ("C", "A"):
            line[f"ours {variant}"] = _first(mine[mine["variant"] == variant], "score_shown")
        limit = _first(old, "time_limit_seconds")
        name = f"AutoGluon {float(limit) / 60:g} min" if limit != "-" else "AutoGluon (Phase 5)"
        line["AutoGluon, Phase 5 limit"] = f"{_first(old, 'score_shown')} ({name})"
        line["AutoGluon 30 min"] = (
            f"{row['score_shown']:.4f}" if row["status"] == "ok" else f"failed: {row['error']}"
        )
        lines.append(line)
    return pd.DataFrame(lines)


def _first(part: pd.DataFrame, column: str) -> str:
    ok = part[part["status"] == "ok"]
    if ok.empty:
        return "-"
    value = pd.to_numeric(ok[column], errors="coerce").iloc[-1]
    return "-" if pd.isna(value) else f"{value:.4f}"


def markdown(rows: pd.DataFrame, phase5: pd.DataFrame, variants: list[str]) -> str:
    rows = _prepared(rows)
    seeds = per_seed(rows, variants)
    llm_variants = [
        v for v in variants if (rows.loc[rows["variant"] == v, "llm_model"] != "").any()
    ]
    parts = [
        "# Phase 12 final benchmark",
        "",
        "Variants of our tool: " + ", ".join(variants) + " (A = up to 3 LLM rounds, B = 1, "
        "C = none), all with the same rows, folds, seed and time limit. AutoGluon (AG) on the "
        "same inputs. Test scores in normal units (lower is better for log loss, RMSE and "
        "RMSLE). Mean +/- spread over the seeds.",
        "",
        "normalized = (ours - dummy) / (AutoGluon - dummy): 0 = dummy, 1 = equal to AutoGluon.",
        "",
        "## Per dataset",
        "",
        markdown_table(dataset_table(rows, seeds, variants)),
        "",
        "## Differences between variants (normalized, same seeds)",
        "",
        markdown_table(differences(seeds, [("A", "B"), ("B", "C"), ("A", "C")])),
        "",
        "## Against AutoGluon, per run",
        "",
        markdown_table(wins(seeds, variants)),
    ]
    if not seeds.empty:
        overall = seeds.groupby("variant")["normalized"].apply(
            lambda v: _mean_spread(v.dropna().tolist())
        )
        parts += ["", "Average normalized score over all runs:"]
        parts += [f"- {v}: {overall.get(v, '-')}" for v in variants]
    llm = llm_table(rows, variants)
    if not llm.empty:
        parts += ["", "## Time and LLM use", "", markdown_table(llm)]
    codes = stop_codes(rows, llm_variants)
    if codes:
        parts += ["", "Why the agent loop stopped (runs):", *codes]
    long = long_table(rows, phase5)
    if not long.empty:
        parts += ["", "## AutoGluon with more time", "", markdown_table(long)]
    parts += ["", "## Same inputs check", ""]
    parts += same_inputs_problems(rows) or [
        "Every variant and AutoGluon used C's rows and columns."
    ]
    parts += ["", "## Failed runs", ""]
    parts += failures(rows) or ["None."]
    return "\n".join(parts) + "\n"
