"""The final explanation (Phase 7): the LLM writes it, our code checks every number.

The LLM gets a list of facts written by our code from the saved results. Every number
in its text must be one of those numbers, as it is or rounded. A wrong number is sent
back once; if the second text is wrong too, a standard text made from the same facts
is used. Section 4, rule 5: the LLM may explain a score but never create one.

It runs after the winner was saved and the test set was opened once, so the facts may
include the test score. The reviews of the loop never see it.
"""

import json
from pathlib import Path

from pydantic import BaseModel

from automl_agent.agent.llm_base import InvalidAnswer
from automl_agent.agent.llm_client import LLMClient, parse_json
from automl_agent.agent.loop import AGENT_LOG_FILE
from automl_agent.agent.numbers import wrong_numbers
from automl_agent.agent.prompt_files import (
    build_messages,
    prompt_version,
    safe_block,
    schema_text,
)
from automl_agent.ml.metrics import NAMES, shown
from automl_agent.schemas import Explanation

EXPLANATION_FILE = "explanation.json"
EXPLAIN = "explain_results"
MAX_ANSWERS = 2  # one answer and one retry
# Stop reasons that hold LLM text: the facts use our own words, so that a number the
# LLM wrote can never become a fact.
OWN_WORDS = {
    "review_stop": "the LLM review said stop.",
    "no_review": "no valid review came from the LLM.",
    "failed": "the new plan could not be trained.",
}


class Fact(BaseModel):
    text: str
    source: str  # "llm" or "template"
    provider: str | None = None
    model: str | None = None
    problems: list[str] = []


# ---------- the facts ----------


def read_facts(run_dir: Path) -> dict:
    """The numbers of the run, from saved files only."""

    def read(name: str):
        path = run_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    task, winner, split = read("task.json"), read("winner.json"), read("split.json")
    metric = task["metric"]
    return {
        "metric": metric,
        "metric_name": NAMES[metric],
        "target": task["target"],
        "rows_train": split["rows_train"],
        "rows_test": split["rows_test"],
        "n_folds": split["n_folds"],
        "log": read(AGENT_LOG_FILE),
        "winner": winner["model"],
        "winner_cv": shown(metric, winner["mean"]),
        "winner_spread": winner["std"],
        "scores": read("test/scores.json"),
    }


def facts_text(f: dict) -> str:
    """The facts in plain lines. Every number the LLM may use is written here."""
    lower = f["metric"] in {"log_loss", "rmse", "mae", "rmsle"}
    name = f["metric_name"]
    lines = [
        f"Metric: {name} ({'lower' if lower else 'higher'} is better). Target: {f['target']}.",
        f"Training rows: {f['rows_train']}. Test rows: {f['rows_test']}. "
        f"CV folds: {f['n_folds']}, the same for every plan and model.",
    ]
    log = f["log"]
    if log:
        lines.append(f"Plans trained by the agent: {len(log['rounds'])}.")
        for r in log["rounds"]:
            changes = "; ".join(c["what"] for c in r["changes"]) or "no changes"
            score = (
                "no model finished"
                if r["score"] is None
                else (
                    f"best model {r['best_model']}, CV {name} {r['score']:.4f} "
                    f"(spread {r['spread']:.4f})"
                )
            )
            line = f"Round {r['number']} ({r['made_by']}; {changes}): {score}."
            if r["gain"] is not None:
                line += f" Mean gain over the folds {r['gain']:+.4f}, needed more than "
                line += f"{r['needed']:.4f}."
            line += " Kept as the best plan." if r["kept"] else " Not kept."
            lines.append(line)
        lines.append(f"The agent stopped because: {stop_text(log)}")
        lines.append(f"Best plan: round {log['best_round']}.")
    lines.append(
        f"Winner after tuning: {f['winner']}, CV {name} {f['winner_cv']:.4f} "
        f"(spread {f['winner_spread']:.4f})."
    )
    s = f["scores"]
    if s:
        low, high = s["interval"]
        lines.append(
            f"Test {name}: {s['shown']:.4f}, 95% range {low:.4f} to {high:.4f}, on "
            f"{s['rows']} test rows (opened once, after the winner was saved). "
            f"A simple guess scores {s['dummy_shown']:.4f} on the test rows."
        )
    return "\n".join(lines)


def stop_text(log: dict) -> str:
    return OWN_WORDS.get(log["stop_code"], log["stop_reason"])


def template_text(f: dict) -> str:
    """The standard text: made only from the facts, so its numbers are always right."""
    name = f["metric_name"]
    log = f["log"]
    parts = []
    if log:
        tried = len(log["rounds"])
        parts.append(
            f"The agent trained {tried} plan(s) on the same {f['n_folds']} CV folds and "
            f"kept round {log['best_round']}, the best by the comparison rule."
        )
        parts.append(f"It stopped because: {stop_text(log)}")
    parts.append(
        f"After tuning, {f['winner']} won with a CV {name} of {f['winner_cv']:.4f} "
        f"(spread {f['winner_spread']:.4f})."
    )
    s = f["scores"]
    if s:
        low, high = s["interval"]
        parts.append(
            f"On the {s['rows']} locked test rows it scored {s['shown']:.4f} "
            f"(95% range {low:.4f} to {high:.4f}); a simple guess scores "
            f"{s['dummy_shown']:.4f}."
        )
    return " ".join(parts)


# ---------- asking the LLM ----------


def explain(client: LLMClient, goal: str, run_dir: Path) -> Fact:
    """The explanation for the report, by the LLM if it gets the numbers right."""
    f = read_facts(run_dir)
    facts = facts_text(f)

    def check(text: str) -> str:
        found = parse_json(text, Explanation).text
        wrong = wrong_numbers(found, facts)
        if wrong:
            raise InvalidAnswer(
                [
                    f"these numbers are not in <facts>: {', '.join(wrong)}. Use only numbers "
                    "from <facts>, as they are or rounded, and compute no new ones"
                ]
            )
        return found

    messages = build_messages(
        EXPLAIN, goal=goal, dataset="", schema=schema_text(Explanation), facts=safe_block(facts)
    )
    answer = client.ask(
        EXPLAIN,
        prompt_version(EXPLAIN),
        messages,
        check,
        max_attempts=MAX_ANSWERS,
        use_cache=False,
    )
    if answer.value is not None:
        return Fact(
            text=answer.value,
            source="llm",
            provider=answer.provider,
            model=answer.model,
            problems=answer.problems,
        )
    return Fact(text=template_text(f), source="template", problems=answer.problems)


def explainer(client: LLMClient, goal: str):
    """The callback for run_file: writes explanation.json in the run folder."""

    def make(run_dir: Path) -> dict:
        return explain(client, goal, Path(run_dir)).model_dump()

    return make
