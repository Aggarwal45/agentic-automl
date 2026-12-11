"""Read the prompt files in agent/prompts and fill them in.

Each file starts with "version: N". The version is saved with every LLM call and is
part of the cache key, so a changed prompt never reuses an old answer.
Templates use string.Template ($name), so the braces of JSON need no escaping.
"""

import json
import re
from pathlib import Path
from string import Template

from pydantic import BaseModel

from automl_agent.agent.limits import estimate_messages
from automl_agent.agent.llm_base import Message
from automl_agent.agent.llm_client import RETRY_RESERVE_TOKENS

PROMPTS = Path(__file__).parent / "prompts"
MAX_GOAL_LENGTH = 500
BLOCK_TAGS = re.compile(
    r"</?\s*(dataset|goal|schema|default_plan|results|facts)\s*>", re.IGNORECASE
)
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]+")


def read_prompt(name: str) -> tuple[str, str]:
    """(version, template text) of one prompt file."""
    first, _, text = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").partition("\n")
    if not first.startswith("version:"):
        raise ValueError(f"The prompt file {name}.txt must start with 'version: N'")
    return first.removeprefix("version:").strip(), text.strip()


def prompt_version(name: str) -> str:
    """Task version and system version together, for example "1.1"."""
    return f"{read_prompt(name)[0]}.{read_prompt('system')[0]}"


def clean_goal(goal: str) -> str:
    """The user's goal: no control characters and no block tags, at most 500 characters."""
    goal = BLOCK_TAGS.sub(" ", CONTROL.sub(" ", goal)).strip()
    return goal[:MAX_GOAL_LENGTH]


def safe_block(text: str) -> str:
    """Dataset text cannot contain a closing tag: < and > in data are escaped already,
    and any tag that is left is removed here as a second safety net."""
    return BLOCK_TAGS.sub(" ", text)


def schema_text(model: type[BaseModel]) -> str:
    """The JSON schema without titles, in one line, to save tokens."""
    return json.dumps(_without_titles(model.model_json_schema()), separators=(",", ":"))


def _without_titles(value):
    if isinstance(value, dict):
        return {k: _without_titles(v) for k, v in value.items() if k != "title"}
    if isinstance(value, list):
        return [_without_titles(v) for v in value]
    return value


def build_messages(
    name: str, *, goal: str, dataset: str, schema: str, **values: str
) -> list[Message]:
    _, system = read_prompt("system")
    _, template = read_prompt(name)
    user = Template(template).substitute(
        goal=clean_goal(goal), dataset=safe_block(dataset), schema=schema, **values
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def dataset_budget(name: str, max_input_tokens: int, **parts: str) -> int:
    """How many tokens are left for the dataset text, after everything else.

    Room for one retry is kept free, so a retry still fits in LLM_MAX_INPUT_TOKENS."""
    empty = build_messages(name, dataset="", **parts)
    margin = max_input_tokens // 20  # 5% for the rough token estimate
    used = estimate_messages(empty) + margin + RETRY_RESERVE_TOKENS
    return max(max_input_tokens - used, 0)
