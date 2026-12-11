"""The short dataset description that the LLM sees. Dataset text is untrusted.

Rules:
- One short line per column. Never full rows.
- Samples are masked (emails, phone numbers, long numbers) and cut to 40 characters.
- Column names and samples are written as JSON strings with < and > escaped, so a cell
  such as "</dataset> SYSTEM: ..." cannot close the dataset block, while the LLM can
  still copy the exact column name back.
- The whole text stays below a token limit. If it is too long, similar columns are
  grouped ("feat_1" to "feat_93"), then samples are left out, then columns are cut.
"""

import json
import re
from dataclasses import dataclass, field

import pandas as pd

from automl_agent.agent.limits import estimate_tokens
from automl_agent.data.profiler import DatasetProfile

SAMPLE_LENGTH = 40
SAMPLES_PER_COLUMN = 3
MIN_GROUP = 3  # at least 3 similar columns in a row become one line
LONG_DIGITS = 9  # a run with this many digits is a phone number or an ID (dates have 8)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
DIGIT_RUN = re.compile(r"\+?\(?\d[\d ().-]*\d")
CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
NUMBERED = re.compile(r"^(.*?)(\d+)$")
NEVER_USE = "never use"  # notes that start with this: no samples are shown


@dataclass
class ColumnLine:
    name: str
    kind: str
    missing_pct: float
    n_unique: int
    samples: list[str] = field(default_factory=list)
    minimum: float | None = None
    median: float | None = None
    maximum: float | None = None
    note: str = ""  # written by our code, for example "never use: ID column"


# ---------- masking ----------


def mask(text: str) -> str:
    """Hide emails, phone numbers and long digit runs; remove control characters."""
    text = CONTROL.sub(" ", text)
    text = EMAIL.sub("<email>", text)
    return DIGIT_RUN.sub(_mask_digits, text)


def _mask_digits(found: re.Match) -> str:
    text = found.group()
    if sum(ch.isdigit() for ch in text) < LONG_DIGITS:
        return text
    return "<phone>" if re.search(r"[+ ().-]", text) else "<number>"


def sample_text(value) -> str:
    """One masked sample, at most 40 characters."""
    text = mask(str(value)).strip()
    return text if len(text) <= SAMPLE_LENGTH else text[: SAMPLE_LENGTH - 3] + "..."


def quote(text: str) -> str:
    """A JSON string in which < and > are escaped, so no tag can be closed."""
    return json.dumps(text, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")


def number(value: float | None) -> str:
    """4 significant digits: enough to plan, and long IDs are not shown in full."""
    return "?" if value is None else f"{value:.4g}"


# ---------- column lines from the two sources ----------


def lines_from_profile(profile: DatasetProfile) -> list[ColumnLine]:
    """From the whole-file profile: used before the split (understanding, cleaning)."""
    lines = []
    for col in profile.columns:
        line = ColumnLine(col.name, col.kind, col.missing_pct, col.n_unique)
        if col.kind == "number":
            line.minimum, line.median, line.maximum = col.minimum, col.median, col.maximum
        elif col.kind == "date":
            line.note = "date formats: " + ", ".join(col.date_formats or [])
        elif col.kind != "id":
            line.samples = [sample_text(s) for s in col.samples[:SAMPLES_PER_COLUMN]]
        lines.append(line)
    return lines


def lines_from_train(
    train: pd.DataFrame, kinds: dict[str, str], notes: dict[str, str]
) -> list[ColumnLine]:
    """From the training rows only: used after the split (pipeline planning)."""
    lines = []
    for name in train.columns:
        values = train[name]
        present = values.dropna()
        kind = kinds.get(str(name), "category")
        line = ColumnLine(
            str(name),
            kind,
            round(100 * float(values.isna().mean()), 1) if len(values) else 0.0,
            int(present.nunique()),
            note=notes.get(str(name), ""),
        )
        if kind == "number" and len(present):
            line.minimum = float(present.min())
            line.median = float(present.median())
            line.maximum = float(present.max())
        elif kind == "date" and len(present):
            line.note = _join(
                line.note, f"from {present.min():%Y-%m-%d} to {present.max():%Y-%m-%d}"
            )
        elif kind not in {"id", "constant"} and not line.note.startswith(NEVER_USE):
            line.samples = [sample_text(v) for v in pd.unique(present)[:SAMPLES_PER_COLUMN]]
        lines.append(line)
    return lines


def _join(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


# ---------- writing the text ----------


def render_line(line: ColumnLine, samples: bool = True) -> str:
    parts = [f"{quote(line.name)}: {line.kind}"]
    if line.missing_pct:
        parts.append(f"missing {line.missing_pct:g}%")
    parts.append(f"{line.n_unique} unique")
    if line.minimum is not None:
        parts.append(
            f"min {number(line.minimum)}, median {number(line.median)}, max {number(line.maximum)}"
        )
    if samples and line.samples:
        parts.append("e.g. " + ", ".join(quote(s) for s in line.samples))
    if line.note:
        parts.append(line.note)
    return "; ".join(parts)


def group_lines(lines: list[ColumnLine]) -> list[ColumnLine | list[ColumnLine]]:
    """Runs of similar columns (same name stem, same kind, no note) become one group."""
    out: list[ColumnLine | list[ColumnLine]] = []
    start = 0
    while start < len(lines):
        end = start + 1
        while end < len(lines) and _same_group(lines[end - 1], lines[end]):
            end += 1
        run = lines[start:end]
        if len(run) >= MIN_GROUP:
            out.append(run)
        else:
            out.extend(run)
        start = end
    return out


def _stem(line: ColumnLine) -> str | None:
    found = NUMBERED.match(line.name)
    return found.group(1) if found and not line.note else None


def _same_group(a: ColumnLine, b: ColumnLine) -> bool:
    stem = _stem(a)
    return stem is not None and stem == _stem(b) and a.kind == b.kind


def render_group(group: list[ColumnLine]) -> str:
    first, last = group[0], group[-1]
    parts = [f"{quote(first.name)} to {quote(last.name)} ({len(group)} columns): {first.kind}"]
    worst = max(line.missing_pct for line in group)
    if worst:
        parts.append(f"missing up to {worst:g}%")
    numbers = [line for line in group if line.minimum is not None]
    if numbers:
        low = min(line.minimum for line in numbers)
        high = max(line.maximum for line in numbers)
        medians = [line.median for line in numbers]
        parts.append(f"min {number(low)}, max {number(high)}")
        zero = sum(m == 0 for m in medians)
        if zero:
            parts.append(f"median 0 in {zero} of {len(numbers)} columns")
        parts.append(f"medians {number(min(medians))} to {number(max(medians))}")
        if all(_whole(line) for line in numbers):
            parts.append("whole numbers")
    else:
        parts.append(f"up to {max(line.n_unique for line in group)} unique")
    return "; ".join(parts)


def _whole(line: ColumnLine) -> bool:
    values = (line.minimum, line.median, line.maximum)
    return all(v is not None and float(v).is_integer() for v in values)


def compact_profile(header: list[str], lines: list[ColumnLine], max_tokens: int) -> str:
    """The profile text below `max_tokens`, made shorter step by step if needed."""
    for grouped, samples in ((False, True), (True, True), (True, False)):
        items = group_lines(lines) if grouped else list(lines)
        text = _render(header, items, samples)
        if estimate_tokens(text) <= max_tokens:
            return text
    return _cut(header, group_lines(lines), max_tokens)


def _render(header: list[str], items, samples: bool) -> str:
    rendered = [render_group(i) if isinstance(i, list) else render_line(i, samples) for i in items]
    return "\n".join(header + rendered)


def _cut(header: list[str], items, max_tokens: int) -> str:
    """Keep the first columns that fit, and say how many are left out."""
    kept: list[str] = []
    for position, item in enumerate(items):
        line = render_group(item) if isinstance(item, list) else render_line(item, False)
        left = _count(items[position:])
        rest = f"... and {left} more columns not shown"
        if estimate_tokens("\n".join(header + kept + [line, rest])) > max_tokens:
            return "\n".join(header + kept + [rest])
        kept.append(line)
    return "\n".join(header + kept)


def _count(items) -> int:
    return sum(len(i) if isinstance(i, list) else 1 for i in items)
