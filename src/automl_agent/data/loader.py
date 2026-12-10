"""Read a CSV file safely.

Every cell is read as text, so nothing is changed by accident: "00123" stays
"00123". The profiler and the cleaning plan decide later what each column means.
"""

import codecs
import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SEPARATORS = [",", ";", "\t", "|"]
SAMPLE_CHARS = 64 * 1024
SAMPLE_ROWS = 50


class LoadError(ValueError):
    """The file cannot be used. The message says why, in plain words."""


@dataclass
class LoadedCsv:
    data: pd.DataFrame
    encoding: str
    separator: str
    notes: list[str] = field(default_factory=list)


def load_csv(path: str | Path, *, max_mb: float, max_rows: int) -> LoadedCsv:
    """Load a CSV as a table of text values. Raises LoadError with a clear message."""
    path = Path(path)
    if not path.is_file():
        raise LoadError(f"File not found: {path.name}")
    size = path.stat().st_size
    if size > max_mb * 1024 * 1024:
        raise LoadError(f"The file is {size / 1024 / 1024:.1f} MB. The limit is {max_mb} MB.")

    encoding, text = decode(path.read_bytes())
    if not text.strip():
        raise LoadError("The file is empty.")
    separator = detect_separator(text[:SAMPLE_CHARS], truncated=len(text) > SAMPLE_CHARS)
    header = next(csv.reader(io.StringIO(text), delimiter=separator))
    names, notes = clean_header(header)
    if len(names) < 2:
        raise LoadError(
            "The file has only one column. A table needs at least two. "
            "Check that values are separated by a comma, semicolon, tab or |."
        )

    try:
        # header=None reads the header as a normal row, so a data row with more
        # fields than the header raises an error instead of being cut silently.
        data = pd.read_csv(
            io.StringIO(text),
            sep=separator,
            header=None,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            nrows=max_rows + 2,
        )
    except (pd.errors.ParserError, csv.Error) as error:
        raise LoadError(f"The file could not be read as a table: {error}") from error

    data = data.iloc[1:].reset_index(drop=True).fillna("")
    data.columns = names
    if data.empty:
        raise LoadError("The file has a header but no data rows.")
    if len(data) > max_rows:
        raise LoadError(f"The file has more than {max_rows:,} rows, which is the limit.")
    return LoadedCsv(data=data, encoding=encoding, separator=separator, notes=notes)


def decode(raw: bytes) -> tuple[str, str]:
    """Return (encoding, text). Excel files often start with a BOM mark."""
    if raw.startswith(codecs.BOM_UTF8):
        return "utf-8-sig", raw.decode("utf-8-sig")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16", raw.decode("utf-16")
    for encoding in ("utf-8", "cp1252"):
        try:
            return encoding, raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return "latin-1", raw.decode("latin-1")  # never fails


def detect_separator(sample: str, *, truncated: bool) -> str:
    """Choose the separator that splits the first rows into the same number of fields."""
    best, best_width = ",", 1
    widest, widest_width = ",", 1
    for separator in SEPARATORS:
        try:
            rows = [row for row in csv.reader(io.StringIO(sample), delimiter=separator) if row]
        except csv.Error:
            continue
        if truncated and len(rows) > 1:
            rows = rows[:-1]  # the last row of a cut sample may be incomplete
        rows = rows[:SAMPLE_ROWS]
        if not rows:
            continue
        width = len(rows[0])
        if width > widest_width:
            widest, widest_width = separator, width
        if width > best_width and all(len(row) == width for row in rows):
            best, best_width = separator, width
    return best if best_width > 1 else widest


def clean_header(header: list[str]) -> tuple[list[str], list[str]]:
    """Strip column names, name empty ones, and reject duplicates."""
    names, notes = [], []
    for position, raw_name in enumerate(header, start=1):
        name = raw_name.strip()
        if not name:
            name = f"unnamed_{position}"
            notes.append(f"Column {position} had no name. It is called '{name}'.")
        names.append(name)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise LoadError(f"The file has duplicate column names: {', '.join(duplicates)}")
    return names, notes
