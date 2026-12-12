"""Write CSV files that are safe to open in a spreadsheet.

Excel and similar programs run a cell that starts with =, +, - or @ as a formula
(a tab or a carriage return at the start can do the same). A cell from the data
such as '=HYPERLINK("http://evil", "click")' would then run on the user's computer.

So every text cell and column name that starts with such a character gets a leading
apostrophe ('), which spreadsheets show as plain text. A cell that is only a number,
such as "-5", "+3.2", "-1,234" or "-12%", is left unchanged.
"""

import re
from pathlib import Path

import pandas as pd

RISKY_START = ("=", "+", "-", "@", "\t", "\r")
PLAIN_NUMBER = re.compile(r"[+-]?[\d.,]*\d[\d.,]*(?:[eE][+-]?\d+)?%?")


def safe_cell(value):
    """The value, with a leading ' if a spreadsheet could read it as a formula."""
    if not isinstance(value, str) or not value.startswith(RISKY_START):
        return value
    if PLAIN_NUMBER.fullmatch(value):
        return value  # a real (negative) number, not a formula
    return "'" + value


def safe_table(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of the table with safe text cells and safe column names."""
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype == object or pd.api.types.is_string_dtype(out[column]):
            out[column] = out[column].map(safe_cell)
    out.columns = [safe_cell(str(c)) for c in out.columns]
    return out


def write_safe_csv(frame: pd.DataFrame, path: str | Path, *, encoding: str = "utf-8") -> None:
    """Write the table as a CSV file that is safe to open in a spreadsheet."""
    safe_table(frame).to_csv(path, index=False, encoding=encoding)
