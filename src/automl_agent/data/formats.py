"""Reading numbers, dates and labels that are written as text.

Each decision (number format, date formats, label mapping) is detected once, on
training data, and saved in the CleaningPlan. Prediction reuses the saved decision
and never detects again, because a new file may contain only one row.
"""

import re

import numpy as np
import pandas as pd

from automl_agent.schemas import CURRENCY_SYMBOLS, NumberFormat, ValueMapping

# A column counts as numbers or dates only if this share of its values fits.
SHARE_NEEDED = 0.95

# ---------- column names ----------

ID_WORDS = {"id", "ids", "uuid", "guid", "key"}
AGE_UNIT_WORDS = {"in", "years", "yrs", "yr"}
PERSON_WORDS = {
    "customer", "client", "patient", "person", "user", "member", "employee",
    "passenger", "driver", "applicant", "respondent", "student", "participant",
    "subscriber", "buyer", "owner", "borrower", "policyholder", "player",
    "mother", "father", "child", "victim",
}  # fmt: skip


def name_tokens(name: str) -> list[str]:
    """Split a column name into lowercase words: "customerID" -> ["customer", "id"]."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [word for word in re.split(r"[^a-z0-9]+", spaced.lower()) if word]


def is_person_age(name: str) -> bool:
    """True for "age" or "customer_age", false for "mileage", "page" or "house_age"."""
    words = [w for w in name_tokens(name) if w not in AGE_UNIT_WORDS]
    if words == ["age"]:
        return True
    return len(words) == 2 and "age" in words and (set(words) - {"age"}) <= PERSON_WORDS


# ---------- numbers ----------

PLAIN_NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_COMMA_THOUSANDS = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d+)?"
_DECIMAL_COMMA = r"(?:\d{1,3}(?:\.\d{3})+|\d+),\d+"
_DOT_THOUSANDS = r"\d{1,3}(?:\.\d{3})+"


def _grouping_ok(integer_part: str, thousands: str) -> bool:
    """1,234,567 (western) and, for commas, 12,34,567 (Indian) are valid groups."""
    sep = re.escape(thousands)
    if re.fullmatch(rf"\d{{1,3}}(?:{sep}\d{{3}})+", integer_part):
        return True
    return thousands == "," and re.fullmatch(r"\d{1,2}(?:,\d{2})*,\d{3}", integer_part) is not None


def parse_number(text: str, fmt: NumberFormat) -> float | None:
    """Read one number written as text. Return None if it does not fit the format."""
    s = text.strip()
    for symbol in CURRENCY_SYMBOLS:
        if symbol in s and symbol != fmt.currency:
            return None
    if fmt.currency:
        if s.count(fmt.currency) > 1:
            return None
        s = s.replace(fmt.currency, "").strip()
    sign = 1.0
    if s[:1] in ("-", "+"):
        sign = -1.0 if s[0] == "-" else 1.0
        s = s[1:].strip()
    if fmt.percent:
        if not s.endswith("%"):
            return None
        s = s[:-1].strip()
    elif "%" in s:
        return None

    integer_part, has_decimal, fraction = s.partition(fmt.decimal)
    if has_decimal and not re.fullmatch(r"[0-9]+", fraction):
        return None
    if fmt.thousands and fmt.thousands in integer_part:
        if not _grouping_ok(integer_part, fmt.thousands):
            return None
        integer_part = integer_part.replace(fmt.thousands, "")
    if not re.fullmatch(r"[0-9]*", integer_part) or not (integer_part or fraction):
        return None

    value = float(f"{integer_part or '0'}.{fraction or '0'}")
    if fmt.percent:
        value /= 100
    return sign * value


def parse_number_series(values: pd.Series, fmt: NumberFormat) -> pd.Series:
    """Parse a column. Missing stays missing; values that do not fit become NaN."""
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    text = values.dropna().astype(str).str.strip()
    if text.empty:
        return result
    rest = text
    if fmt.decimal == "." and not fmt.percent:
        # Fast path for plain numbers such as 42, -3.5 or 1e5.
        plain = text.str.fullmatch(PLAIN_NUMBER).to_numpy(dtype=bool)
        result.loc[text.index[plain]] = pd.to_numeric(text[plain]).astype("float64")
        rest = text[~plain]
    if not rest.empty:
        parsed = [parse_number(value, fmt) for value in rest]
        result.loc[rest.index] = np.array([np.nan if p is None else p for p in parsed])
    return result


def _number_core(text: str) -> str:
    """The digits and separators only: "-₹1,200%" -> "1,200"."""
    for symbol in CURRENCY_SYMBOLS:
        text = text.replace(symbol, "")
    return text.strip().lstrip("+-").strip().rstrip("%").strip()


def _choose_separators(cores: list[str], file_separator: str) -> tuple[str, str, list[str]] | str:
    """Return (decimal, thousands, warnings), or one warning when the commas are unclear."""
    with_comma = [c for c in cores if "," in c]
    if not with_comma:
        return ".", "", []
    if all(re.fullmatch(_COMMA_THOUSANDS, c) for c in with_comma):
        if any(c.count(",") > 1 for c in with_comma) or any("." in c for c in cores):
            return ".", ",", []
        example = with_comma[0]
        if file_separator == ",":
            # In a comma-separated file these values had to be quoted on purpose,
            # which is how spreadsheets write thousands separators.
            return (
                ".",
                ",",
                [
                    f"commas read as thousands separators (for example '{example}'), "
                    "because the file separates values with commas"
                ],
            )
        return f"commas could mean thousands or decimals (for example '{example}'): not converted"
    dots_only = [c for c in cores if "." in c and "," not in c]
    if all(re.fullmatch(_DECIMAL_COMMA, c) for c in with_comma) and all(
        re.fullmatch(_DOT_THOUSANDS, c) for c in dots_only
    ):
        return ",", "." if any("." in c for c in cores) else "", []
    bad = next(c for c in with_comma if not re.fullmatch(_COMMA_THOUSANDS, c))
    return f"commas are used in an unclear way (for example '{bad}'): not converted"


def detect_number_format(
    values: pd.Series, *, file_separator: str = ""
) -> tuple[NumberFormat | None, list[str]]:
    """Find how a column writes its numbers. `values` holds the non-missing text only.

    `file_separator` is the separator between values in the CSV file. It decides the
    unclear case "45,000": thousands for a comma file, not converted otherwise.

    Returns (format, warnings). The format is None when the column is not numbers,
    or when converting it would mean guessing.
    """
    counts = values.astype(str).str.strip().value_counts()
    if counts.empty:
        return None, []
    labels = list(counts.index)
    numeric_like = [label for label in labels if re.search(r"[0-9]", label)]
    if counts[numeric_like].sum() < 0.5 * counts.sum():
        return None, []
    zero_led = [label for label in numeric_like if re.fullmatch(r"[+-]?0[0-9]+", label)]
    if zero_led:
        return None, [f"leading zeros (for example '{zero_led[0]}'): kept as text"]

    symbols = sorted({s for s in CURRENCY_SYMBOLS for label in labels if s in label})
    if len(symbols) > 1:
        return None, [f"mixes currencies ({' '.join(symbols)}): not converted"]
    with_percent = [label for label in numeric_like if label.endswith("%")]
    if 0 < len(with_percent) < len(numeric_like):
        return None, ["mixes values with and without '%': not converted"]

    cores = [_number_core(label) for label in numeric_like]
    separators = _choose_separators(cores, file_separator)
    if isinstance(separators, str):
        return None, [separators]
    decimal, thousands, warnings = separators
    fmt = NumberFormat(
        decimal=decimal,
        thousands=thousands,
        currency=symbols[0] if symbols else None,
        percent=bool(with_percent),
    )

    parsed = parse_number_series(pd.Series(labels, dtype="str"), fmt)
    fits = counts.to_numpy()[parsed.notna().to_numpy()].sum() / counts.sum()
    if fits >= SHARE_NEEDED:
        return fmt, warnings
    if fits >= 0.5:
        bad = labels[int(np.flatnonzero(parsed.isna().to_numpy())[0])]
        return None, [f"mostly numbers, but some values do not fit (for example '{bad}')"]
    return None, []


# ---------- dates ----------

_TIME = r"(?:(?P<tsep>[ T])(?P<time>\d{1,2}:\d{2}(?::\d{2})?))?"
_DATE_SHAPES = {
    "ymd": re.compile(r"(?P<y>\d{4})(?P<sep>[-/.])\d{1,2}(?P=sep)\d{1,2}" + _TIME),
    "ambiguous": re.compile(
        r"(?P<a>\d{1,2})(?P<sep>[-/.])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{4}|\d{2})" + _TIME
    ),
    "d_mon_y": re.compile(
        r"\d{1,2}(?P<sep>[ -])(?P<mon>[A-Za-z]{3,9})(?P=sep)(?P<y>\d{4}|\d{2})" + _TIME
    ),
    "mon_d_y": re.compile(r"(?P<mon>[A-Za-z]{3,9}) \d{1,2}(?P<comma>,?) (?P<y>\d{4})" + _TIME),
}


def _time_format(match: re.Match) -> str:
    if not match.group("time"):
        return ""
    seconds = ":%S" if match.group("time").count(":") == 2 else ""
    return f"{match.group('tsep')}%H:%M{seconds}"


def _date_template(text: str) -> tuple[str, int, int] | None:
    """A format for one value. "{A}"/"{B}" mark an unclear day/month order.

    Also returns evidence: (proves_day_first, proves_month_first) as 0/1.
    """
    for shape, pattern in _DATE_SHAPES.items():
        match = pattern.fullmatch(text)
        if not match:
            continue
        sep = match.group("sep")
        year = "%Y" if len(match.group("y")) == 4 else "%y"
        if shape == "ymd":
            date = f"%Y{sep}%m{sep}%d"
        elif shape == "ambiguous":
            date = f"{{A}}{sep}{{B}}{sep}{year}"
            day_first = int(int(match.group("a")) > 12)
            month_first = int(int(match.group("b")) > 12)
            return date + _time_format(match), day_first, month_first
        else:
            month = "%b" if len(match.group("mon")) == 3 else "%B"
            if shape == "d_mon_y":
                date = f"%d{sep}{month}{sep}{year}"
            else:
                date = f"{month} %d{match.group('comma')} %Y"
        return date + _time_format(match), 0, 0
    return None


def parse_date_series(values: pd.Series, formats: list[str]) -> pd.Series:
    """Parse a column with saved formats, tried in order. Unreadable values become NaT."""
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    text = values.dropna().astype(str).str.strip()
    for fmt in formats:
        todo = text[result.loc[text.index].isna()]
        if todo.empty:
            break
        parsed = pd.to_datetime(todo, format=fmt, errors="coerce")
        found = parsed.dropna()
        result.loc[found.index] = found.astype("datetime64[ns]")
    return result


def detect_date_formats(values: pd.Series) -> tuple[list[str] | None, list[str]]:
    """Find the date formats of a column. `values` holds the non-missing text only."""
    counts = values.astype(str).str.strip().value_counts()
    if counts.empty:
        return None, []
    templates: dict[str, int] = {}
    day_first_example = month_first_example = None
    for label, count in counts.items():
        found = _date_template(label)
        if found is None:
            continue
        template, day_first, month_first = found
        templates[template] = templates.get(template, 0) + int(count)
        if day_first and day_first_example is None:
            day_first_example = label
        if month_first and month_first_example is None:
            month_first_example = label
    if sum(templates.values()) < SHARE_NEEDED * counts.sum():
        return None, []
    if day_first_example and month_first_example:
        return None, [
            f"some dates are day first ('{day_first_example}') and others month first "
            f"('{month_first_example}'): not converted"
        ]

    warnings = []
    unclear = any("{A}" in t for t in templates)
    if unclear and not day_first_example and not month_first_example:
        warnings.append("day and month order is unclear: assumed month first")
    first, second = ("%d", "%m") if day_first_example else ("%m", "%d")
    formats: list[str] = []
    for template, _ in sorted(templates.items(), key=lambda item: -item[1]):
        fmt = template.replace("{A}", first).replace("{B}", second)
        if fmt not in formats:
            formats.append(fmt)

    parsed = parse_date_series(pd.Series(list(counts.index), dtype="str"), formats)
    if counts.to_numpy()[parsed.notna().to_numpy()].sum() < SHARE_NEEDED * counts.sum():
        return None, ["looks like dates, but some are not real dates: not converted"]
    if len(formats) > 1:
        warnings.append(f"mixed date formats: {', '.join(formats)}")
    return formats, warnings


# ---------- labels ----------

# One-letter short forms that may be replaced by the full word.
KNOWN_SHORT_FORMS = {
    "m": {"male"},
    "f": {"female", "false"},
    "y": {"yes"},
    "n": {"no"},
    "t": {"true"},
}
MAX_MAPPED_LABELS = 200
MAX_EXAMPLES = 3  # examples shown in one warning


def detect_label_mapping(values: pd.Series) -> tuple[list[ValueMapping], list[str]]:
    """Find labels that mean the same thing, such as "Male", "male" and "M".

    Sources are lowercase, for a case-insensitive mapping. Returns (mapping, warnings).
    """
    counts = values.astype(str).str.strip().value_counts()
    spellings: dict[str, list[tuple[str, int]]] = {}
    for label, count in counts.items():
        spellings.setdefault(label.casefold(), []).append((label, int(count)))
    # The most common spelling wins; ties go to the first in alphabetical order.
    best = {key: min(group, key=lambda lc: (-lc[1], lc[0]))[0] for key, group in spellings.items()}

    mapping: dict[str, str] = {}
    warnings: list[str] = []
    variants = [key for key, group in spellings.items() if len(group) > 1]
    long_keys = [key for key in spellings if len(key) > 1]
    for key in spellings:
        if len(key) != 1 or not key.isalpha():
            continue
        starts = sorted(k for k in long_keys if k.startswith(key))
        if not starts:
            continue
        if len(starts) == 1 and starts[0] in KNOWN_SHORT_FORMS.get(key, set()):
            mapping[key] = best[starts[0]]
        else:
            options = " or ".join(f"'{best[k]}'" for k in starts[:MAX_EXAMPLES])
            if len(starts) > MAX_EXAMPLES:
                options += f" and {len(starts) - MAX_EXAMPLES} more"
            warnings.append(f"'{best[key]}' may be short for {options}: not changed")

    if not mapping and not variants:
        return [], warnings
    if len(spellings) <= MAX_MAPPED_LABELS:
        # Map every label, so new spellings in future data are handled the same way.
        for key in spellings:
            mapping.setdefault(key, best[key])
    else:
        for key in variants:
            mapping[key] = best[key]
    return [ValueMapping(source=k, target=v) for k, v in sorted(mapping.items())], warnings
