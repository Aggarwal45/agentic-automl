"""Is a number in an LLM text really one of our numbers? (section 4, rule 5)

Used twice in Phase 7: the final explanation must use only numbers from the facts
(agent/reporter.py), and the decision log marks numbers in diagnoses and reasons that
are not in the results the review saw (agent/loop.py).
A written number matches a known number as it is or rounded: "0.84" and "84.1%" both
match 0.8412. Whole numbers match whole numbers, or rounded numbers of 10 and more.
"""

import re

WHOLE_NUMBER_FROM = 10  # "52" may stand for 51.7, but "1" never stands for 0.84
NOT_CHECKED = " [not checked]"

# A number that is not part of a word: "0.84", "7,043", "95%", but not "log1p" or "f1".
NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)(?![\w])")


def _read(found: re.Match) -> tuple[str, float, int, bool]:
    """One number: its text, value, number of decimals and whether it is a percent."""
    whole, fraction, percent = found.groups()
    value = float(whole.replace(",", "") + (fraction or ""))
    decimals = len(fraction) - 1 if fraction else 0
    return found.group(0), value, decimals, percent == "%"


def numbers_in(text: str) -> list[tuple[str, float, int, bool]]:
    return [_read(found) for found in NUMBER.finditer(text)]


def matches(value: float, decimals: int, percent: bool, fact: float, fact_is_whole: bool) -> bool:
    """Is the written number this fact, as it is or rounded?"""
    candidates = [fact, fact * 100] if percent else [fact]
    for c in candidates:
        c = abs(c)
        if decimals == 0 and not percent:
            if fact_is_whole and value == c:
                return True
            if not fact_is_whole and c >= WHOLE_NUMBER_FROM and value == round(c):
                return True
            continue
        if abs(c - value) <= 0.5 * 10**-decimals + 1e-9:
            return True
    return False


def _is_known(number: tuple[str, float, int, bool], known: list[tuple[float, bool]]) -> bool:
    _, value, decimals, percent = number
    return any(matches(value, decimals, percent, fact, whole) for fact, whole in known)


def _known(text: str) -> list[tuple[float, bool]]:
    return [(value, decimals == 0) for _, value, decimals, _ in numbers_in(text)]


def wrong_numbers(text: str, facts: str) -> list[str]:
    """Numbers in the text that are not in the facts (rounding allowed)."""
    known = _known(facts)
    return [n[0] for n in numbers_in(text) if not _is_known(n, known)]


def mark_unchecked(text: str, facts: str) -> str:
    """The text, with " [not checked]" after every number that is not in the facts."""
    known = _known(facts)

    def mark(found: re.Match) -> str:
        number = _read(found)
        return number[0] if _is_known(number, known) else number[0] + NOT_CHECKED

    return NUMBER.sub(mark, text)
