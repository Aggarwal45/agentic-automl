"""When is a new round really better? (section 6.4 of PROJECT_PLAN.md)

Small score changes are often luck, so two plans are compared on the same folds.
"""

from math import sqrt
from statistics import mean, stdev


def gain(new: list[float], best: list[float]) -> tuple[float, float]:
    """The mean gain over the folds, and the gain needed to call it real.

    Higher is better. Both lists must come from the same CV folds. The gain is needed
    to be larger than its standard error (and never less than 0.000001).
    """
    if len(new) != len(best) or len(new) < 2:
        raise ValueError("need scores from the same folds, at least 2")
    diffs = [a - b for a, b in zip(new, best, strict=True)]
    standard_error = stdev(diffs) / sqrt(len(diffs))
    return mean(diffs), max(standard_error, 1e-6)


def is_better(new: list[float], best: list[float]) -> bool:
    """Higher is better. Both lists must come from the same CV folds.

    This is a practical rule, not a strict statistical test: CV folds share
    training data, so they are not independent.
    """
    mean_gain, needed = gain(new, best)
    return mean_gain > needed
