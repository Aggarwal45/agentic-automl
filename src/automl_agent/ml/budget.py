"""A firm time limit for one run.

The run must end within its limit, like AutoGluon's. After tuning, the run still has to:
1. fit the winner once more on every CV fold (out-of-fold predictions for the threshold),
2. fit the winner on all training rows,
3. open the test set once and save the scores.
Steps 1 and 2 take about as long as one CV run of the winner plus one bigger fold, so
time for them is kept back (the "reserve") before any new model or trial may start.
A model that turns out slower than expected is stopped between two folds.

The clock starts after loading, cleaning and the split (`restart`), like AutoGluon's
limit, which starts with the cleaned training rows. The leakage checks, EDA, training,
tuning, the final fit and the test are inside the limit.
"""

import time
from collections.abc import Callable

FINAL_FIT_FOLDS = 1.5  # the final fit on all rows takes about 1.5 times one fold
SAFETY_SHARE = 0.03  # plus 3% of the limit for the test, the scores and saving files
SAFETY_SECONDS = 10.0  # plus 10 seconds


class TimeBudget:
    """The time of one run, measured from its start. All values are in seconds."""

    def __init__(
        self,
        limit_seconds: float,
        started: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.limit = limit_seconds
        self.clock = clock
        self.started = self.now() if started is None else started
        self.reserve = 0.0  # time kept for the end of the run (see end_cost)
        self.before_start = 0.0  # seconds before restart: loading, cleaning and the split

    def restart(self) -> None:
        """Start the clock now. Called once, right after the split is saved."""
        now = self.now()
        self.before_start += now - self.started
        self.started = now

    def now(self) -> float:
        return self.clock() if self.clock else time.monotonic()

    def used(self) -> float:
        return self.now() - self.started

    def left(self) -> float:
        return self.limit - self.used()

    def end_cost(self, cv_seconds: float, n_folds: int) -> float:
        """Time needed after tuning if a model that took cv_seconds for its CV wins."""
        refit = cv_seconds * (1 + FINAL_FIT_FOLDS / max(n_folds, 1))
        return refit + SAFETY_SHARE * self.limit + SAFETY_SECONDS

    def has_room(self, seconds: float, end: float = 0.0) -> bool:
        """True if work of `seconds` still fits, and after it the end of the run.

        `end` is the end cost if this work becomes the winner. The reserve covers the
        case that a model which already finished wins.
        """
        return seconds + max(self.reserve, end) <= self.left()
