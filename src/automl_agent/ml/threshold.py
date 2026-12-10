"""The decision threshold for binary problems: from what chance on is a row "positive"?

It is chosen from OUT-OF-FOLD predictions of the training rows only (section 4, rule 1):
each row is predicted by a fold model that did not see it. The test set is never used.

- F1 and accuracy depend on the threshold, so the threshold that gives the best value
  on the out-of-fold predictions is searched.
- ROC AUC, average precision and log loss use the chances themselves and do not depend
  on a threshold, so 0.5 is kept: "positive" when the model says 50% or more.
"""

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score

SEARCHED = {"f1", "accuracy"}
DEFAULT = 0.5
MAX_CANDIDATES = 200


class Threshold(BaseModel):
    value: float
    searched: bool
    rows: int  # out-of-fold rows used
    score_at_default: float | None = None  # metric at 0.5 on the out-of-fold rows
    score_at_value: float | None = None  # metric at the chosen threshold
    note: str


def best_threshold(y: np.ndarray, positive_chance: np.ndarray, metric: str) -> Threshold:
    """y: 0/1 codes of training rows. positive_chance: their out-of-fold chance of class 1."""
    y = np.asarray(y)
    chance = np.asarray(positive_chance, dtype=float)
    if metric not in SEARCHED:
        return Threshold(
            value=DEFAULT,
            searched=False,
            rows=len(y),
            note=(
                "The main metric does not depend on a threshold, so the usual 0.5 is used: "
                "a row is predicted positive when the model gives it a chance of 50% or more."
            ),
        )
    best_value, best_score = DEFAULT, _metric(metric, y, chance >= DEFAULT)
    at_default = best_score
    # Closest to 0.5 first, so a tie keeps the threshold nearest to the usual one.
    for candidate in sorted(_candidates(chance), key=lambda t: abs(t - DEFAULT)):
        value = _metric(metric, y, chance >= candidate)
        if value > best_score:
            best_value, best_score = float(candidate), value
    return Threshold(
        value=round(best_value, 4),
        searched=True,
        rows=len(y),
        score_at_default=at_default,
        score_at_value=best_score,
        note=(
            f"The threshold {best_value:.2f} gave the best {metric} on the out-of-fold "
            "predictions of the training rows. The test rows were not used."
        ),
    )


def _candidates(chance: np.ndarray) -> np.ndarray:
    values = np.unique(chance)
    if len(values) > MAX_CANDIDATES:
        values = np.unique(np.quantile(chance, np.linspace(0, 1, MAX_CANDIDATES)))
    return values


def _metric(metric: str, y: np.ndarray, predicted: np.ndarray) -> float:
    if metric == "f1":
        return float(f1_score(y, predicted.astype(int), zero_division=0))
    return float(accuracy_score(y, predicted.astype(int)))


def decide(positive_chance: np.ndarray, threshold: float) -> np.ndarray:
    """0/1 codes: 1 when the chance of the positive class reaches the threshold."""
    return (np.asarray(positive_chance, dtype=float) >= threshold).astype(int)


TABLE_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6)


def threshold_table(
    y: np.ndarray, positive_chance: np.ndarray, thresholds=TABLE_THRESHOLDS
) -> list[dict]:
    """For each threshold: how many real positives are found, how many 'positive' answers
    are right, and how many rows are marked positive.

    Only information for the report: it never changes the saved threshold. Give it
    out-of-fold predictions of the training rows, never test rows.
    """
    y = np.asarray(y)
    chance = np.asarray(positive_chance, dtype=float)
    real = int((y == 1).sum())
    rows = []
    for value in thresholds:
        said = chance >= value
        found = int((said & (y == 1)).sum())
        answered = int(said.sum())
        rows.append(
            {
                "threshold": value,
                "rows": len(y),
                "real_positives": real,
                "found": found,
                "found_share": found / real if real else None,
                "answered": answered,
                "right_share": found / answered if answered else None,
                "marked_share": answered / len(y) if len(y) else None,
            }
        )
    return rows
