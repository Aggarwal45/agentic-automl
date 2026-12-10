"""The decision threshold, chosen from out-of-fold training predictions."""

import numpy as np
from sklearn.metrics import f1_score

from automl_agent.ml.threshold import best_threshold, decide


def test_the_threshold_with_the_best_f1_is_found():
    # Positives have chances around 0.3, negatives around 0.1: 0.5 finds no positive at all.
    rng = np.random.default_rng(0)
    y = np.array([1] * 50 + [0] * 150)
    chance = np.where(y == 1, rng.uniform(0.2, 0.4, 200), rng.uniform(0.0, 0.25, 200))
    found = best_threshold(y, chance, "f1")
    assert found.searched
    assert 0.2 <= found.value <= 0.26
    assert found.score_at_default == 0.0
    assert found.score_at_value > 0.8
    best_possible = max(f1_score(y, (chance >= t).astype(int)) for t in np.unique(chance))
    assert abs(found.score_at_value - best_possible) < 1e-12


def test_accuracy_is_searched_too():
    y = np.array([0, 0, 1, 1])
    chance = np.array([0.1, 0.2, 0.3, 0.4])
    found = best_threshold(y, chance, "accuracy")
    assert found.value == 0.3 and found.score_at_value == 1.0


def test_metrics_without_a_threshold_keep_one_half():
    found = best_threshold(np.array([0, 1]), np.array([0.2, 0.9]), "roc_auc")
    assert (found.value, found.searched) == (0.5, False)
    assert "does not depend on a threshold" in found.note


def test_a_tie_keeps_the_threshold_nearest_to_one_half():
    y = np.array([0, 0, 1, 1])
    chance = np.array([0.1, 0.2, 0.6, 0.9])  # every threshold from 0.2 to 0.6 is perfect
    assert best_threshold(y, chance, "f1").value == 0.5


def test_decide_uses_at_least_the_threshold():
    assert decide(np.array([0.29, 0.3, 0.31]), 0.3).tolist() == [0, 1, 1]


def test_the_threshold_table_counts_found_right_and_marked_rows():
    from automl_agent.ml.threshold import threshold_table

    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    chance = np.array([0.9, 0.45, 0.25, 0.55, 0.35, 0.1, 0.1, 0.1])
    rows = {r["threshold"]: r for r in threshold_table(y, chance)}
    assert list(rows) == [0.2, 0.3, 0.4, 0.5, 0.6]
    low, half, high = rows[0.2], rows[0.5], rows[0.6]
    assert (low["found"], low["answered"], low["real_positives"]) == (3, 5, 3)
    assert (half["found"], half["answered"]) == (1, 2)  # 0.9 right, 0.55 a false alarm
    assert (half["found_share"], half["right_share"], half["marked_share"]) == (1 / 3, 0.5, 0.25)
    assert (high["found"], high["answered"], high["right_share"]) == (1, 1, 1.0)


def test_the_threshold_table_with_no_positive_answers():
    from automl_agent.ml.threshold import threshold_table

    [row] = threshold_table(np.array([0, 1]), np.array([0.1, 0.1]), thresholds=(0.5,))
    assert (row["answered"], row["right_share"], row["found_share"]) == (0, None, 0.0)
