import pytest

from automl_agent.agent.compare import is_better


def test_a_clear_gain_on_every_fold_is_better():
    assert is_better([0.80, 0.82, 0.81, 0.83, 0.80], [0.75, 0.76, 0.74, 0.77, 0.75])


def test_a_gain_smaller_than_the_noise_is_not_better():
    assert not is_better([0.80, 0.70, 0.85, 0.72, 0.79], [0.78, 0.74, 0.80, 0.75, 0.78])


def test_equal_scores_are_not_better():
    assert not is_better([0.8, 0.8, 0.8], [0.8, 0.8, 0.8])


def test_scores_from_different_folds_are_refused():
    with pytest.raises(ValueError, match="same folds"):
        is_better([0.8, 0.9], [0.8])
    with pytest.raises(ValueError, match="at least 2"):
        is_better([0.8], [0.7])
