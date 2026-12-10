import pandas as pd
import pytest

from automl_agent.ml.target import PositiveLabelNeeded, TargetError, encode_target


@pytest.mark.parametrize(
    ("values", "positive"),
    [
        ([0, 1, 1, 0], "1"),
        ([0.0, 1.0, 1.0], "1"),
        ([True, False, True], "True"),
        (["Yes", "No", "No"], "Yes"),
        (["no", "YES"], "YES"),
        (["y", "n", "n"], "y"),
        (["N", "Y"], "Y"),
    ],
)
def test_a_clear_positive_class_is_chosen_automatically(values, positive):
    codes, mapping = encode_target(pd.Series(values), "binary")
    assert mapping.positive_label == positive
    assert mapping.positive_chosen_by == "automatic"
    assert mapping.classes[1] == positive
    assert codes[pd.Series(values).map(str).str.casefold() == positive.casefold()].eq(1).all()


def test_other_labels_stop_and_list_the_classes():
    with pytest.raises(PositiveLabelNeeded) as stopped:
        encode_target(pd.Series(["stayed", "left", "left"]), "binary")
    assert stopped.value.classes == ["left", "stayed"]
    assert "'left', 'stayed'" in str(stopped.value)


def test_the_users_choice_always_wins():
    codes, mapping = encode_target(pd.Series(["yes", "no", "no"]), "binary", positive_label="no")
    assert mapping.classes == ["yes", "no"]
    assert mapping.positive_chosen_by == "user"
    assert codes.tolist() == [0, 1, 1]
    _, mapping = encode_target(pd.Series(["left", "stayed"]), "binary", positive_label="LEFT")
    assert mapping.positive_label == "left"


def test_an_unknown_positive_label_is_refused():
    with pytest.raises(TargetError, match="'maybe' is not a class"):
        encode_target(pd.Series(["a", "b"]), "binary", positive_label="maybe")


def test_multiclass_classes_are_numbered_from_zero_in_sorted_order():
    codes, mapping = encode_target(pd.Series([10, 2, 2, 7]), "multiclass")
    assert mapping.classes == ["2", "7", "10"]  # number order, not text order
    assert codes.tolist() == [2, 0, 0, 1]
    with pytest.raises(TargetError, match="only for binary"):
        encode_target(pd.Series(["a", "b", "c"]), "multiclass", positive_label="a")


def test_regression_targets_stay_numbers():
    values, mapping = encode_target(pd.Series([1, 2.5]), "regression")
    assert values.tolist() == [1.0, 2.5]
    assert mapping.classes == []
