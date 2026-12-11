import numpy as np
import pandas as pd
import pytest

from automl_agent.ml.features import (
    AsCategory,
    FeatureStep,
    MakeFeatures,
    TextToNumbers,
    has_times,
    output_names,
    row_feature,
)


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [4.0, 6.0, -1.0, np.nan],
            "b": [2.0, 0.0, 3.0, 1.0],
            "note": pd.array(["hi", "hello there", None, "x"], dtype="str"),
        }
    )


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("ratio", [2.0, np.nan, -1 / 3, np.nan]),  # 6 / 0 gives missing, not infinity
        ("difference", [2.0, 6.0, -4.0, np.nan]),
        ("sum", [6.0, 6.0, 2.0, np.nan]),
        ("product", [8.0, 0.0, -3.0, np.nan]),
    ],
)
def test_two_column_operations(op, expected):
    result = row_feature(frame(), op, ["a", "b"])
    np.testing.assert_allclose(result.to_numpy(), expected)


def test_log1p_of_a_negative_value_is_missing():
    result = row_feature(frame(), "log1p", ["a"])
    np.testing.assert_allclose(result.to_numpy(), [np.log1p(4), np.log1p(6), np.nan, np.nan])


def test_text_length_keeps_missing_text_missing():
    result = row_feature(frame(), "text_length", ["note"])
    np.testing.assert_allclose(result.to_numpy(), [2, 11, np.nan, 1])


def test_date_parts_adds_four_columns():
    dates = pd.DataFrame({"day": pd.to_datetime(["2024-03-15", None])})
    step = FeatureStep(name="day", op="date_parts", inputs=["day"])
    out = MakeFeatures([step]).fit_transform(dates)
    assert output_names(step) == ["day_year", "day_month", "day_day", "day_weekday"]
    assert out.loc[0, ["day_year", "day_month", "day_day", "day_weekday"]].tolist() == [
        2024,
        3,
        15,
        4,  # a Friday
    ]
    assert out.loc[1, output_names(step)].isna().all()


def test_group_mean_learns_only_from_the_rows_it_was_fitted_on():
    data = pd.DataFrame(
        {"city": ["Pune", "Pune", "Goa", "Goa", "Pune"], "spend": [10.0, 20.0, 100.0, 300.0, 9e9]}
    )
    step = FeatureStep(name="city_spend", op="group_mean", inputs=["city", "spend"])
    maker = MakeFeatures([step]).fit(data.iloc[:4])  # the last row is not a training row
    out = maker.transform(data)
    assert out["city_spend"].tolist() == [15.0, 15.0, 200.0, 200.0, 15.0]


def test_group_mean_gives_the_overall_mean_to_unknown_and_missing_groups():
    data = pd.DataFrame({"city": ["Pune", "Goa"], "spend": [10.0, 30.0]})
    step = FeatureStep(name="m", op="group_mean", inputs=["city", "spend"])
    maker = MakeFeatures([step]).fit(data)
    new = pd.DataFrame({"city": ["Delhi", None], "spend": [0.0, 0.0]})
    assert maker.transform(new)["m"].tolist() == [20.0, 20.0]


def test_as_category_turns_numbers_into_labels_and_keeps_missing():
    out = AsCategory().fit_transform(pd.DataFrame({"x": [1.0, 2.5, np.nan]}))
    assert out[0, 0] == "1" and out[1, 0] == "2.5" and pd.isna(out[2, 0])


def test_text_to_numbers_works_on_tiny_and_empty_text():
    many = pd.Series(["red car", "blue car", "red bus", "blue bus"] * 5)
    assert TextToNumbers(n_components=10).fit_transform(many).shape == (20, 3)
    no_repeats = pd.Series(["alpha", "beta", None])
    assert TextToNumbers().fit_transform(no_repeats).shape == (3, 1)


# ---------- the hour of a date that contains times ----------


def test_has_times_sees_a_time_other_than_midnight():
    assert has_times(pd.Series(pd.to_datetime(["2024-03-15 00:00", "2024-03-16 14:00"])))
    assert not has_times(pd.Series(pd.to_datetime(["2024-03-15", "2024-03-16", None])))


def test_date_parts_with_hour_adds_a_fifth_column():
    dates = pd.DataFrame({"when": pd.to_datetime(["2024-03-15 17:30", None])})
    step = FeatureStep(name="when", op="date_parts", inputs=["when"], with_hour=True)
    out = MakeFeatures([step]).fit_transform(dates)
    assert output_names(step) == [
        "when_year",
        "when_month",
        "when_day",
        "when_weekday",
        "when_hour",
    ]
    assert out.loc[0, "when_hour"] == 17
    assert np.isnan(out.loc[1, "when_hour"])


def test_new_rows_get_the_hour_column_even_if_all_are_at_midnight():
    """The choice is saved in the step, so fitting and predicting give the same columns."""
    step = FeatureStep(name="when", op="date_parts", inputs=["when"], with_hour=True)
    fitted = MakeFeatures([step]).fit(
        pd.DataFrame({"when": pd.to_datetime(["2024-03-15 08:00", "2024-03-15 09:00"])})
    )
    new = fitted.transform(pd.DataFrame({"when": pd.to_datetime(["2024-04-01"])}))
    assert new.loc[0, "when_hour"] == 0


def test_a_step_saved_before_the_hour_feature_still_works():
    step = FeatureStep(name="day", op="date_parts", inputs=["day"])
    step.__dict__.pop("with_hour")  # what an older saved model looks like
    out = MakeFeatures([step]).fit_transform(pd.DataFrame({"day": pd.to_datetime(["2024-03-15"])}))
    assert output_names(step) == ["day_year", "day_month", "day_day", "day_weekday"]
    assert "day_hour" not in out.columns
