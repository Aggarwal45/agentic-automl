import pandas as pd
import pytest
from pydantic import ValidationError

from automl_agent.data.cleaner import (
    CleaningError,
    clean,
    column_warnings,
    default_cleaning_plan,
)
from automl_agent.data.loader import load_csv
from automl_agent.data.profiler import profile_dataframe
from automl_agent.schemas import CleaningPlan
from tests.conftest import text_frame


def default_plan(df: pd.DataFrame) -> CleaningPlan:
    return default_cleaning_plan(profile_dataframe(df))


def train_clean(df: pd.DataFrame, target: str | None = None):
    return clean(df, default_plan(df), mode="train", target=target)


def entry(result, action: str, column: str | None = None):
    return next(e for e in result.log if e.action == action and e.column == column)


# ---------- the messy file ----------


def test_total_charges_with_blanks_becomes_numbers(messy_raw):
    data = train_clean(messy_raw).data
    assert pd.api.types.is_float_dtype(data["TotalCharges"])
    assert data["TotalCharges"].isna().sum() == 2
    assert data.loc[1, "TotalCharges"] == 1889.5


def test_messy_file_is_cleaned(messy_raw):
    data = train_clean(messy_raw, target="Churn").data
    assert set(data["gender"]) == {"Male", "Female"}
    assert set(data["Churn"]) == {"Yes", "No"}
    assert data["MonthlyCharges"].iloc[0] == 29.85
    assert data.loc[1, "income"] == 120000
    assert data.loc[8, "income"] == 9_800_000  # outliers are reported, never deleted
    assert data["temperature"].min() == -12.3  # negative numbers are kept
    assert pd.isna(data.loc[5, "age"])  # age 150 is impossible
    assert data.loc[1, "signup_date"] == pd.Timestamp("2024-01-25")
    assert data["zip"].iloc[0] == "00123"  # leading zeros are kept
    assert data["customerID"].iloc[0] == "7590-VHVEG"


def test_every_change_is_logged_with_counts(messy_raw):
    result = train_clean(messy_raw, target="Churn")
    assert entry(result, "strip_whitespace", "gender").cells_changed == 1
    assert entry(result, "treat_as_missing", "TotalCharges").became_missing == 2
    assert entry(result, "map_values", "gender").cells_changed == 13
    # Y, N and N change. The "?" cell is already missing and must not be counted.
    assert entry(result, "map_values", "Churn").cells_changed == 3
    total_charges = entry(result, "parse_number", "TotalCharges")
    assert total_charges.cells_converted == 22  # text became numbers ...
    assert total_charges.cells_changed == 0  # ... but no value was edited
    assert entry(result, "set_missing_outside_range", "age").became_missing == 1
    assert entry(result, "remove_missing_target", None).rows_removed == 1
    assert entry(result, "remove_duplicate_rows", None).rows_removed == 1
    assert len(result.data) == 22


def test_conversion_is_logged_apart_from_real_changes():
    df = text_frame(x=["1", "2", "3", "oops"], y=["a", "b", "a", "b"])
    plan = CleaningPlan.model_validate({"steps": [{"action": "parse_number", "column": "x"}]})
    result = clean(df, plan, mode="predict")
    parsed = entry(result, "parse_number", "x")
    assert parsed.cells_converted == 3
    assert parsed.cells_changed == 1  # "oops" became missing: a real change
    assert parsed.became_missing == 1
    assert "'oops'" in parsed.note


def test_prediction_mode_keeps_every_row(messy_raw):
    result = clean(messy_raw, default_plan(messy_raw), mode="predict", target="Churn")
    assert len(result.data) == len(messy_raw)
    assert all(e.rows_removed == 0 for e in result.log)


def test_cleaning_twice_gives_the_same_result(messy_raw):
    first = train_clean(messy_raw, target="Churn")
    second = train_clean(messy_raw.copy(), target="Churn")
    pd.testing.assert_frame_equal(first.data, second.data)
    assert first.plan == second.plan
    again = clean(first.data, first.plan, mode="train", target="Churn")
    pd.testing.assert_frame_equal(first.data, again.data)


def test_cleaning_does_not_change_the_input(messy_raw):
    before = messy_raw.copy()
    train_clean(messy_raw)
    pd.testing.assert_frame_equal(before, messy_raw)


# ---------- change 7: decisions are saved and reused ----------


@pytest.mark.slow
def test_one_row_alone_is_cleaned_like_inside_the_full_file(messy_raw):
    plan = train_clean(messy_raw, target="Churn").plan
    saved = CleaningPlan.model_validate_json(plan.model_dump_json())
    assert saved == plan
    new_data = messy_raw.drop(columns="Churn")
    full = clean(new_data, saved, mode="predict", target="Churn").data
    for i in range(len(new_data)):
        alone = clean(new_data.iloc[[i]], saved, mode="predict", target="Churn").data
        pd.testing.assert_frame_equal(alone, full.iloc[[i]], check_dtype=False)


def test_plan_stores_every_decision(messy_raw):
    plan = default_plan(messy_raw)
    steps = {(s.action, s.column): s for s in plan.steps}
    # Most common format first: 13 values use dd/mm/yyyy and 11 use ISO
    assert steps[("parse_date", "signup_date")].formats == ["%d/%m/%Y", "%Y-%m-%d"]
    assert steps[("parse_number", "income")].number_format.thousands == ","
    assert steps[("parse_number", "MonthlyCharges")].number_format.currency == "$"
    gender = {m.source: m.target for m in steps[("map_values", "gender")].mapping}
    assert gender["m"] == "Male" and gender["f"] == "Female"
    assert "?" in plan.missing_values


# ---------- unclear "45,000" depends on the file separator ----------


def load_and_plan(tmp_path, content: bytes):
    path = tmp_path / "file.csv"
    path.write_bytes(content)
    loaded = load_csv(path, max_mb=1, max_rows=100)
    profile = profile_dataframe(loaded.data, separator=loaded.separator)
    return loaded, default_cleaning_plan(profile)


def test_comma_file_reads_45000_as_thousands_and_saves_the_decision(tmp_path):
    loaded, plan = load_and_plan(tmp_path, b'city,income\nPune,"45,000"\nDelhi,"52,500"\nGoa,999\n')
    assert loaded.separator == ","
    step = next(s for s in plan.steps if s.column == "income")
    assert step.number_format.thousands == ","
    # The decision lives in the plan: one row alone, with no file around it,
    # is cleaned the same way after the plan is saved and loaded.
    saved = CleaningPlan.model_validate_json(plan.model_dump_json())
    alone = clean(loaded.data.iloc[[0]], saved, mode="predict").data
    assert alone["income"].iloc[0] == 45000.0


def test_semicolon_file_keeps_45000_as_text(tmp_path):
    loaded, plan = load_and_plan(tmp_path, b"city;income\nPune;45,000\nDelhi;52,500\nGoa;999\n")
    assert loaded.separator == ";"
    assert not any(s.column == "income" for s in plan.steps)
    data = clean(loaded.data, plan, mode="train").data
    assert data["income"].tolist() == ["45,000", "52,500", "999"]


def test_comma_file_still_never_turns_314_into_314(tmp_path):
    # "3,14" cannot be a thousands number, so the column uses decimal commas.
    loaded, plan = load_and_plan(tmp_path, b'city,value\nPune,"45,000"\nGoa,"3,14"\nDelhi,7\n')
    values = clean(loaded.data, plan, mode="train").data["value"].tolist()
    assert values == [45.0, pytest.approx(3.14), 7.0]
    assert 314 not in values


# ---------- change 5: safety limit for impossible values ----------


def test_impossible_value_rule_is_applied_when_rare():
    ages = [str(20 + i % 50) for i in range(99)] + ["150"]
    result = train_clean(text_frame(age=ages, y=["a", "b"] * 50))
    assert pd.isna(result.data["age"].iloc[-1])
    assert any(s.action == "set_missing_outside_range" for s in result.plan.steps)


def test_impossible_value_rule_is_skipped_above_five_percent():
    ages = [str(20 + i % 50) for i in range(90)] + ["150"] * 10  # 10%: maybe months?
    result = train_clean(text_frame(age=ages, y=["a", "b"] * 50))
    assert result.data["age"].iloc[-1] == 150
    skipped = entry(result, "skipped", "age")
    assert "10%" in skipped.note
    assert skipped.warning == (
        "10 values are outside 0 to 120 (highest: 150): not changed, please check the unit"
    )
    assert not any(s.action == "set_missing_outside_range" for s in result.plan.steps)


def test_skipped_rule_warning_goes_to_the_profile_warnings():
    ages = [str(20 + i) for i in range(9)] + ["250"]  # 1 of 10 values = 10%
    result = train_clean(text_frame(age=ages, y=["a", "b"] * 5))
    assert column_warnings(result.log) == {
        "age": ["1 value is outside 0 to 120 (highest: 250): not changed, please check the unit"]
    }


def test_age_rule_is_not_used_for_house_age():
    df = text_frame(house_age=[str(i) for i in range(150, 250)], y=["a", "b"] * 50)
    assert not any(s.action == "set_missing_outside_range" for s in default_plan(df).steps)


# ---------- other changes inside the default plan ----------


def test_unclear_columns_stay_text_in_the_default_plan():
    df = text_frame(
        mixed_pct=["50%", "0.5", "20%", "30%"],
        mixed_cur=["$5", "€6", "₹7", "$8"],
        dates=["25/01/2024", "01/25/2024", "03/04/2024", "05/06/2024"],
        zip=["00123", "02139", "00123", "10001"],
    )
    plan = default_plan(df)
    assert plan.steps == []
    data = clean(df, plan, mode="train").data
    assert data["zip"].tolist() == ["00123", "02139", "00123", "10001"]


def test_missing_target_rows_are_removed_only_in_training():
    df = text_frame(x=["1", "2", "3"], y=["a", "?", "b"])
    assert len(train_clean(df, target="y").data) == 2
    assert len(clean(df, default_plan(df), mode="predict", target="y").data) == 3


def test_duplicates_are_removed_only_in_training():
    df = text_frame(x=["1", "1", "2"], y=["a", "a", "b"])
    assert len(train_clean(df).data) == 2
    assert len(clean(df, default_plan(df), mode="predict").data) == 3


# ---------- errors ----------


def test_missing_column_in_new_data_gives_clear_error(messy_raw):
    plan = default_plan(messy_raw)
    with pytest.raises(CleaningError, match="income"):
        clean(messy_raw.drop(columns="income"), plan, mode="predict")


@pytest.mark.parametrize(
    "plan",
    [
        {"steps": [{"action": "delete_rows", "column": "a"}]},
        {"steps": [{"action": "parse_number", "column": "a", "code": "x"}]},
        {"steps": [{"action": "set_missing_outside_range", "column": "a", "maximum": 5}]},
        {"steps": [{"action": "parse_date", "column": "a", "formats": ["%Y; rm -rf"]}]},
        {"steps": [{"action": "map_values", "column": "a", "mapping": []}]},
    ],
)
def test_invalid_plans_are_rejected(plan):
    with pytest.raises(ValidationError):
        CleaningPlan.model_validate(plan)
