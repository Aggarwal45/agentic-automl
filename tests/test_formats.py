"""Detection and reading of numbers, dates and labels written as text."""

import math

import pandas as pd
import pytest

from automl_agent.data.formats import (
    detect_date_formats,
    detect_label_mapping,
    detect_number_format,
    is_person_age,
    name_tokens,
    parse_date_series,
    parse_number,
)
from automl_agent.schemas import NumberFormat


def series(*values: str) -> pd.Series:
    return pd.Series(values, dtype="str")


# ---------- numbers (change 2) ----------

COMMA_THOUSANDS = NumberFormat(decimal=".", thousands=",")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,234,567", 1234567.0),  # western grouping
        ("12,34,567", 1234567.0),  # Indian grouping
        ("1,00,000.50", 100000.5),
        ("-1,234.5", -1234.5),
        ("999", 999.0),
    ],
)
def test_valid_thousands_separators_are_removed(text, expected):
    assert parse_number(text, COMMA_THOUSANDS) == expected


@pytest.mark.parametrize("text", ["3,14", "1,23,4", "12,3456", ",123", "1,,234"])
def test_invalid_comma_groups_are_never_joined(text):
    assert parse_number(text, COMMA_THOUSANDS) is None


def test_314_is_never_read_as_three_hundred_fourteen():
    # A decimal-comma column is read as decimals ...
    fmt, _ = detect_number_format(series("3,14", "2,5", "10"))
    assert fmt == NumberFormat(decimal=",", thousands="")
    assert parse_number("3,14", fmt) == pytest.approx(3.14)
    # ... and a column that mixes both styles is not converted at all.
    fmt, warnings = detect_number_format(series("1,234,567", "3,14", "5"))
    assert fmt is None
    assert "unclear" in warnings[0]


def test_detects_comma_thousands_from_clear_evidence():
    fmt, warnings = detect_number_format(series("1,20,000", "45,000", "999"))
    assert fmt == COMMA_THOUSANDS
    assert warnings == []


def test_single_ambiguous_comma_is_not_converted():
    fmt, warnings = detect_number_format(series("1,234", "5,678", "12"))
    assert fmt is None
    assert "thousands or decimals" in warnings[0]


def test_unclear_commas_are_thousands_in_a_comma_separated_file():
    fmt, warnings = detect_number_format(series("45,000", "52,500", "999"), file_separator=",")
    assert fmt == COMMA_THOUSANDS
    assert "thousands separators" in warnings[0]
    assert parse_number("45,000", fmt) == 45000.0


@pytest.mark.parametrize("separator", [";", "\t"])
def test_unclear_commas_stay_text_in_semicolon_and_tab_files(separator):
    fmt, warnings = detect_number_format(
        series("45,000", "52,500", "999"), file_separator=separator
    )
    assert fmt is None
    assert "not converted" in warnings[0]


def test_comma_file_never_turns_314_into_three_hundred_fourteen():
    # "3,14" proves decimal commas, so the whole column is read that way.
    fmt, _ = detect_number_format(series("45,000", "3,14", "7"), file_separator=",")
    assert fmt == NumberFormat(decimal=",", thousands="")
    assert parse_number("3,14", fmt) == pytest.approx(3.14)
    assert parse_number("45,000", fmt) == 45.0
    # Decimal commas mixed with decimal points: not converted.
    fmt, warnings = detect_number_format(series("45,000", "3,14", "1.5"), file_separator=",")
    assert fmt is None
    assert "unclear" in warnings[0]


def test_european_format_with_dot_thousands():
    fmt, _ = detect_number_format(series("1.234,56", "7,5", "3"))
    assert fmt == NumberFormat(decimal=",", thousands=".")
    assert parse_number("1.234,56", fmt) == pytest.approx(1234.56)


def test_percent_column_is_read_as_fraction():
    fmt, _ = detect_number_format(series("50%", "12.5%", "100%"))
    assert fmt == NumberFormat(percent=True)
    assert parse_number("50%", fmt) == 0.5


def test_mixed_percent_and_plain_values_are_not_converted():
    fmt, warnings = detect_number_format(series("50%", "0.5", "20%"))
    assert fmt is None
    assert "'%'" in warnings[0]


@pytest.mark.parametrize(
    ("values", "currency", "text", "expected"),
    [
        (("₹1,20,000", "₹500", "₹ 75"), "₹", "₹1,20,000", 120000.0),
        (("€1,234.50", "€ 99", "€7"), "€", "€ 99", 99.0),
        (("$29.85", "$100", "-$5"), "$", "-$5", -5.0),
    ],
)
def test_rupee_euro_and_dollar_signs(values, currency, text, expected):
    fmt, _ = detect_number_format(series(*values))
    assert fmt is not None and fmt.currency == currency
    assert parse_number(text, fmt) == expected


def test_mixed_currencies_are_not_converted():
    fmt, warnings = detect_number_format(series("$5", "€6", "₹7"))
    assert fmt is None
    assert "currencies" in warnings[0]


def test_other_currency_is_unreadable_in_a_saved_format():
    assert parse_number("€5", NumberFormat(currency="$")) is None


# ---------- leading zeros (change 3) ----------


def test_leading_zeros_mean_text_not_number():
    fmt, warnings = detect_number_format(series("00123", "02139", "10001"))
    assert fmt is None
    assert "leading zeros" in warnings[0]


def test_zero_point_five_is_still_a_number():
    fmt, _ = detect_number_format(series("0.5", "0", "10"))
    assert fmt == NumberFormat()


# ---------- age rule (change 4) ----------


@pytest.mark.parametrize("name", ["age", "Age", "AGE", "customer_age", "PatientAge", "age_years"])
def test_person_age_columns(name):
    assert is_person_age(name)


@pytest.mark.parametrize(
    "name", ["mileage", "page", "house_age", "HouseAge", "average", "age_group_id", "usage"]
)
def test_not_person_age_columns(name):
    assert not is_person_age(name)


def test_name_tokens_split_camel_case():
    assert name_tokens("customerID") == ["customer", "id"]
    assert name_tokens("PassengerId") == ["passenger", "id"]
    assert name_tokens("paid") == ["paid"]


# ---------- dates (change 6) ----------


def test_day_first_is_proved_by_a_day_above_12():
    formats, warnings = detect_date_formats(series("25/01/2024", "03/02/2024", "14/02/2024"))
    assert formats == ["%d/%m/%Y"]
    assert warnings == []


def test_month_first_is_proved_by_a_day_above_12():
    formats, _ = detect_date_formats(series("01/25/2024", "02/03/2024"))
    assert formats == ["%m/%d/%Y"]


def test_unclear_order_means_month_first_with_warning():
    formats, warnings = detect_date_formats(series("01/02/2024", "03/04/2024"))
    assert formats == ["%m/%d/%Y"]
    assert "assumed month first" in warnings[0]


def test_conflicting_order_is_not_converted():
    formats, warnings = detect_date_formats(series("25/01/2024", "01/25/2024", "03/04/2024"))
    assert formats is None
    assert "not converted" in warnings[0]


def test_mixed_formats_are_all_kept_and_warned():
    formats, warnings = detect_date_formats(series("2024-01-05", "25/01/2024", "2024-02-01"))
    assert formats == ["%Y-%m-%d", "%d/%m/%Y"]
    assert any("mixed date formats" in w for w in warnings)


def test_dates_with_time_and_month_names():
    formats, _ = detect_date_formats(series("2024-01-05 10:30", "2024-01-06 11:45"))
    assert formats == ["%Y-%m-%d %H:%M"]
    formats, _ = detect_date_formats(series("5 Jan 2024", "17 Feb 2024"))
    assert formats == ["%d %b %Y"]


def test_numbers_are_not_dates():
    assert detect_date_formats(series("20240105", "12", "7"))[0] is None


def test_parse_dates_with_saved_formats():
    parsed = parse_date_series(series("2024-01-05", "25/01/2024", "bad"), ["%Y-%m-%d", "%d/%m/%Y"])
    assert parsed.iloc[0] == pd.Timestamp("2024-01-05")
    assert parsed.iloc[1] == pd.Timestamp("2024-01-25")
    assert pd.isna(parsed.iloc[2])


# ---------- labels (change 1) ----------


def mapping_of(values: pd.Series) -> dict[str, str]:
    mapping, _ = detect_label_mapping(values)
    return {m.source: m.target for m in mapping}


def test_case_variants_are_merged_to_the_most_common_spelling():
    mapping = mapping_of(series("Male", "Male", "male", "MALE", "Female"))
    assert mapping["male"] == "Male"


@pytest.mark.parametrize(
    ("values", "short", "full"),
    [
        (("Male", "Female", "M"), "m", "Male"),
        (("Male", "Female", "F"), "f", "Female"),
        (("Yes", "No", "Y"), "y", "Yes"),
        (("Yes", "No", "N"), "n", "No"),
        (("True", "False", "T"), "t", "True"),
        (("True", "False", "F"), "f", "False"),
    ],
)
def test_known_short_forms_are_mapped(values, short, full):
    assert mapping_of(series(*values))[short] == full


def test_short_form_without_the_full_word_is_not_mapped():
    assert mapping_of(series("M", "F", "M")) == {}


def test_unclear_short_form_only_warns():
    # "F" could be Female or False
    mapping, warnings = detect_label_mapping(series("Female", "False", "F"))
    assert "f" not in {m.source for m in mapping}
    assert any("'F'" in w for w in warnings)
    # "M" could be Male or Medium
    mapping, warnings = detect_label_mapping(series("Male", "Medium", "M"))
    assert "m" not in {m.source for m in mapping}
    assert warnings


def test_long_warning_shows_three_examples_and_the_correct_count():
    # Like Titanic's Cabin column: "D" next to many cabins starting with D.
    cabins = ["D"] + [f"D{n}" for n in range(10, 31)]  # 21 cabins start with D
    _, warnings = detect_label_mapping(series(*cabins))
    assert warnings == ["'D' may be short for 'D10' or 'D11' or 'D12' and 18 more: not changed"]


def test_short_warning_lists_every_option():
    _, warnings = detect_label_mapping(series("D", "D10", "D11", "D12"))
    assert warnings == ["'D' may be short for 'D10' or 'D11' or 'D12': not changed"]


def test_unknown_short_forms_only_warn():
    mapping, warnings = detect_label_mapping(series("Small", "Large", "S"))
    assert mapping == []
    assert any("'S'" in w for w in warnings)


def test_no_mapping_when_labels_are_already_clean():
    assert detect_label_mapping(series("red", "green", "blue")) == ([], [])


def test_parse_number_ignores_spaces_and_signs():
    assert parse_number("  +42 ", NumberFormat()) == 42.0
    assert math.isclose(parse_number(".5", NumberFormat()), 0.5)
