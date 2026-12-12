"""Phase 10: the sample datasets of the Start screen (no training here; the slow test in
test_ui_app.py runs each sample to the end and checks that none asks a leak question)."""

import pytest

from automl_agent.agent.default_plan import default_task
from automl_agent.data.cleaner import clean, default_cleaning_plan
from automl_agent.data.loader import load_csv
from automl_agent.data.profiler import profile_dataframe
from automl_agent.ui.results import cleaning_rows
from automl_agent.ui.samples import SAMPLES, WINE_CREDIT


def loaded(key, tmp_path):
    path = tmp_path / SAMPLES[key].file_name
    path.write_bytes(SAMPLES[key].csv_bytes())
    found = load_csv(path, max_mb=10, max_rows=10_000)
    profile = profile_dataframe(
        found.data, encoding=found.encoding, separator=found.separator, notes=found.notes
    )
    return found.data, profile


def test_made_up_samples_are_labelled_clearly():
    for key in ("churn", "delivery"):
        sample = SAMPLES[key]
        assert sample.made_up and sample.credit is None
        assert "made-up demo data" in sample.title and sample.file_name.startswith("made_up_")
    assert not SAMPLES["wine"].made_up


def test_samples_are_the_same_every_time():
    for sample in SAMPLES.values():
        assert sample.csv_bytes() == sample.csv_bytes()


@pytest.mark.parametrize(
    ("key", "target", "problem_type"),
    [
        ("churn", "left_company", "binary"),
        ("wine", "cultivar", "multiclass"),
        ("delivery", "delivery_minutes", "regression"),
    ],
)
def test_each_goal_finds_its_column_without_an_ai(key, target, problem_type, tmp_path):
    data, profile = loaded(key, tmp_path)
    task = default_task(SAMPLES[key].goal, profile, data)
    assert (task.target, task.problem_type) == (target, problem_type)


def test_the_churn_sample_has_messy_values_that_the_cleaning_fixes(tmp_path):
    data, profile = loaded("churn", tmp_path)
    assert {"Male", "male", "M"} <= set(data["gender"])
    assert data["monthly_fee"].str.startswith("₹").all()
    assert data["monthly_fee"].str.contains(",").any()  # "₹1,299": a number stored as text
    plan = default_cleaning_plan(profile)
    result = clean(data, plan, mode="train", target="left_company")
    log = [e.model_dump() for e in result.log]
    what = {row["column"]: row["what was done"] for row in cleaning_rows(plan.model_dump(), log)}
    assert "m → male" in what["gender"] and "f → female" in what["gender"]
    assert "₹" in what["monthly_fee"]
    assert set(result.data["gender"].dropna()) == {"male", "female"}
    assert result.data["monthly_fee"].dtype == "float64"


def test_the_churn_sample_has_no_column_known_only_after_leaving():
    columns = set(SAMPLES["churn"].make().columns)
    assert columns == {
        "customer_id",
        "gender",
        "age",
        "city",
        "plan",
        "months_as_customer",
        "monthly_fee",
        "support_calls_last_3_months",
        "late_payments",
        "left_company",
    }


def test_the_wine_sample_is_the_uci_data_with_its_credit():
    table = SAMPLES["wine"].make()
    assert table.shape == (178, 14)
    assert sorted(table["cultivar"].unique()) == ["cultivar 1", "cultivar 2", "cultivar 3"]
    assert SAMPLES["wine"].credit == WINE_CREDIT
    for part in ("Aeberhard", "Forina", "10.24432/C5PC7J", "CC BY 4.0", "renamed"):
        assert part in WINE_CREDIT
