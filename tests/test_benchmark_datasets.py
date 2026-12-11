"""Phase 5: benchmarks/datasets.yaml is complete and valid."""

import pytest

from automl_agent.benchmark.datasets import DatasetError, load_datasets, pick


def test_all_ten_datasets_are_valid():
    found = load_datasets()
    assert len(found) == 10
    batch_1 = sorted(name for name, d in found.items() if d.batch == 1)
    assert batch_1 == ["california", "telco", "titanic"]


def test_the_planned_metrics():
    found = load_datasets()
    expected = {
        "titanic": "accuracy",
        "telco": "roc_auc",
        "credit_card_fraud": "average_precision",
        "adult": "roc_auc",
        "otto": "log_loss",
        "forest_cover": "accuracy",
        "obesity": "accuracy",
        "house_prices": "rmsle",
        "california": "rmse",
        "bike_sharing": "rmsle",
    }
    assert {name: d.metric for name, d in found.items()} == expected


def test_bike_sharing_lists_its_leak_and_a_time_split():
    bike = load_datasets()["bike_sharing"]
    assert bike.expected_leaks == ["casual", "registered"]
    assert (bike.split, bike.split_column) == ("time", "datetime")


def test_a_wrong_metric_is_refused(tmp_path):
    path = tmp_path / "d.yaml"
    path.write_text(
        "datasets:\n"
        "  - {name: x, source: sklearn, ref: r, file: f.csv, target: y,\n"
        "     problem_type: regression, metric: accuracy, split: random,\n"
        "     what_it_tests: t, licence: l, batch: 1}\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="accuracy does not fit regression"):
        load_datasets(path)


def test_unknown_name_is_refused():
    with pytest.raises(DatasetError, match="Unknown dataset"):
        pick(load_datasets(), ["titanic", "mnist"])
