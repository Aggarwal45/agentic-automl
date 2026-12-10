"""Predicting new rows with a saved run: same order, every row, original labels."""

import pandas as pd
import pytest

from automl_agent.ml.predict import PredictError, predict_file
from tests.conftest import POSITIVE, STRANGE_COLUMN, churn_data


def predict(finished_run, frame: pd.DataFrame, tmp_path):
    path = tmp_path / "new.csv"
    frame.to_csv(path, index=False)
    return predict_file(finished_run.run_dir, path, max_mb=10, max_rows=10_000)


def test_every_row_is_predicted_in_the_original_order(finished_run, tmp_path):
    new = churn_data(n=60, seed=7).drop(columns="y")
    result = predict(finished_run, new, tmp_path)
    shuffled = new.sample(frac=1, random_state=1).reset_index(drop=True)
    again = predict(finished_run, shuffled, tmp_path)

    assert len(result.table) == len(new)
    assert list(result.table["customer_id"]) == list(new["customer_id"])
    assert list(again.table["customer_id"]) == list(shuffled["customer_id"])
    by_id = result.table.set_index("customer_id")["prediction"]
    assert list(again.table["prediction"]) == list(by_id.loc[shuffled["customer_id"]])


def test_predictions_use_the_original_labels_and_keep_the_input_columns(finished_run, tmp_path):
    new = churn_data(n=40, seed=8).drop(columns="y")
    result = predict(finished_run, new, tmp_path)
    assert result.column == "prediction"
    assert set(result.table["prediction"]) <= {POSITIVE, "stayed"}
    assert list(result.table.columns[: new.shape[1]]) == list(new.columns)
    chances = result.table[[f"probability_{c}" for c in ("stayed", POSITIVE)]].sum(axis=1)
    assert chances.round(5).eq(1).all()
    # Text cells are given back exactly as they were in the file.
    assert list(result.table["x"]) == [str(v) for v in new["x"]]


def test_a_missing_column_gives_a_clear_error(finished_run, tmp_path):
    new = churn_data(n=10).drop(columns=["y", "city"])
    with pytest.raises(PredictError, match="missing 1 column\\(s\\) that the model needs: city"):
        predict(finished_run, new, tmp_path)


def test_unknown_categories_missing_values_and_the_target_do_not_crash(finished_run, tmp_path):
    new = churn_data(n=10, seed=9)  # the target column is still there: it is ignored
    new.loc[0, "city"] = "Mumbai"
    new.loc[1, "x"] = None
    new.loc[2, STRANGE_COLUMN] = None
    result = predict(finished_run, new, tmp_path)
    assert len(result.table) == 10
    assert result.table["prediction"].notna().all()


def test_a_column_called_prediction_is_kept(finished_run, tmp_path):
    new = churn_data(n=5).drop(columns="y").assign(prediction="mine")
    result = predict(finished_run, new, tmp_path)
    assert result.column == "_prediction"
    assert list(result.table["prediction"]) == ["mine"] * 5


def test_rows_with_only_empty_cells_still_get_a_prediction(finished_run, tmp_path):
    new = churn_data(n=4).drop(columns="y")
    new.iloc[1] = None
    result = predict(finished_run, new, tmp_path)
    assert len(result.table) == 4
