"""The saved model: same predictions after loading, and a changed file is refused."""

import json

import numpy as np
import pandas as pd
import pytest

from automl_agent.ml.export import ModelFileError, load_model, save_model
from automl_agent.ml.pipeline import resolve_columns
from automl_agent.ml.trainer import fit_pipeline
from automl_agent.schemas import PipelinePlan


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "x": rng.normal(size=120),
            "city": pd.Series(rng.choice(["Pune", "Goa"], 120), dtype="str"),
        }
    )
    y = pd.Series((X["x"] > 0).astype(int))
    plan = PipelinePlan(models=["lightgbm"], rationale="t")
    recipe = resolve_columns(plan, X.assign(y=y), "y", {}, {})
    return fit_pipeline("lightgbm", {"num_leaves": 8}, X, y, recipe, plan, "binary", 0), X


def save(folder, model) -> None:
    sha = save_model(folder, model)
    (folder / "winner.json").write_text(json.dumps({"model_sha256": sha}), encoding="utf-8")


def test_the_saved_model_gives_the_same_predictions_after_loading(fitted, tmp_path):
    model, X = fitted
    save(tmp_path, model)
    loaded = load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


def test_a_changed_model_file_is_refused(fitted, tmp_path):
    model, _ = fitted
    save(tmp_path, model)
    with open(tmp_path / "model.joblib", "ab") as file:
        file.write(b"extra")
    with pytest.raises(ModelFileError, match="changed after it was saved"):
        load_model(tmp_path)


def test_a_folder_without_a_model_is_refused(tmp_path):
    with pytest.raises(ModelFileError, match="no saved model"):
        load_model(tmp_path)
