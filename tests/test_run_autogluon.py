"""Phase 5: benchmarks/run_autogluon.py (runs in AutoGluon's own environment).

AutoGluon is not installed here, so only the parts that do not need it are tested.
"""

import importlib.util
import sys
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from sklearn.metrics import root_mean_squared_log_error

from automl_agent.schemas import Metric

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "run_autogluon.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_autogluon", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loads_without_autogluon_and_without_our_package(script):
    assert "autogluon" not in sys.modules
    assert "automl_agent" not in SCRIPT.read_text(encoding="utf-8").split('"""', 2)[2]


def test_every_metric_has_an_autogluon_name(script):
    assert set(script.AG_METRICS) == set(get_args(Metric))
    assert script.AG_METRICS["rmse"] == "root_mean_squared_error"
    assert script.eval_metric("accuracy") == "accuracy"


def test_rmsle_matches_our_metric(script):
    y = np.array([1.0, 10.0, 100.0])
    pred = np.array([2.0, 8.0, -5.0])  # a negative prediction counts as 0, as in our code
    expected = root_mean_squared_log_error(y, np.clip(pred, 0, None))
    assert script.rmsle_score(y, pred) == pytest.approx(expected)


def test_autogluon_fits_without_ray(script):
    # Ray crashed AutoGluon on Windows ("access violation"), so folds are fitted one by one.
    assert script.NO_RAY == {"fold_fitting_strategy": "sequential_local"}
    assert script.NO_RAY_DYSTACK == {"memory_safe_fits": False}
    text = SCRIPT.read_text(encoding="utf-8")
    assert "**NO_RAY}" in text and "ds_args=NO_RAY_DYSTACK" in text
