from pathlib import Path

import pandas as pd
import pytest

from automl_agent.data.loader import load_csv

DATA = Path(__file__).parent / "data"
MESSY = DATA / "messy.csv"

# These shared fixtures train real models once (10 to 35 seconds). A test that uses one
# is marked slow, so "uv run pytest -m 'not slow'" never builds them.
SLOW_FIXTURES = {"finished_run", "run_copy", "benchmark_run", "trained", "final_run"}


def pytest_collection_modifyitems(items):
    for item in items:
        if SLOW_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.slow)


@pytest.fixture
def messy_raw() -> pd.DataFrame:
    """The messy test file, loaded as text, exactly as the loader returns it."""
    return load_csv(MESSY, max_mb=10, max_rows=1000).data


def text_frame(**columns: list) -> pd.DataFrame:
    """A small table of text values, like the loader produces."""
    return pd.DataFrame(columns, dtype="str")


# ---------- Phase 4: one complete run, shared by several test files ----------

STRANGE_COLUMN = "<script>alert(1)</script>"
POSITIVE = "<b>left</b>"


def churn_data(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Customers who leave or stay. The names hold HTML, to test that the report escapes it."""
    import numpy as np

    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "x": x.round(4),
            "city": rng.choice(["Pune", "Goa", "Delhi"], n),
            STRANGE_COLUMN: rng.choice(["<b>x</b>", "plain"], n),
            "y": np.where(x + rng.normal(scale=0.6, size=n) > 0.3, POSITIVE, "stayed"),
        }
    )


@pytest.fixture(scope="session")
def finished_run(tmp_path_factory):
    """One complete `run` (2 models, 3 trials, metric F1, fairness on city), made once.

    Spies record what the threshold search saw and what existed when the test set was
    opened. Tests must not change this folder: copy it first (see `run_copy`).
    """
    from types import SimpleNamespace

    from automl_agent.ml import evaluator, run
    from automl_agent.schemas import PipelinePlan

    folder = tmp_path_factory.mktemp("phase4")
    csv = folder / "churn.csv"
    churn_data().to_csv(csv, index=False)
    threshold_calls, open_calls = [], []
    real_choose, real_open = run.choose_threshold, evaluator.open_test_set

    def spy_choose(oof, y, task):
        opened = any(folder.rglob("opened.json"))
        threshold_calls.append({"rows": list(oof.index), "test_was_opened": opened})
        return real_choose(oof, y, task)

    def spy_open(run_dir):
        run_dir = Path(run_dir)
        open_calls.append(
            {
                "winner_saved": (run_dir / "winner.json").is_file(),
                "model_saved": (run_dir / "model.joblib").is_file(),
            }
        )
        return real_open(run_dir)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "choose_threshold", spy_choose)
        patch.setattr(evaluator, "open_test_set", spy_open)
        result = run.run_file(
            csv,
            "y",
            seed=0,
            max_mb=10,
            max_rows=10_000,
            time_limit_seconds=600,
            n_trials=3,
            sensitive=["city"],
            plan=PipelinePlan(models=["linear", "lightgbm"], rationale="test"),
            metric="f1",
            positive_label=POSITIVE,
            artifacts_dir=folder / "out",
        )
    return SimpleNamespace(
        csv=csv,
        run_dir=result.run_dir,
        result=result,
        threshold_calls=threshold_calls,
        open_calls=open_calls,
    )


@pytest.fixture
def run_copy(finished_run, tmp_path) -> Path:
    """A copy of the finished run folder that a test may change."""
    import shutil

    target = tmp_path / finished_run.run_dir.name
    shutil.copytree(finished_run.run_dir, target)
    return target
