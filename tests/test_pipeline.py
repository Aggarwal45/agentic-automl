import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression, Ridge

from automl_agent.ml.pipeline import PipelineError, build_pipeline, resolve_columns
from automl_agent.schemas import PipelinePlan


def plan(**parts) -> PipelinePlan:
    return PipelinePlan(**{"models": ["linear"], "rationale": "test", **parts})


def table(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "age": rng.uniform(1, 80, n),
            "city": pd.array(rng.choice(["Pune", "Goa", "Delhi"], n), dtype="str"),
            "shop": pd.array([f"s{i}" for i in rng.integers(0, 40, n)], dtype="str"),
            "review": pd.array(
                [" ".join(rng.choice(["good", "bad", "slow", "fast"], 4)) for _ in range(n)],
                dtype="str",
            ),
            "day": pd.date_range("2024-01-01", periods=n, freq="5D"),  # about 3 years
            "cabin": [np.nan] * int(n * 0.7) + list(rng.uniform(size=n - int(n * 0.7))),
            "same": 1.0,
            "y": rng.integers(0, 2, n),
        }
    )
    data.loc[::10, "age"] = np.nan
    data.loc[::7, "city"] = None
    return data


KINDS = {"review": "text", "city": "category", "shop": "category"}


def test_automatic_defaults_for_every_kind_of_column():
    recipe = resolve_columns(plan(), table(), "y", KINDS, {})
    rules = recipe.rules
    assert (rules["age"].kind, rules["age"].impute, rules["age"].flag) == ("number", "median", True)
    assert (rules["city"].impute, rules["city"].encode) == ("missing_label", "onehot")
    assert rules["shop"].encode == "target"  # 40 values: more than 15
    assert rules["review"].kind == "text"
    assert "day_year" in rules and "day" not in rules  # dates become date parts
    assert "70% missing" in recipe.excluded["cabin"]
    assert recipe.excluded["same"] == "only one value"
    assert "y" not in recipe.input_columns


def test_an_impute_rule_keeps_a_mostly_missing_column():
    keep = plan(impute=[{"column": "cabin", "strategy": "median", "add_flag": True}])
    assert "cabin" in resolve_columns(keep, table(), "y", KINDS, {}).rules


def test_forbidden_and_dropped_columns_never_reach_the_pipeline():
    dropping = plan(drop=[{"column": "city", "reason": "not useful"}])
    recipe = resolve_columns(dropping, table(), "y", KINDS, {"shop": "ID column"})
    assert "shop" not in recipe.input_columns
    assert recipe.excluded["shop"] == "ID column"
    assert "city" not in recipe.rules
    assert "city" in recipe.input_columns  # a dropped column may still feed a new feature


def test_a_plan_that_leaves_no_column_is_refused():
    data = table()[["same", "y"]]
    with pytest.raises(PipelineError, match="No feature column remains"):
        resolve_columns(plan(), data, "y", {}, {})


@pytest.mark.parametrize("method", ["onehot", "target", "ordinal"])
def test_an_unknown_category_in_new_data_does_not_crash(method):
    data = table()
    chosen = plan(encode=[{"column": "city", "method": method}])
    recipe = resolve_columns(chosen, data, "y", KINDS, {})
    pipeline = build_pipeline(
        recipe, chosen, LogisticRegression(), problem_type="binary", scale=True, seed=0
    )
    pipeline.fit(data[recipe.input_columns], data["y"])
    new = data[recipe.input_columns].head(3).copy()
    new["city"] = ["Mumbai", None, "Chennai"]
    new["shop"] = "never seen"
    assert pipeline.predict_proba(new).shape == (3, 2)


def test_numbers_can_be_encoded_as_categories():
    data = table()
    data["grade"] = np.random.default_rng(1).integers(1, 4, len(data)).astype(float)
    chosen = plan(
        encode=[{"column": "grade", "method": "onehot"}],
        impute=[{"column": "grade", "strategy": "missing_label"}],
    )
    recipe = resolve_columns(chosen, data, "y", KINDS, {})
    assert recipe.rules["grade"].kind == "category"
    pipeline = build_pipeline(
        recipe, chosen, LogisticRegression(), problem_type="binary", scale=True, seed=0
    )
    pipeline.fit(data[recipe.input_columns], data["y"])


def test_smote_runs_only_while_fitting(monkeypatch):
    rows_seen = []
    original = SMOTE.fit_resample

    def spy(self, X, y):
        X_new, y_new = original(self, X, y)
        rows_seen.append((len(X), len(X_new)))
        return X_new, y_new

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    data = table()
    data["y"] = [1] * 30 + [0] * (len(data) - 30)
    chosen = plan(imbalance="smote")
    recipe = resolve_columns(chosen, data, "y", KINDS, {})
    pipeline = build_pipeline(
        recipe, chosen, LogisticRegression(), problem_type="binary", scale=True, seed=0
    )
    pipeline.fit(data[recipe.input_columns], data["y"])
    assert rows_seen == [(200, 340)]  # 170 + 170 after SMOTE
    assert len(pipeline.predict(data[recipe.input_columns])) == 200  # no new rows
    assert rows_seen == [(200, 340)]  # predicting did not over-sample


def test_log1p_target_predicts_on_the_original_scale():
    data = table()
    data["y"] = np.exp(data["age"].fillna(40) / 20)
    chosen = plan(target_transform="log1p")
    recipe = resolve_columns(chosen, data, "y", KINDS, {})
    model = build_pipeline(recipe, chosen, Ridge(), problem_type="regression", scale=True, seed=0)
    model.fit(data[recipe.input_columns], data["y"])
    predictions = model.predict(data[recipe.input_columns])
    assert predictions.min() > 0.5 and predictions.max() < 100


@pytest.mark.parametrize("selection", ["correlation", "importance"])
def test_feature_selection_steps_fit(selection):
    data = table()
    chosen = plan(selection=selection)
    recipe = resolve_columns(chosen, data, "y", KINDS, {})
    pipeline = build_pipeline(
        recipe, chosen, LogisticRegression(), problem_type="binary", scale=True, seed=0
    )
    pipeline.fit(data[recipe.input_columns], data["y"])
    assert pipeline.named_steps["select"].get_support().sum() >= 1


def test_a_date_with_times_also_gets_an_hour_feature():
    data = table()
    data["when"] = pd.date_range("2024-01-01", periods=len(data), freq="h")  # hourly
    recipe = resolve_columns(plan(), data, "y", KINDS, {})
    steps = {s.name: s for s in recipe.features}
    assert steps["when"].with_hour and "when_hour" in recipe.rules
    assert "hour" in recipe.excluded["when"]
    # "day" has dates only: no hour column, as before.
    assert not steps["day"].with_hour and "day_hour" not in recipe.rules
    pipeline = build_pipeline(
        recipe, plan(), LogisticRegression(max_iter=500), problem_type="binary", scale=True, seed=0
    )
    pipeline.fit(data[recipe.input_columns], data["y"])
    names = pipeline.named_steps["features"].get_feature_names_out()
    assert "when_hour" in names


def test_a_planned_date_feature_gets_the_hour_too():
    data = table()
    data["when"] = pd.date_range("2024-01-01", periods=len(data), freq="h")
    feature = {"name": "t", "op": "date_parts", "inputs": ["when"]}
    recipe = resolve_columns(plan(new_features=[feature]), data, "y", KINDS, {})
    assert "t_hour" in recipe.rules
