"""The models, with sensible default settings and fixed seeds.

"dummy" and "linear" are the baselines and are always trained. No early stopping
in version 1 (section 5 of PROJECT_PLAN.md).
"""

from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor

from automl_agent.schemas import ProblemType

BASELINES = ["dummy", "linear"]
ALL_MODELS = ["linear", "random_forest", "xgboost", "lightgbm", "catboost"]

BOOSTING = {"n_estimators": 300, "learning_rate": 0.05, "subsample": 0.8}


def make_model(name: str, problem_type: ProblemType, seed: int):
    """A new, unfitted model. Raises ValueError for an unknown name."""
    classify = problem_type != "regression"
    if name == "dummy":
        # Always predicts the class shares, or the average value.
        return DummyClassifier(strategy="prior") if classify else DummyRegressor(strategy="mean")
    if name == "linear":
        return LogisticRegression(max_iter=2000, random_state=seed) if classify else Ridge(1.0)
    if name == "random_forest":
        forest = RandomForestClassifier if classify else RandomForestRegressor
        return forest(n_estimators=300, n_jobs=-1, random_state=seed)
    if name == "xgboost":
        boost = XGBClassifier if classify else XGBRegressor
        return boost(
            **BOOSTING, max_depth=6, colsample_bytree=0.8, tree_method="hist", random_state=seed
        )
    if name == "lightgbm":
        boost = LGBMClassifier if classify else LGBMRegressor
        return boost(
            **BOOSTING,
            subsample_freq=1,  # without it LightGBM ignores subsample
            colsample_bytree=0.8,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    if name == "catboost":
        boost = CatBoostClassifier if classify else CatBoostRegressor
        return boost(
            iterations=500,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,  # otherwise it writes a catboost_info folder
        )
    raise ValueError(f"unknown model '{name}'")
