"""The models, with sensible default settings and fixed seeds.

"dummy" and "linear" are the baselines and are always trained. No early stopping
in version 1 (section 5 of PROJECT_PLAN.md). Tuning (Phase 4) changes some settings:
make_model puts the tuned settings over the defaults.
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

NAMES = {
    "dummy": "Simple guess",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}
_BOOSTED = (
    "Many small decision trees, built one after another; each one fixes the mistakes of the "
    "trees before it (gradient boosting)."
)
IDEAS = {
    "dummy": "Always predicts the class shares (or the average) of the training data. A useful "
    "model must beat it.",
    "linear": "Gives every input a weight and adds them up. Simple and easy to check.",
    "random_forest": "Many decision trees, each trained on a random part of the data, that "
    "vote together.",
    "xgboost": _BOOSTED,
    "lightgbm": _BOOSTED,
    "catboost": _BOOSTED,
}


def display_name(name: str, problem_type: ProblemType) -> str:
    """The name people read in reports: 'linear' is logistic or ridge regression."""
    if name == "linear":
        return "Ridge regression" if problem_type == "regression" else "Logistic regression"
    return NAMES.get(name, name)


CLASSES = {
    # name: (classifier, regressor)
    "dummy": (DummyClassifier, DummyRegressor),
    "linear": (LogisticRegression, Ridge),
    "random_forest": (RandomForestClassifier, RandomForestRegressor),
    "xgboost": (XGBClassifier, XGBRegressor),
    "lightgbm": (LGBMClassifier, LGBMRegressor),
    "catboost": (CatBoostClassifier, CatBoostRegressor),
}


def default_params(name: str, problem_type: ProblemType, seed: int) -> dict:
    """The default settings of one model. Raises ValueError for an unknown name."""
    classify = problem_type != "regression"
    if name == "dummy":
        # Always predicts the class shares, or the average value.
        return {"strategy": "prior" if classify else "mean"}
    if name == "linear":
        if classify:
            # alpha is the strength of the penalty (scikit-learn 1.10 replaced C = 1 / alpha)
            return {"alpha": 1.0, "max_iter": 2000, "random_state": seed}
        return {"alpha": 1.0}
    if name == "random_forest":
        return {"n_estimators": 300, "n_jobs": -1, "random_state": seed}
    if name == "xgboost":
        return {
            **BOOSTING,
            "max_depth": 6,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "random_state": seed,
        }
    if name == "lightgbm":
        return {
            **BOOSTING,
            "subsample_freq": 1,  # without it LightGBM ignores subsample
            "colsample_bytree": 0.8,
            "random_state": seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
    if name == "catboost":
        return {
            "iterations": 500,
            "random_seed": seed,
            "verbose": 0,
            "allow_writing_files": False,  # otherwise it writes a catboost_info folder
        }
    raise ValueError(f"unknown model '{name}'")


def make_model(name: str, problem_type: ProblemType, seed: int, params: dict | None = None):
    """A new, unfitted model. `params` (tuned settings) replace the defaults they name."""
    settings = default_params(name, problem_type, seed) | (params or {})
    classifier, regressor = CLASSES[name]
    return (classifier if problem_type != "regression" else regressor)(**settings)
