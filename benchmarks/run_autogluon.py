"""AutoGluon side of the Phase 5 benchmark. Runs ONLY in the separate environment:

    .venv-autogluon\\Scripts\\python.exe -I benchmarks/run_autogluon.py fit --spec spec.json
    .venv-autogluon\\Scripts\\python.exe -I benchmarks/run_autogluon.py predict --spec spec.json

It never imports automl_agent (its package versions may differ). Our own environment
prepares the files, opens the locked test set and computes every score.

fit:     reads the TRAINING rows only (spec["train_file"]) and saves the predictor.
predict: reads test FEATURES only (no target column) and writes predictions:
         "predicted" (a class code or a number) and p0, p1, ... for classes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

# Our metric name -> AutoGluon's eval_metric name.
AG_METRICS = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "log_loss": "log_loss",
    "f1": "f1",
    "f1_macro": "f1_macro",
    "rmse": "root_mean_squared_error",
    "mae": "mean_absolute_error",
    "r2": "r2",
    "rmsle": "rmsle",  # not built into AutoGluon 1.6.3: made with make_scorer below
}


def rmsle_score(y_true, y_pred) -> float:
    """Root mean squared log error. Negative predictions count as 0, as in our code."""
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(np.asarray(y_true))) ** 2)))


def eval_metric(name: str):
    """The value for TabularPredictor(eval_metric=...)."""
    if name not in AG_METRICS:
        raise ValueError(f"No AutoGluon metric for '{name}'")
    if name != "rmsle":
        return AG_METRICS[name]
    from autogluon.core.metrics import make_scorer

    return make_scorer("rmsle", rmsle_score, optimum=0, greater_is_better=False, needs_pred=True)


# Ray (used by AutoGluon for parallel fold fitting and for the DyStack sub-fit) crashed
# with "Windows fatal exception: access violation" on this laptop. These settings keep
# AutoGluon's models and preset the same, but fit the folds one after another, without Ray.
NO_RAY = {"fold_fitting_strategy": "sequential_local"}
NO_RAY_DYSTACK = {"memory_safe_fits": False}


def fit(spec: dict) -> dict:
    import pandas as pd
    from autogluon.tabular import TabularPredictor, __version__

    train = pd.read_parquet(spec["train_file"])
    started = time.monotonic()
    predictor = TabularPredictor(
        label=spec["target"],
        problem_type=spec["problem_type"],
        eval_metric=eval_metric(spec["metric"]),
        path=spec["model_dir"],
        positive_class=1 if spec["problem_type"] == "binary" else None,
        verbosity=2,
    )
    predictor.fit(
        train,
        time_limit=spec["time_limit"],
        presets=spec["preset"],
        ag_args_ensemble={"model_random_seed": spec["seed"], **NO_RAY},
        ds_args=NO_RAY_DYSTACK,
    )
    board = predictor.leaderboard(silent=True)
    best = predictor.model_best
    info = {
        "autogluon_version": __version__,
        "preset": spec["preset"],
        "time_limit": spec["time_limit"],
        "seed_setting": (
            f"model_random_seed={spec['seed']}; fold_fitting_strategy=sequential_local; "
            "ds_args.memory_safe_fits=False (no Ray: it crashed on Windows)"
        ),
        "fit_seconds": round(time.monotonic() - started, 1),
        "best_model": best,
        # AutoGluon's own validation score of the best model, higher is better.
        "val_score": float(board.loc[board["model"] == best, "score_val"].iloc[0]),
        "n_models": int(len(board)),
        "train_rows": int(len(train)),
        "columns": [c for c in train.columns if c != spec["target"]],
    }
    Path(spec["fit_info_file"]).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def predict(spec: dict) -> None:
    import pandas as pd
    from autogluon.tabular import TabularPredictor

    features = pd.read_parquet(spec["test_features_file"])
    if spec["target"] in features.columns:
        raise ValueError("The test features must not contain the target column.")
    predictor = TabularPredictor.load(spec["model_dir"])
    out = pd.DataFrame(index=features.index)
    out["predicted"] = predictor.predict(features).to_numpy()
    if spec["problem_type"] != "regression":
        chances = predictor.predict_proba(features, as_multiclass=True)
        for code in range(spec["n_classes"]):
            out[f"p{code}"] = chances[code].to_numpy() if code in chances.columns else 0.0
    out.to_parquet(spec["predictions_file"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["fit", "predict"])
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if args.step == "fit":
        fit(spec)
    else:
        predict(spec)


if __name__ == "__main__":
    main()
