# Agentic AutoML

Upload a CSV, describe your goal in plain English, and an LLM agent builds, tests and explains a
machine learning model for you. Everything runs on free tools.

Status: work in progress. See `PROJECT_PLAN.md` for the full plan.

## Quick start

1. Install [uv](https://docs.astral.sh/uv/).
2. Copy `.env.example` to `.env` and add your own free API keys. Never commit `.env`.
3. Run:

```text
uv sync
uv run automl version
uv run pytest -q
```

Describe a CSV file and see what the default cleaning would change:

```text
uv run automl profile tests/data/messy.csv
```

Split the data, lock the test set, and run EDA and leakage checks on the training rows:

```text
uv run automl explore data/titanic.csv --target Survived
uv run automl explore data/titanic.csv --target Survived --predict-file data/test.csv
uv run automl explore sales.csv --target total --problem-type regression --split time --split-column date --seed 7
```

Options: `--problem-type binary|multiclass|regression` (guessed if not given),
`--split random|stratified|group|time`, `--split-column` (for group and time splits),
`--seed` (default `RANDOM_SEED`), `--predict-file` and `--out` (default `artifacts`).
Each run gets its own folder in `artifacts/runs/`. The test set is saved in `locked/` and only
`ml/evaluator.py` may open it, once per run.

Train every model of a hand-written plan on the same CV folds and compare them (no LLM yet):

```text
uv run automl train data/titanic.csv --target Survived --plan examples/plans/titanic.json
uv run automl train data/wine.csv --target target --plan examples/plans/wine.json
uv run automl train churn.csv --target Churn --positive-label Yes --drop refund_amount
```

A plan is a `PipelinePlan` JSON file (see `src/automl_agent/schemas.py` and `examples/plans/`).
Without `--plan`, every column gets automatic settings and all models are trained. The dummy
model and the linear model are always trained as baselines.

- Everything that learns from data (group means, imputing, encoding, TF-IDF, scaling, feature
  selection, class weights and SMOTE) is fitted inside each CV fold, on that fold's training rows.
- ID columns, the group column of a group split, and columns marked "drop" in `leakage.json`
  are never used. Columns marked "ask" need your choice: `--keep COLUMN` or `--drop COLUMN`.
- Classes are numbered from 0 and saved in `target_mapping.json`. For a binary target the
  positive class is 1. It is chosen automatically for 0/1, True/False, Yes/No and Y/N; for other
  labels, pass `--positive-label`. If a choice is missing, training stops and prints the exact
  command to run.
- Other options: `--metric`, `--max-minutes` (default `RUN_MAX_MINUTES`), and `--problem-type`,
  `--split`, `--split-column`, `--seed` and `--out` as in `explore`. Results are saved in the run folder, in `training/results.json`.
- The test set is not opened in this step.

Do everything in one command: train, tune, test once, save the model and write a report:

```text
uv run automl run data/telco.csv --target Churn
uv run automl run data/titanic.csv --target Survived --sensitive Sex --trials 30 --max-minutes 20
```

- The best 2 models by CV score (never the dummy) are tuned with Optuna on the same saved folds,
  at most `--trials` trials each (default 30) or until 85% of the time limit. Trial 1 is the
  default setting, so tuning never looks worse than not tuning.
- The winner is chosen by CV score. If the top two are practically equal (the rule in section 6.4
  of `PROJECT_PLAN.md`), the faster one wins and the report says so.
- Binary problems with the metric F1 or accuracy get a decision threshold, searched on
  out-of-fold predictions of the training rows. Other metrics keep 0.5.
- The winner is fitted on all training rows and saved (`model.joblib`, `winner.json` with its
  settings, threshold and SHA-256) BEFORE the test set is opened, once. The test predictions are
  saved at once in `test/predictions.parquet`.
- The report (`report.html`) is one file for people without ML knowledge: test score with a 95%
  range, the confusion matrix in words, why the winner won, SHAP importance, groups with the
  most mistakes, training/CV/test scores side by side, and a fairness check per `--sensitive`
  column. Other options are the same as for `train`.

Build the report again from the saved files (for example after a chart failed). This never
opens the test set again:

```text
uv run automl report artifacts/runs/<run_folder>
```

Predict new rows with a saved run. Every row gets a prediction, in the original order, with the
original labels (such as Yes and No) and one probability column per class:

```text
uv run automl predict artifacts/runs/<run_folder> data/test.csv
uv run automl predict artifacts/runs/<run_folder> new.csv --out predictions.csv
```

New data is cleaned with the saved cleaning plan. A missing column gives a clear error; extra
columns and the target column are ignored. The model file is only loaded if its SHA-256 matches
the one saved with it.
