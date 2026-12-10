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
