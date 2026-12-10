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
