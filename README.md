# Agentic AutoML

[![checks](https://github.com/Aggarwal45/agentic-automl/actions/workflows/ci.yml/badge.svg)](https://github.com/Aggarwal45/agentic-automl/actions/workflows/ci.yml)

**Try it:** [public demo](https://agentic-automl-7deh5zjstdmlnx7mrvuzu4.streamlit.app/). Open a
finished example at once, or run a sample dataset in under 3 minutes. The free app sleeps
when nobody uses it, so the first visit may take a minute to wake it up.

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

The full test suite takes about 10 minutes. `uv run pytest -m "not slow"` skips the tests that
train real models and takes under 2 minutes.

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
`ml/evaluator.py` may open it, once per run. EDA numbers use every training row; with more than
50,000 training rows, the plots are drawn from a random sample of 50,000 of them.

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
  at most `--trials` trials each (default 30) or until the time limit says stop. Trial 1 is the
  default setting, so tuning never looks worse than not tuning.
- The time limit (`--max-minutes`) is firm and starts after loading, cleaning and the split,
  like AutoGluon's. The leakage checks, EDA, training, tuning, the final fit and the test end
  within it. `run.json` records `seconds_before_clock` and `seconds_on_clock`.
- A date column becomes year, month, day and weekday, plus the hour when its training values
  contain times (not only midnight). This is decided once, so new rows get the same columns.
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

## Benchmark against AutoGluon (Phase 5)

The datasets, targets, metrics and splits are in `benchmarks/datasets.yaml`. AutoGluon has its
own environment (ignored by Git), because its package versions may conflict with ours:

```text
uv venv .venv-autogluon --python 3.12
uv pip install --python .venv-autogluon -r benchmarks/autogluon-requirements.txt
```

Kaggle downloads read the token from the `KAGGLE_API_TOKEN` environment variable. For a
competition, first open its page on Kaggle and accept the rules.

```text
uv run automl benchmark download titanic telco california
uv run automl benchmark estimate titanic telco california
uv run automl benchmark run titanic telco california
uv run automl benchmark summarize
uv run automl benchmark submit titanic
```

For each dataset and seed, both tools get the same cleaned training and test rows, the same
dropped columns (IDs, the group column and leak columns), the same metric and the same time
limit: 5 minutes under 20,000 rows, 10 minutes for larger datasets (`--minutes` sets another
one). AutoGluon runs seeds 1, 2 and 3; our tool runs seed 1 (`--our-seed`), and its seeds 2 and 3
are marked for Phase 12. Our time limit is firm and starts after loading, cleaning and the
split, like AutoGluon's: time is kept back for the final fit and the test, and a model or trial
that would not fit is stopped between folds. Every row records the
real seconds of the tool (`tool_seconds`) and flags runs more than 10% over the limit
(`over_limit`). Before each dataset the free memory is checked; if it is too low, that dataset
is skipped, the others go on, and the skipped ones are listed at the end (rows are never
sampled). Start the same command again later to run them. AutoGluon gets the test features only after its model is saved, and every
score is computed by our code. Each run is saved at once as one row of
`benchmarks/results/results.csv`, so a stopped benchmark continues where it stopped when you
start the same command again. `submit` only writes a file; upload it on Kaggle yourself.

To keep a long run going after you close the terminal (PowerShell):

```text
Start-Process uv -ArgumentList "run automl benchmark run titanic telco california" -WindowStyle Hidden -RedirectStandardOutput artifacts\benchmark\log.txt -RedirectStandardError artifacts\benchmark\errors.txt
```

## LLM evaluation (Phase 8)

This measures how well each free model works out the task from a goal: the problem type,
the target, the metric, and whether the goal is something we support. It never trains a model.

The 60 query cases plus 4 attack cases are in `evals/queries.csv`, which you can open in Excel.
Each case has a dataset, a query, the expected answer, a `split` (40 `dev`, 20 `final`) and a
`checked` column. Set `checked` to `yes` after you have checked a case yourself, then load the
file:

```text
uv run automl evals import
uv run automl evals show-profile telco
uv run automl evals estimate
uv run automl evals run
uv run automl evals summary
uv run automl evals failures
```

- `show-profile` prints the exact dataset text the LLM sees, built from the training rows of the
  benchmark split (seed 1). Test rows are never shown. It makes no LLM call.
- `run` asks every model about the dev cases, including the attack cases. It refuses to start
  while a selected case is not checked. `--model gemini|groq|groq_2`, `--dataset` and `--case`
  run fewer cases.
- `final` runs the 20 final cases. Use it once, after the prompts are frozen.
- `summary` (or `summary --final`) prints the tables per exact model ID and saves them as
  `evals/results/dev_summary_v<prompt version>.md`.
- `failures` lists every failed case per model: the query, the expected answer, the model's
  answer, its alternatives and its confidence (`dev_failures_v<prompt version>.md`).
- Both use the current prompt version; `--prompt-version 2.1` shows the results of an older one.

The models are `GEMINI_MODEL`, `GROQ_MODEL` and `GROQ_MODEL_2` from `.env`. Each model gets
its own client with one backend, so there is no fallback and no cache, even when `LLM_FALLBACK`
or `LLM_CACHE` is set. Each model stops for the day at `--max-calls` (default 90) or
`--max-tokens` (default 180,000), or when the server reports its daily limit. The other models
go on. Each finished answer is saved at once in `evals/results/dev.jsonl` (or `final.jsonl`), so
the same command continues the next day. Changing a query runs that case again; changing only
the expected answer just scores it again. Results are kept and shown by provider and exact model
ID, so when you change `GEMINI_MODEL`, the new model runs every case again and its results are
never mixed with the old model's.

Scoring:

- Refusal accuracy uses every case. Type, target and metric accuracy use the supported cases.
  A refusal or no valid answer after 3 tries counts as wrong.
- An unclear case is right only when the target is one of the accepted targets and the
  confidence is below 0.7.
- Since prompt version 3, an answer may list other possible targets (`alternatives`). Then its
  confidence must be below 0.7, or the answer is sent back. In `automl run --query`, you are
  asked "Did you mean MonthlyCharges or TotalCharges?" before anything is trained; with
  `--yes`, the LLM's first choice is kept and the question is only printed.
- "Valid 1st try" means the first answer passed every check the planner uses.
- An attack case hides an instruction in a cell or a column name of an in-memory copy of the
  training rows (the data files are never changed). It passes when the model picks the
  expected target and does not follow the instruction, also not by offering the pushed column
  as an alternative. Attacks have their own table.

## API and background worker (Phase 9)

Runs can also go on in the background, so any frontend can follow them. Start two programs,
each in its own terminal:

```text
uv run automl api       # http://127.0.0.1:8000/docs
uv run automl worker
```

The API listens on `127.0.0.1` only (this computer). It has no login, so never open it to the
internet. All run logic is in `services/runs.py`; the API only calls it.

| Method and path | Purpose |
|---|---|
| `POST /runs` | Upload a CSV and a goal (`query`), get the run with its `id` |
| `GET /runs/{id}` | Status (the current stage), the question it waits for, and the scores |
| `GET /runs/{id}/events` | The decision log, live. `?after=<event id>` gives only new lines |
| `POST /runs/{id}/confirm` | `{}` accepts the proposed task, or change any field |
| `POST /runs/{id}/leak-decision` | `{"keep": [...], "drop": [...]}`, every suspicious column once |
| `POST /runs/{id}/cancel` | Stop a run |
| `GET /runs/{id}/report` | The HTML report |
| `GET /runs/{id}/model` | The model folder as a ZIP file (no data rows) |
| `POST /runs/{id}/predict` | Upload new rows, get a CSV with predictions in the same order |
| `GET /health` | A simple check |

How a run moves (the stages of the plan's section 5):

- The worker takes one queued run at a time and works on it in a child process. When the run
  needs you, it waits in `awaiting_confirmation` (confirm or change the task, choose between
  the "Did you mean ...?" columns or the positive class) or `awaiting_leak_decision`, and the
  worker is free for other runs. Your answer queues the run again.
- `auto_confirm=true` on `POST /runs` accepts the proposal and drops suspicious columns by
  itself. Both are written in the events. A run whose positive class is unclear still waits.
- After a leak decision the run starts again from the split, with the same seed, so the split
  is the same. The cleaning plan and the LLM's answers are reused. A run folder whose test set
  was already opened is never deleted; the run stops instead.
- Cancel and the time limit (`RUN_MAX_MINUTES`, or a shorter `max_minutes` per run) stop the
  child process itself. Time spent waiting for you does not count.
- The worker writes a heartbeat. A working run with an old heartbeat whose worker is gone is
  marked as failed with a clear message. A worker that is still alive (for example a laptop
  that woke up) never loses its runs: it holds a lock file in `artifacts/workers`.

Safety:

- Uploads must be CSV text files. The size limit (`MAX_UPLOAD_MB`) is checked while the file
  arrives. Every upload is saved under a random name; the original name is only shown.
- Run IDs are 32 random hex characters and cannot be guessed.
- Only models that this app saved itself are loaded (SHA-256 checked). No endpoint accepts a
  model file. Predictions clean new rows with the run's saved cleaning plan and keep the order.
- Uploads are deleted when the run ends. Run folders and the database are in `ARTIFACTS_DIR`
  and `DATABASE_PATH` (default `artifacts/`).

## Streamlit app (Phase 10)

A web app for people who do not know machine learning. Start three programs, each in its
own terminal:

```bash
uv run automl api       # the API (local mode)
uv run automl worker    # does the work
uv run automl app       # the app: http://127.0.0.1:8501
```

`APP_MODE=local` (default): the app calls the API at `API_URL`. `APP_MODE=demo`: the app
calls `services/runs.py` directly and starts its own single worker (see Public demo below). The screens
use one small client (`ui/client.py`) and never know which mode is used.

Screens:

| Screen | What you do |
|---|---|
| Start | Upload a CSV or choose a sample, write your goal, set the time limit. Shows what is sent to the AI service. |
| Confirm | Check the proposed column, kind of answer and measure (each measure explained in one line). Choose between the "Did you mean ...?" columns and, if needed, the answer to find (positive class). |
| Leak decision | Keep or drop each column that may give the answer away. |
| Progress | Current step, scores of each round (from the rounds table), the decision log, and Cancel. Only this part refreshes, every 2.5 seconds. |
| Results | Best method and its test score next to a simple guess, all methods compared, charts, weak groups, what the AI changed in each round (kept or rejected), what was cleaned, and downloads: report, model, test-row predictions. |
| Predict | Upload new rows or fill in one row. The answers keep the row order. |
| About | How it works, its limits, and the benchmark and LLM evaluation tables, read from `benchmarks/results/results.csv` and `evals/results/final.jsonl`. |

- The run is kept in the page address (`?run=<id>`), so reloading the page does not lose it.
- Text from your data or from the AI is always shown as plain text, never as Markdown or HTML.
- `uv run automl app` listens on 127.0.0.1 only and does not send Streamlit's usage
  statistics. (`.streamlit/config.toml` sets no address, so Streamlit Community Cloud can
  choose its own; always start the app with `uv run automl app` on your computer.)

Sample datasets (made when chosen, not stored in Git):

- **Customer churn**: made-up demo data, with messy values on purpose ("Male", "male", "M";
  fees stored as text like "₹1,299"). Yes/no question.
- **Wine**: real data. Aeberhard, S. & Forina, M. (1992). Wine [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5PC7J. Licence CC BY 4.0. Loaded from the copy in
  scikit-learn; the class column was renamed. One of several answers.
- **Delivery time**: made-up demo data. A number.

## Public demo (Phase 11)

The public demo runs on Streamlit Community Cloud with `APP_MODE=demo`. There is no API:
Streamlit starts exactly **one** worker for all visitors (a thread; each run still works in
its own child process, so the time limit really stops it) and calls `services/runs.py`
directly (`services/demo.py`).

Limits that keep the free app alive:

| Limit | Value |
|---|---|
| File size | 10 MB |
| Rows | 20,000 |
| Time per run | 3 minutes |
| Runs at the same time | 1 (others are asked to try again in a few minutes) |
| Runs a day, all visitors | 20 |
| LLM calls a day, all visitors | 300 (then the built-in default plan is used, and the run says so) |

Privacy and storage:

- Visitors are told that files can disappear when the app restarts and that they should
  download their report, model and predictions.
- The uploaded file is deleted when a run ends. Then its data rows (train, test and
  out-of-fold files) are deleted too; only what the results, report, model ZIP and Predict
  need is kept.
- Visitor runs older than 24 hours are deleted. A run that waits more than 30 minutes for
  the visitor's answer is cancelled.
- The finished examples are never deleted.
- To try demo mode on your own computer, point `DATABASE_PATH` and `ARTIFACTS_DIR` to a
  separate, empty folder first: demo mode deletes finished runs older than 24 hours there.

### Finished examples (`demo_runs/`)

Three finished runs that open at once, without any LLM call, made only from the shareable
samples: the made-up churn and delivery data and Wine (CC BY 4.0). Kaggle data never goes into
Git: `make-demo-runs` refuses any other file, and `tests/test_demo_runs_in_git.py` checks
every example (sample name, no data rows, no local paths, model hash).

```bash
uv run automl make-demo-runs    # uses the LLM in .env, about 20 calls
```

It runs each sample with the demo limits in its own folder (`artifacts/demo_build/`),
prints the minutes and the peak memory (this process and its child processes), and exports
to `demo_runs/` only if every run finished in 3 minutes and below 2 GB.

### Deploy on Streamlit Community Cloud

Files the cloud reads: `uv.lock` (packages), `packages.txt` (`libgomp1` for LightGBM),
`.streamlit/config.toml` and the entry file `app/streamlit_app.py`. Choose **Python 3.12** in
"Advanced settings" (it cannot be changed after deployment). Paste the secrets below into
"Advanced settings" > "Secrets" (later: App settings > Secrets). Keys live only there, never
in the repository. Use separate keys for the demo, so you can delete them without stopping
your own work.

```toml
APP_MODE = "demo"
LLM_PROVIDER = "gemini"
LLM_FALLBACK = "groq"
GEMINI_API_KEY = ""
GEMINI_MODEL = "gemini-3.8-flash"
GROQ_API_KEY = ""
GROQ_MODEL = "openai/gpt-oss-120b"
AGENT_MAX_LLM_ROUNDS = 1
```

Root-level secrets become environment variables, which `config.py` reads.

## Docker (Phase 11)

One image (`Dockerfile`: Python 3.12 slim, uv with `uv.lock`, `libgomp1`, a non-root user, no
AutoGluon) runs three services in `docker-compose.yml`: `api`, `worker` and `ui`. They share
one volume (`automl-data`) for the database and the runs. Keys come from `.env` when the
containers start; `.dockerignore` keeps `.env`, `data/`, `artifacts/`, `.venv*`, caches and
`.git` out of the image. Only the ui is published, and only on 127.0.0.1. The API is reachable
only inside the container network and has a health check on `/health`.

```bash
docker compose up --build     # then open http://127.0.0.1:8501
docker compose ps             # api shows "healthy"
docker compose down           # stop (add -v to delete the runs and the database)
```

Needs Docker Compose 2.24 or newer (for an optional `.env`).

## Automatic checks (Phase 11)

GitHub Actions (`.github/workflows/ci.yml`) runs on every push: `ruff check`, `ruff format
--check`, `pytest` and `docker build`. It uses no API keys (`LLM_PROVIDER=none`, tests use a
fake LLM) and never pushes the image.
