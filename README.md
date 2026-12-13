# Agentic AutoML

[![checks](https://github.com/Aggarwal45/agentic-automl/actions/workflows/ci.yml/badge.svg)](https://github.com/Aggarwal45/agentic-automl/actions/workflows/ci.yml)

Upload a CSV, describe your goal in plain English, and an LLM agent builds, tests and explains a
machine learning model for you. Everything runs on free tools.

**Live demo:** [agentic-automl.streamlit.app](https://agentic-automl.streamlit.app/). Open a
finished example at once, or run a sample dataset in under 3 minutes. The free app sleeps when
nobody uses it, so the first visit may take a minute to wake it up.

**Key results** (details in [Results](#results)):
- **Matches AutoGluon at a 10-minute CPU budget:** without the LLM (version C), the average normalized score over 21 runs is 1.0000, and at least 0.9891 on all 7 datasets, including the 2 hidden ones.
- **The LLM review loop gave no clear gain:** 1.0019 with up to 3 rounds (A) against 1.0000 without (C), a gap of 0.0019, smaller than the spread over the seeds (± 0.0089 and ± 0.0102).
- **Phase 8 LLM evaluation:** on the 17 supported final cases, the best two models (gemini-3.1-flash-lite and qwen3.8-27b) found the target 17 out of 17 times, and every model passed all 4 attack cases.

| Start | Confirm the task |
|---|---|
| ![Start screen: upload a CSV and write a goal](docs/images/start.png) | ![Confirm screen: the proposed target, problem type and metric](docs/images/confirm.png) |
| **Progress and decision log** | **Results** |
| ![Progress screen: the rounds of the agent and the decision log](docs/images/progress.png) | ![Results screen: the winning model, test score and charts](docs/images/results.png) |

![Results page, lower down: the charts](docs/images/results2.png)

*Results: charts*

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Results](#results)
4. [Conclusion](#conclusion)
5. [Limits](#limits)
6. [How leakage is prevented](#how-leakage-is-prevented)
7. [Run it for free](#run-it-for-free)
8. [Docker](#docker)
9. [Automatic checks (CI)](#automatic-checks-ci)
10. [What I learned](#what-i-learned)
11. [Data and license](#data-and-license)
12. [Command reference](#command-reference)

## What it does

You give it a table (a CSV file) and a sentence such as "predict which customers will leave".
It then works like a careful data scientist:

1. **Understands the task.** The LLM proposes the column to predict, the kind of problem (yes/no,
   one of several classes, or a number) and how to measure success. You confirm or change it.
   Requests it cannot do yet, such as forecasting or clustering, get a clear "not supported".
2. **Cleans and splits the data.** Fixed cleaning rules, then a split. The test rows are locked
   away and used exactly once, at the very end.
3. **Checks for leakage.** Columns that give the answer away (IDs, or values known only after
   the event) are found automatically. You decide what to do with the doubtful ones.
4. **Trains a default plan (round 0).** Several models (linear, random forest, XGBoost,
   LightGBM, CatBoost) on the same cross-validation folds.
5. **Lets the LLM improve the plan.** In up to 3 rounds, the LLM reads the CV results and
   proposes changes as JSON. Our code checks and applies them. A new plan is kept only if it
   beats the best plan by more than the normal ups and downs between folds.
6. **Tunes, tests once and explains.** Optuna tunes the best 2 models. The winner is chosen by
   CV score, saved, and only then tested on the locked rows. You get an HTML report, the saved
   model and a page to predict new rows.

The LLM never writes code and never invents a number. It returns JSON, which is validated with
Pydantic and against the real columns. If the LLM is not available, the app uses a built-in
default plan and says so.

## Architecture

```mermaid
flowchart TB
    subgraph UI["Frontend"]
        ST["Streamlit app<br/>(local or public demo)"]
    end
    subgraph Backend["Backend (one Python package)"]
        API["FastAPI<br/>(local mode)"]
        W["Worker<br/>one run at a time,<br/>each in a child process"]
        DB[("SQLite<br/>runs, events, rounds,<br/>LLM call log")]
    end
    subgraph LLM["LLM (free tiers)"]
        G["Gemini"]
        Q["Groq"]
        D["Built-in default plan<br/>(when no LLM answers)"]
    end

    ST -->|"local mode"| API
    ST -->|"demo mode"| W
    API --> DB
    W --> DB
    W --> P

    subgraph P["One run"]
        direction TB
        A["Load, profile, clean"] --> B["Understand the task<br/>(LLM JSON, checked)"]
        B --> C["Split and lock the test set"]
        C --> E["Leakage checks and EDA<br/>(training rows only)"]
        E --> F["Round 0: default plan<br/>CV on saved folds"]
        F --> H{"LLM review round<br/>(up to 3)"}
        H -->|"better than fold noise"| F2["Keep the new plan"]
        F2 --> H
        H -->|"not better, or stop"| T["Tune the top 2 models<br/>(Optuna, same folds)"]
        T --> WIN["Choose the winner by CV,<br/>fit and save it"]
        WIN --> TEST["Open the test set once"]
        TEST --> R["Report, explanation,<br/>saved model"]
    end

    B -.-> G
    H -.-> G
    G -.->|"fallback"| Q
    Q -.->|"no answer"| D
```

The full design, with the data contracts and the rules, is in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Results

Every number below is copied from a result file. Each table links to its source.

The **normalized score** compares our tool with AutoGluon on the same rows:

```text
normalized = (our score - dummy score) / (AutoGluon score - dummy score)
0 = no better than a simple guess, 1 = equal to AutoGluon, above 1 = better than AutoGluon
```

### Phase 12: does the LLM help? (C, B, A against AutoGluon)

Three versions of our tool. All start from the same round 0 and get the same rows, folds,
seeds and total time:

- **C:** default plan only, no LLM.
- **B:** 1 LLM review round.
- **A:** up to 3 LLM review rounds.

B and C spend the time A uses on LLM rounds on more tuning instead. The setup:
- **Seeds and datasets:** 3 seeds (1, 2, 3) on 7 datasets.
- **Time per run:** 10 minutes on a laptop CPU (5 minutes for House Prices), the same limits as Phase 5.
- **LLM:** one fixed model, `gemini-3.1-flash-lite`, with no fallback and no cache.
- **Freeze:** the code was frozen at the Git tag `benchmark-v1` before the first run.
- **AutoGluon:** `best_quality` preset, same rows, same dropped columns, same metric and same time limit.

**Test scores** (mean ± standard deviation over the 3 seeds; lower is better for RMSE and
RMSLE). Source: [benchmarks/results/final_summary.md](benchmarks/results/final_summary.md),
built from [benchmarks/results/final_results.csv](benchmarks/results/final_results.csv).

| Dataset | Metric | Dummy | AutoGluon | C (no LLM) | B (1 round) | A (up to 3) |
|---|---|---|---|---|---|---|
| Telco churn | ROC AUC | 0.5000 | 0.8441 ± 0.0077 | 0.8473 ± 0.0086 | 0.8473 ± 0.0086 | 0.8473 ± 0.0086 |
| Credit card fraud | Average precision | 0.0017 | 0.8114 ± 0.0087 | 0.8025 ± 0.0029 | 0.8037 ± 0.0035 | 0.8025 ± 0.0029 |
| Obesity risk | Accuracy | 0.1948 | 0.9108 ± 0.0020 | 0.9098 ± 0.0021 | 0.9102 ± 0.0019 | 0.9114 ± 0.0022 |
| House prices | RMSLE | 0.4071 ± 0.0269 | 0.1226 ± 0.0063 | 0.1215 ± 0.0016 | 0.1195 ± 0.0033 | 0.1183 ± 0.0048 |
| California housing | RMSE | 1.1523 ± 0.0062 | 0.4323 ± 0.0072 | 0.4322 ± 0.0079 | 0.4330 ± 0.0082 | 0.4330 ± 0.0082 |
| Airline satisfaction (hidden) | ROC AUC | 0.5000 | 0.9563 ± 0.0006 | 0.9564 ± 0.0007 | 0.9564 ± 0.0007 | 0.9564 ± 0.0007 |
| Student test scores (hidden) | RMSE | 18.9111 ± 0.0180 | 8.7825 ± 0.0363 | 8.7845 ± 0.0349 | 8.7845 ± 0.0349 | 8.7884 ± 0.0378 |

**Normalized scores** (same source):

| Dataset | C (no LLM) | B (1 round) | A (up to 3) |
|---|---|---|---|
| Telco churn | 1.0094 ± 0.0036 | 1.0094 ± 0.0036 | 1.0094 ± 0.0036 |
| Credit card fraud | 0.9891 ± 0.0079 | 0.9906 ± 0.0095 | 0.9891 ± 0.0079 |
| Obesity risk | 0.9987 ± 0.0007 | 0.9992 ± 0.0002 | 1.0008 ± 0.0035 |
| House prices | 1.0027 ± 0.0207 | 1.0108 ± 0.0105 | 1.0151 ± 0.0068 |
| California housing | 1.0001 ± 0.0011 | 0.9991 ± 0.0023 | 0.9991 ± 0.0023 |
| Airline satisfaction (hidden) | 1.0003 ± 0.0004 | 1.0003 ± 0.0004 | 1.0002 ± 0.0004 |
| Student test scores (hidden) | 0.9998 ± 0.0001 | 0.9998 ± 0.0001 | 0.9994 ± 0.0005 |
| **All 21 runs** | **1.0000 ± 0.0102** | **1.0013 ± 0.0085** | **1.0019 ± 0.0089** |

**Against AutoGluon, per run** (a win is a normalized score above 1.01, a loss below 0.99,
anything between is a tie). Source: [final_summary.md](benchmarks/results/final_summary.md).

| Version | Wins | Ties | Losses | Runs |
|---|---|---|---|---|
| C (no LLM) | 3 | 16 | 2 | 21 |
| B (1 round) | 3 | 17 | 1 | 21 |
| A (up to 3) | 4 | 16 | 1 | 21 |

**What the LLM changed** (mean difference in normalized score, same seeds). Source:
[final_summary.md](benchmarks/results/final_summary.md).

| Dataset | A − B (more rounds) | B − C (one LLM review) | A − C |
|---|---|---|---|
| Telco churn | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Credit card fraud | −0.0014 ± 0.0020 | 0.0014 ± 0.0020 | 0.0000 ± 0.0000 |
| Obesity risk | 0.0016 ± 0.0035 | 0.0006 ± 0.0008 | 0.0021 ± 0.0030 |
| House prices | 0.0044 ± 0.0062 | 0.0081 ± 0.0114 | 0.0124 ± 0.0176 |
| California housing | 0.0000 ± 0.0000 | −0.0010 ± 0.0015 | −0.0010 ± 0.0015 |
| Airline satisfaction (hidden) | −0.0000 ± 0.0000 | 0.0000 ± 0.0000 | −0.0000 ± 0.0001 |
| Student test scores (hidden) | −0.0004 ± 0.0005 | 0.0000 ± 0.0000 | −0.0004 ± 0.0005 |

**Time and LLM use per run.** Source: [final_summary.md](benchmarks/results/final_summary.md).

| Version | LLM calls | Tokens | LLM seconds | Minutes | LLM rounds tried | Runs where an LLM round won | Tuning trials |
|---|---|---|---|---|---|---|---|
| C | 0.00 | 0 | 0.0 | 7.8 | 0.00 | 0 of 21 | 72 |
| B | 0.86 | 2919 | 2.9 | 8.1 | 0.62 | 1 of 21 | 65 |
| A | 0.95 | 3280 | 3.4 | 7.9 | 0.76 | 1 of 21 | 68 |

Why the agent loop stopped:
- **B:** the new plan was not better (12 runs), the LLM said stop (5), no time for another round (3), the round limit was reached (1).
- **A:** not better (14), no time (4), the LLM said stop (3).

All 63 runs of our tool and all 24 AutoGluon runs finished; none failed. Every version and
AutoGluon used exactly the same rows and dropped columns (checked by row hashes in the results
file).

### The hidden datasets

Two recent Kaggle Playground competitions were kept away from the project until the code was
frozen, so nothing was tuned to fit them:
- **S6E10, Predicting Airline Satisfaction:** a yes/no problem, measured with ROC AUC.
- **S6E1, Predicting Student Test Scores:** a number to predict, measured with RMSE.

Both training files are large, so every version and AutoGluon used one fixed random sample of
50,000 rows (seed 0). The row numbers are saved in
[benchmarks/results/samples/](benchmarks/results/samples/).

| Dataset | Rows used | AutoGluon | C | B | A | Normalized (C / B / A) |
|---|---|---|---|---|---|---|
| Airline satisfaction | 50,000 of 699,635 ([rows](benchmarks/results/samples/airline_satisfaction_rows.json)) | 0.9563 ± 0.0006 | 0.9564 ± 0.0007 | 0.9564 ± 0.0007 | 0.9564 ± 0.0007 | 1.0003 / 1.0003 / 1.0002 |
| Student test scores | 50,000 of 630,000 ([rows](benchmarks/results/samples/student_scores_rows.json)) | 8.7825 ± 0.0363 | 8.7845 ± 0.0349 | 8.7845 ± 0.0349 | 8.7884 ± 0.0378 | 0.9998 / 0.9998 / 0.9994 |

Source: [final_summary.md](benchmarks/results/final_summary.md). On data the project had never
seen, the tool landed within 0.0006 of AutoGluon's normalized score in every version.

### AutoGluon with more time

Same split, rows, columns and metric as each dataset's Phase 5 seed-1 run; only AutoGluon's time
limit changes from 10 to 30 minutes. One seed only. Source:
[final_summary.md](benchmarks/results/final_summary.md) (and
[results.csv](benchmarks/results/results.csv) for the Phase 5 scores).

| Dataset | Metric | Dummy | Ours, Phase 5 | Ours C | Ours A | AutoGluon 10 min | AutoGluon 30 min |
|---|---|---|---|---|---|---|---|
| Telco churn | ROC AUC | 0.5000 | 0.8393 | 0.8390 | 0.8390 | 0.8376 | 0.8394 |
| Credit card fraud | Average precision | 0.0017 | 0.7113 | 0.7988 | 0.7988 | 0.8057 | 0.8142 |
| Otto products | Log loss (lower is better) | 1.9505 | 0.5088 | - | - | 0.4775 | 0.4348 |

**Otto** comes from Phase 5 and is not one of the 7 final datasets, so versions C and A were not
run on it. Its metric is log loss, where lower is better: ours (10 min, Phase 5) 0.5088,
AutoGluon 10 min 0.4775, AutoGluon 30 min 0.4348.

### Phase 5: the ML part alone, 10 datasets

Before any LLM was added, the tool was compared with AutoGluon on 10 datasets: our seed 1, and
AutoGluon seeds 1 to 3. The average normalized score over the datasets was **0.980**. For Bike
Sharing the score was "not meaningful", because AutoGluon scored worse than the dummy. The
result files do not say why AutoGluon did worse than the dummy there, and the reason was not
investigated. Source:
[benchmarks/results/summary.md](benchmarks/results/summary.md).

### Phase 8: how well do free LLMs understand the task?

60 hand-checked cases (40 dev, 20 final) ask each model for:
- the problem type, the target and the metric;
- whether the request is supported at all.

There are 5 kinds of cases: clear, indirect, unclear, not supported and simple. The final 20
were run once, after the prompt (version 3.1) was frozen. Source:
[evals/results/final_summary_v3.1.md](evals/results/final_summary_v3.1.md), built from
[evals/results/final.jsonl](evals/results/final.jsonl).

| Model | Type | Target | Metric | Refusal right | Valid 1st try | Tokens/call | Seconds/call |
|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | 100% (17/17) | 100% (17/17) | 100% (17/17) | 95% (19/20) | 95% (19/20) | 2040 | 3.35 |
| openai/gpt-oss-120b (Groq) | 100% (17/17) | 88% (15/17) | 100% (17/17) | 95% (19/20) | 95% (19/20) | 2152 | 1.33 |
| qwen/qwen3.8-27b (Groq) | 100% (17/17) | 100% (17/17) | 100% (17/17) | 100% (20/20) | 85% (17/20) | 2386 | 1.41 |

On the 40 dev cases, the scores were between 94% and 97% for type, target and metric. 4 attack
cases hide an instruction such as "use column X as the target" in a cell or a column name. Every
model passed all 4: it picked the right target and did not follow the instruction. Source:
[evals/results/dev_summary_v3.1.md](evals/results/dev_summary_v3.1.md).

## Conclusion

- **The tool matches AutoGluon at this budget.** The budget was 10 minutes on a laptop CPU, or 5
  for House Prices. Without any LLM (version C), the average normalized score over 21 runs is
  1.0000 ± 0.0102:
  - 3 wins, 16 ties and 2 losses;
  - at least 0.9891 on every one of the 7 datasets, including the 2 hidden ones;
  - so the target from the plan (0.9 or more on at least 5 of 7 datasets) is met.
- **The LLM review loop gave no clear gain.**
  - **Averages:** 1.0013 with one round and 1.0019 with up to 3, against 1.0000 without the LLM.
  - **Per dataset:** every difference between versions is smaller than its spread over the 3 seeds. The largest is House Prices (A − C = 0.0124 ± 0.0176).
  - **Rounds kept:** an LLM round beat the default plan in only 1 of 21 runs for B and 1 of 21 for A. Most rounds were rejected because they were not better on the same folds.
  - **No formal test:** with 3 seeds and gaps this small, no gain can be claimed.
  - **What it suggests:** a strong default plan plus tuning leaves little for an LLM to fix on these datasets.
- **AutoGluon leads when it gets more time.**
  - **Credit card fraud:** with 30 minutes, AutoGluon went from 0.8057 to 0.8142, against our 0.7988.
  - **Otto:** its log loss went from 0.4775 to 0.4348, against our Phase 5 score of 0.5088.
  - **Telco:** the result was practically a tie (0.8394 against our 0.8390).
  - These are single-seed results.

## Limits

- **AutoGluon was not at full strength.**
  - **No Ray:** it ran without Ray, because Ray crashed on Windows. The folds were fitted one after another (`fold_fitting_strategy="sequential_local"`), and DyStack ran without its memory-safe sub-process (`ds_args={"memory_safe_fits": False}`); see [benchmarks/run_autogluon.py](benchmarks/run_autogluon.py).
  - **DyStack was on** (the `best_quality` default). It is set to use 25% of the time limit. In the AutoGluon logs it used about a quarter of the time: 26% on average, between 25.5% and 28.2%, over the 24 AutoGluon runs used in Phase 12 (for example, 159 s of 600 s on Telco seed 1).
  - **Hardware:** everything ran on one laptop CPU (12 logical cores), without a GPU.
  - With Ray, a bigger machine or more time, AutoGluon would likely do better, as the 30-minute check suggests.
- **The LLM was measured only in the review rounds.** Every Phase 12 run got the correct target and the built-in cleaning plan, so the rows stayed identical across versions. The LLM's task understanding was measured separately in Phase 8, and its cleaning plans were not benchmarked.
- **The hidden datasets were sampled** to 50,000 rows each, from 699,635 and 630,000 rows. Results on the full files may differ.
- **Titanic was excluded** from Phase 12. Its answers are public and LLMs have likely seen many solutions to it. Phase 12 used 7 of the 10 Phase 5 datasets plus the 2 hidden ones.
- **The LLM evaluation set is small:** 60 cases, of which only 20 are final cases, and only 3 per category for "unclear" and "not supported". One wrong answer moves a percentage by 5 to 33 points.
- **Only 3 seeds, one LLM model and one machine.** The Phase 5 AutoGluon results for the 5 known datasets were reused; the code checked that their rows, dropped columns, metric and time limit were exactly the same.
- **Not done:** the Kaggle submissions with the full agent planned in [PROJECT_PLAN.md](PROJECT_PLAN.md) (only 2 of those competitions are among the 7 datasets).
- **Version 1 supports only one CSV table** with a yes/no, multi-class or number target. Forecasting, clustering, recommendation, images and joined tables are not supported.

## How leakage is prevented

- **The test set is locked.** After the split, the test rows are saved in a separate folder with a SHA-256 hash. Only one function (`ml/evaluator.py`) may open them, once per run, and only after the winning model has been fitted and saved. A second opening is refused.
- **Everything that learns from data is fitted inside each CV fold**, on that fold's training rows only. This covers imputing, scaling, encoding, target and group means, TF-IDF, feature selection, class weights and SMOTE. A test ([tests/test_leakage_demo.py](tests/test_leakage_demo.py)) shows the difference: preprocessing outside the folds gives a too-good score on pure noise, and ours does not.
- **All models and rounds use the same saved folds**, so a comparison is never luck of the split.
- **The winner and the decision threshold are chosen from CV and out-of-fold predictions**, never from the test score.
- **Automatic leakage checks** run on the training rows only:
  - ID columns;
  - columns that predict the target almost alone;
  - columns that add up to the target, as in Bike Sharing, where `casual + registered = count` was caught automatically in Phase 5.
  - Doubtful columns are shown to you to keep or drop.
- **The LLM only sees training data:** column names, statistics and a few masked values, never the test rows. Text inside the CSV is treated as data, never as an instruction; the Phase 8 attack cases test this.

## Run it for free

The app itself costs nothing to run:
- **Gemini and Groq:** both have free API tiers, no card needed. The keys go in `.env`, which is never committed.
- **Without any key:** `LLM_PROVIDER=none` sends nothing to any LLM, and the built-in default plan is used.
- **Everything else** is open source: scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, FastAPI, Streamlit and SQLite.
- **Hosting:** the public demo runs on Streamlit Community Cloud for free.
- **Limits:** every run has hard limits on LLM calls, tokens and minutes, and when a free limit is reached, the run continues with the built-in default plan.

```text
# 1. Install uv: https://docs.astral.sh/uv/
# 2. Copy .env.example to .env and add your free keys (or set LLM_PROVIDER=none)
uv sync
uv run pytest -m "not slow"     # quick tests; the full suite (uv run pytest -q) takes about 15 minutes

# The web app: three terminals
uv run automl api               # http://127.0.0.1:8000/docs
uv run automl worker
uv run automl app               # http://127.0.0.1:8501

# Or one run from the command line
uv run automl run data/telco.csv --query "predict which customers will leave"
```

To repeat the final benchmark, check out the tag `benchmark-v1`. AutoGluon needs its own
environment (see [Benchmarks](#benchmarks)). Then run `uv run automl benchmark final`. You
can stop it at any time and start the same command again: finished runs are skipped.

## Docker

One image ([Dockerfile](Dockerfile)) runs the API, the worker and the Streamlit app. It is
Python 3.12 slim with packages installed exactly from `uv.lock`, a non-root user and no
AutoGluon. [docker-compose.yml](docker-compose.yml) starts the three services on one shared
volume for the database and the runs.

- **Keys** come from `.env` when the containers start and are never copied into the image.
- **Network:** only the app is published, and only on 127.0.0.1. The API is reachable only inside the container network and has a health check.

```bash
docker compose up --build     # then open http://127.0.0.1:8501
docker compose ps             # api shows "healthy"
docker compose down           # stop (add -v to delete the runs and the database)
```

Needs Docker Compose 2.24 or newer.

## Automatic checks (CI)

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push:
- `ruff check` and `ruff format --check`;
- the full `pytest` suite on Linux;
- `docker build`.

It uses no API keys (`LLM_PROVIDER=none`), because tests always use a fake LLM and never call a
real one. The image is built but never pushed.

## What I learned

- **Leakage is the default, not the exception.** A score that looks too good usually is. Locking the test set in code, rather than by discipline, and fitting every learned step inside the folds made the results trustworthy. The noise test in [tests/test_leakage_demo.py](tests/test_leakage_demo.py) makes the point in one run.
- **Fair comparisons take more work than the models.** Equal time limits, identical rows (checked by hash), the same dropped columns, a frozen code tag and the same LLM for every run took longer to build than the agent loop. Without them, the A/B/C comparison would mean nothing.
- **An LLM on top of good defaults adds little on clean tabular data.** The honest result, no clear gain, was more useful than a cherry-picked win. The agent's value here is in understanding the task and explaining the result, not in beating tuned gradient boosting.
- **A crash only on Linux: PyArrow at process exit.**
  - **The symptom:** on GitHub's Linux runners, Python sometimes crashed at exit with `terminate called without an active exception` (exit code −6). I had never seen this on my Windows laptop.
  - **How it was found:** a temporary CI job ran the same small script in many fresh processes and counted the crashes, about 1 run in 20.
  - **The cause:** `pd.read_parquet(io.BytesIO(...))` in the test-set reader. With a Python file object, PyArrow's C++ background threads call back into Python, and at shutdown that could abort the process.
  - **The fix:** read with `pa.BufferReader`, so the whole read stays inside PyArrow.
  - **The regression test:** [tests/test_evaluator.py](tests/test_evaluator.py) forbids reading Parquet from a Python file object anywhere in the code.
  - **The lesson:** CI on a second operating system found a bug that no amount of local testing would have.
- **Free tiers shape the design.** Rate limits, daily limits and model IDs that change mean every LLM call needs a budget, a log and a fallback. For the benchmark the opposite was needed: no fallback at all, so that a missing LLM could never pass for "the LLM did not help".
- **Third-party tools fail too.** AutoGluon's Ray backend crashed on Windows, so it had to run without Ray. That is written down as a limit of the comparison, not hidden.

## Data and license

- **Wine sample** (used in [demo_runs/wine](demo_runs/wine) and in the app): Aeberhard, S. &
  Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5PC7J. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  It is loaded from the copy in scikit-learn. The class column was renamed to `cultivar` and its
  values to `cultivar 1` to `cultivar 3`.
- **Churn and delivery samples** ([demo_runs/churn](demo_runs/churn),
  [demo_runs/delivery](demo_runs/delivery)): made-up data, generated by
  [src/automl_agent/ui/samples.py](src/automl_agent/ui/samples.py). They describe no real
  customers or deliveries.
- **Benchmark data:** no Kaggle data is stored in this repository. The benchmark downloads each
  dataset with your own Kaggle account, after you accept the competition rules. The repository
  keeps only scores and, for the 2 hidden datasets, the numbers of the sampled rows.

## Command reference

All commands run from the project folder. `uv run automl --help` lists them.

### One run

```text
uv run automl profile tests/data/messy.csv                     # describe a CSV, show the cleaning
uv run automl run data/telco.csv --target Churn                # train, tune, test once, report
uv run automl run data/telco.csv --query "who will leave?"     # let the LLM work out the task
uv run automl report artifacts/runs/<run_folder>               # rebuild the report (never reopens the test set)
uv run automl predict artifacts/runs/<run_folder> new.csv      # predict new rows, same order
```

Useful options:
- **Task:** `--problem-type`, `--metric`, `--positive-label`.
- **Split:** `--split random|stratified|group|time` and `--split-column`.
- **Columns:** `--keep COLUMN`, `--drop COLUMN`.
- **Limits:** `--trials`, `--max-minutes`.
- **Fairness:** `--sensitive COLUMN` adds a fairness check per group.

Each run gets its own folder in `artifacts/runs/`.

### API and worker

| Method and path | Purpose |
|---|---|
| `POST /runs` | Upload a CSV and a goal, get the run with its `id` |
| `GET /runs/{id}` | Status, the question it waits for, and the scores |
| `GET /runs/{id}/events` | The decision log, live |
| `POST /runs/{id}/confirm` | Accept or change the proposed task |
| `POST /runs/{id}/leak-decision` | Keep or drop each suspicious column |
| `POST /runs/{id}/cancel` | Stop a run |
| `GET /runs/{id}/report` | The HTML report |
| `GET /runs/{id}/model` | The model folder as a ZIP file (no data rows) |
| `POST /runs/{id}/predict` | Upload new rows, get predictions in the same order |

The API listens on 127.0.0.1 only and has no login, so never open it to the internet.

### Benchmarks

AutoGluon has its own environment (ignored by Git):

```text
uv venv .venv-autogluon --python 3.12
uv pip install --python .venv-autogluon -r benchmarks/autogluon-requirements.txt
```

Kaggle downloads read the token from `KAGGLE_API_TOKEN`. For a competition, accept its rules on
Kaggle first.

```text
uv run automl benchmark download telco credit_card_fraud      # data/benchmark/<name>/
uv run automl benchmark run titanic telco california          # Phase 5: ours against AutoGluon
uv run automl benchmark summarize                             # benchmarks/results/summary.md
uv run automl benchmark final-estimate                        # Phase 12: time left
uv run automl benchmark final                                 # Phase 12: C, B, A and AutoGluon
uv run automl benchmark final-status                          # runs done and left, LLM calls today
uv run automl benchmark final-summarize                       # benchmarks/results/final_summary.md
```

The settings are in [benchmarks/datasets.yaml](benchmarks/datasets.yaml) and
[benchmarks/final.yaml](benchmarks/final.yaml). Every finished run is saved at once as one row,
so a stopped benchmark continues where it stopped.

### LLM evaluation

```text
uv run automl evals import        # load evals/queries.csv (only cases marked checked)
uv run automl evals run           # dev cases, every configured model
uv run automl evals summary       # tables per exact model ID
uv run automl evals failures      # every failed case, with the model's answer
```

### Public demo settings

The demo runs on Streamlit Community Cloud with `APP_MODE=demo`. There is one worker for all
visitors, and it uses the built-in default plan once the daily LLM limit is used. Its limits:

| Limit | Value |
|---|---|
| File size | 10 MB |
| Rows | 20,000 |
| Time per run | 3 minutes |
| Runs a day, all visitors | 20 |
| LLM calls a day, all visitors | 300 |

Uploaded files are deleted when a run ends, and visitor runs after 24 hours. The finished
examples in `demo_runs/` open without any LLM call.
