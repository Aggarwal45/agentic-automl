"""Every fixed text of the app, for a person who does not know machine learning.

These texts are ours, so they may use Markdown. Text from a dataset or from the LLM is
never put into Markdown (see ui/common.py).
"""

# The stages of section 5, in the order a run goes through them.
STEPS = [
    ("queued", "Waiting to start"),
    ("profiling", "Reading your file"),
    ("understanding", "Understanding your goal"),
    ("cleaning", "Planning the cleaning"),
    ("splitting", "Cleaning and putting test rows aside"),
    ("exploring", "Looking for problems in the data"),
    ("training", "Training and comparing methods"),
    ("reviewing", "The AI reviews the results"),
    ("tuning", "Fine-tuning the best methods"),
    ("testing", "Final test on the rows put aside"),
    ("reporting", "Writing the report"),
]
STEP_NAMES = dict(STEPS)

STAGE_HELP = {
    "queued": "The run waits until the worker is free.",
    "profiling": "Counting rows, finding the type of each column, missing values and copies.",
    "understanding": "Working out which column to predict, what kind of answer it is, and "
    "how to measure success.",
    "cleaning": "Deciding how to fix messy values, such as 'Male', 'male' and 'M', or "
    "numbers stored as text.",
    "splitting": "Fixing the values, then locking away 20% of the rows as test rows. "
    "Nothing looks at them until the very end, so the final score is honest.",
    "exploring": "Checking the other 80% for problems, such as a column that gives away "
    "the answer.",
    "training": "Several methods learn from the data. Each is scored on rows it did not "
    "learn from (cross-validation), all on the same parts of the data, so the comparison "
    "is fair.",
    "reviewing": "The AI reads the scores and may suggest changes. A change is kept only if "
    "it really scores better.",
    "tuning": "Trying other settings for the two best methods.",
    "testing": "The chosen model predicts the locked test rows, once.",
    "reporting": "Writing the report and a short explanation.",
}

PROBLEM_TYPES = {
    "binary": "a yes/no question (two possible answers)",
    "multiclass": "one of several answers",
    "regression": "a number",
}

PRIVACY_LLM = (
    "**Privacy:** to understand your goal and plan the work, the app sends the column "
    "names, a few example values and summary numbers of your file to the AI service "
    "**{provider}**. Free plans may use what you send to improve their models. Do not "
    "upload personal, medical or secret data. Your rows are trained on this computer."
)
PRIVACY_NONE = (
    "**Privacy:** no AI service is set up (LLM_PROVIDER and LLM_FALLBACK are both none), "
    "so nothing leaves this computer. Built-in rules make every decision instead of an AI."
)

ABOUT_STEPS = [
    "**1. Read.** Your CSV file is read and every column gets a type.",
    "**2. Understand.** An AI (or built-in rules) works out what you want to predict and "
    "how to measure success. You confirm or change it.",
    "**3. Clean and lock away.** Messy values are fixed. Then 20% of the rows are locked "
    "away as test rows.",
    "**4. Train and compare.** Several methods learn from the other rows and are compared "
    "fairly, on the same parts of the data.",
    "**5. Improve.** The AI reads the scores and suggests changes. A change is kept only if "
    "it really beats the best plan so far.",
    "**6. Test once.** The winner predicts the locked test rows once. That score is what "
    "you can expect on new data.",
]
LIMITS = [
    "It predicts one column of a table: a yes/no answer, one of several answers, or a "
    "number. It does not do grouping (clustering), forecasting far ahead, images or text "
    "writing.",
    "The AI only chooses settings. It never writes code that runs, and every number comes "
    "from code, not from the AI.",
    "A good score on old data does not prove that the model is fair or that it will keep "
    "working when the world changes.",
    "Important inputs are not causes: changing them in real life does not have to change "
    "the result.",
    "Free AI plans have daily limits. When the limit is reached, the built-in default plan "
    "is used and the app says so.",
]

# What went wrong, and what to do next, for each kind of client error.
ERROR_TITLES = {
    "not_found": "This run does not exist (or the link is wrong).",
    "conflict": "This is not possible right now.",
    "too_large": "The file is too large.",
    "not_csv": "This file is not a CSV text file.",
    "bad_answer": "Something in your answer cannot be used.",
    "busy": "The public demo cannot start your run right now.",
    "offline": "The app cannot reach the API.",
    "error": "Something went wrong on the server.",
}
NEXT_STEPS = {
    "not_found": "Start a new run with the button on the left.",
    "conflict": "The page shows the run as it is now. Reload the page and try again.",
    "too_large": "Use a smaller file: remove rows or columns you do not need, or keep a "
    "random part of the rows.",
    "not_csv": "Save the file as CSV first. In Excel: File > Save As > 'CSV UTF-8'. "
    "Excel files (.xlsx), ZIP files and models are not accepted.",
    "bad_answer": "Read the note below, change your answer and try again.",
    "busy": "Read the note below. Meanwhile, open one of the finished examples on the "
    "Start page: they open at once.",
    "offline": "Start the API in a terminal with: uv run automl api. Then reload this page.",
    "error": "Try again. If it happens again, start a new run.",
}

# Hints for a failed run, found by words in its error message.
FAILED_HINTS = [
    ("time limit", "Try again with a longer time limit, or a smaller file."),
    (
        "worker stopped",
        "The worker was stopped while it worked. Start the worker again "
        "(uv run automl worker), then start a new run.",
    ),
    ("test set", "Start a new run with the same file."),
    ("rows", "Check that the file has enough rows with a value in the column to predict."),
]
FAILED_DEFAULT = "Check your file and goal, then start a new run."

NOT_SUPPORTED_HELP = (
    "This app predicts one column of a table. Good goals look like: 'predict which "
    "customers will leave', 'predict the price of a house', 'which of 3 wine types is it'."
)

# Why the AI stopped improving, for Results (the agent log's stop_code).
STOP_TEXT = {
    "no_llm": "No AI service is set up, so the built-in default plan was used for training.",
    "calls": "The AI call limit for this run was reached, so no more changes were tried.",
    "time": "There was not enough time left for another round.",
    "no_review": "The AI's suggested changes failed our safety checks, so they were "
    "rejected and the best plan so far was kept.",
    "review_stop": "The AI said the plan was good enough.",
    "repeated": "The AI suggested a plan that was already tried.",
    "not_better": "The AI's last change did not beat the best plan, so it was rejected.",
    "failed": "The AI's last change could not be trained, so it was rejected.",
    "max_rounds": "The most rounds allowed were done.",
}

# Public demo (Phase 11, APP_MODE=demo)
DEMO_STORAGE = (
    "This is a free public demo. Its files can disappear when the app restarts, and runs "
    "are deleted after 24 hours. **Download your report, model and predictions** if you "
    "want to keep them."
)
DEMO_LIMITS = (
    "Demo limits: CSV files up to {max_upload_mb} MB and {max_rows:,} rows, {max_minutes} "
    "minutes per run, one run at a time and {runs_per_day} runs a day for all visitors. "
    "Your uploaded file is deleted when the run ends."
)
DEMO_EXAMPLES = (
    "**Finished examples.** These runs were made earlier with the sample datasets. They "
    "open at once, with no waiting and no AI call."
)
DEMO_WORKER_HINT = "Another visitor's run may be working. Yours starts when it is free."

WORKER_HINT = (
    "No worker has started on this run yet. Is the worker running? Start it in a terminal "
    "with: **uv run automl worker**"
)
