"""Start benchmarks/run_autogluon.py in AutoGluon's own environment (.venv-autogluon).

AutoGluon runs as a separate process because its package versions may conflict with
ours. Files go in and out; no Python object crosses between the two environments.
"""

import subprocess
from collections.abc import Callable
from pathlib import Path

AG_PYTHON = Path(".venv-autogluon/Scripts/python.exe")
AG_SCRIPT = Path("benchmarks/run_autogluon.py")
PRESET = "best_quality"
SETUP = (
    "uv venv .venv-autogluon --python 3.12\n"
    "uv pip install --python .venv-autogluon -r benchmarks/autogluon-requirements.txt"
)
PREDICT_TIMEOUT = 30 * 60  # seconds

StepRunner = Callable[[str, Path, Path, float], None]


class AutoGluonError(RuntimeError):
    """AutoGluon is missing, failed or took far too long."""


def check_environment() -> None:
    if not AG_PYTHON.is_file() or not AG_SCRIPT.is_file():
        raise AutoGluonError(f"The AutoGluon environment is missing. Create it with:\n{SETUP}")


def fit_timeout(time_limit: float) -> float:
    """AutoGluon's own limit is soft. Kill it only if it runs far over."""
    return 2 * time_limit + 600


def run_step(step: str, spec_file: Path, log_file: Path, timeout: float) -> None:
    """Run "fit" or "predict". Its output goes to log_file. -I: ignore local files."""
    python, script = str(AG_PYTHON.resolve()), str(AG_SCRIPT.resolve())
    command = [python, "-I", script, step, "--spec", str(spec_file)]
    with open(log_file, "a", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired:
            raise AutoGluonError(f"AutoGluon {step} took more than {timeout:.0f} seconds") from None
    if result.returncode != 0:
        raise AutoGluonError(
            f"AutoGluon {step} failed (exit code {result.returncode}): {last_lines(log_file)}"
        )


def last_lines(log_file: Path, n: int = 3) -> str:
    lines = log_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return " | ".join(lines[-n:])[-300:]
