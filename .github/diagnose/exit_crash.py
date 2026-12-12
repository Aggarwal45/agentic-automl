"""TEMPORARY diagnosis (Phase 11): why does Python crash at exit on Linux with
"terminate called without an active exception" (exit code -6)?

Run by .github/workflows/diagnose.yml. Delete both files once the cause is fixed.

Every variant runs RUNS times, each in a NEW Python process, and we count the crashes.
"""

import io  # noqa: F401  (used inside the snippets)
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUNS = int(os.environ.get("RUNS", "10"))


def make_run(folder: Path) -> Path:
    """The same locked test set as tests/test_evaluator.py makes."""
    import numpy as np
    import pandas as pd

    from automl_agent.data.splitter import save_split
    from automl_agent.schemas import SplitConfig

    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "x": rng.normal(size=100),
            "city": pd.Series(rng.choice(["Pune", "Delhi"], size=100), dtype="str"),
            "y": rng.permutation([0] * 70 + [1] * 30),
        }
    )
    cfg = SplitConfig(target="y", problem_type="binary", split="stratified", seed=3)
    save_split(folder, data, cfg)
    return folder


def snippet_for(code: str, number: int) -> list[str]:
    if code == "OPEN":
        run = Path(tempfile.mkdtemp(dir=WORK)) / "run"  # a new folder every time
        shutil.copytree(TEMPLATE, run)
        code = (
            "import sys; from automl_agent.ml.evaluator import open_test_set; "
            f"open_test_set({str(run)!r})"
        )
    return [sys.executable, "-c", code]


def crashes(code: str, env: dict | None = None) -> tuple[int, str]:
    found, note = 0, ""
    for number in range(RUNS):
        done = subprocess.run(snippet_for(code, number), capture_output=True, text=True, env=env)
        if done.returncode != 0:
            found += 1
            note = f"code {done.returncode}: {done.stderr.strip()[-160:]}"
    return found, note


def versions() -> None:
    import joblib
    import numpy
    import pandas
    import psutil
    import pyarrow
    import sklearn

    print("python", sys.version.split()[0], platform.platform(), platform.libc_ver())
    for module in (pyarrow, pandas, numpy, sklearn, joblib, psutil):
        print(f"  {module.__name__} {module.__version__}")
    print("  cpu count", os.cpu_count())


def table() -> None:
    print(f"\n=== crashes out of {RUNS} fresh processes ===")
    for title, code in VARIANTS.items():
        found, note = crashes(code)
        print(f"{found:>3}/{RUNS}  {title}  {note}")
    print("\n=== the original with environment changes ===")
    for name, value in [
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("ARROW_IO_THREADS", "1"),
        ("OMP_NUM_THREADS+ARROW_IO_THREADS", "1"),
    ]:
        env = dict(os.environ)
        for key in name.split("+"):
            env[key] = value
        found, note = crashes("OPEN", env)
        print(f"{found:>3}/{RUNS}  {name}={value}  {note}")


def backtrace() -> None:
    """gdb stops at the abort and prints every thread's stack."""
    run = WORK / "gdb_run"
    shutil.copytree(TEMPLATE, run)
    code = f"from automl_agent.ml.evaluator import open_test_set; open_test_set({str(run)!r})"
    if not shutil.which("gdb"):
        print("gdb is not installed")
        return
    for attempt in range(RUNS):
        shutil.rmtree(run)
        shutil.copytree(TEMPLATE, run)
        done = subprocess.run(
            [
                "gdb",
                "-batch",
                "-ex",
                "set pagination off",
                "-ex",
                "run",
                "-ex",
                "info threads",
                "-ex",
                "thread apply all bt 25",
                "--args",
                sys.executable,
                "-c",
                code,
            ],
            capture_output=True,
            text=True,
        )
        if "SIGABRT" in done.stdout:
            print(f"\n=== gdb backtrace (attempt {attempt + 1}) ===")
            print(done.stdout[-12000:])
            return
    print(f"\n=== gdb: no abort seen in {RUNS} attempts ===")


def children() -> None:
    """The worker's child processes (spawn), as in the demo and Docker."""
    import multiprocessing

    from automl_agent.agent.llm_client import LLMClient
    from automl_agent.config import Settings
    from automl_agent.schemas import PipelinePlan
    from automl_agent.services import runs
    from automl_agent.services.uploads import save_upload
    from automl_agent.ui.samples import SAMPLES

    print("\n=== worker child processes (spawn), exit codes ===")
    folder = WORK / "worker"
    settings = Settings(
        _env_file=None,
        database_path=folder / "automl.db",
        artifacts_dir=folder / "artifacts",
        llm_provider="none",
        llm_fallback="none",
    )
    plan = PipelinePlan(models=["linear", "lightgbm"], rationale="diagnosis")
    context = multiprocessing.get_context("spawn")
    for key in SAMPLES:
        sample = SAMPLES[key]
        path = save_upload(runs.uploads_folder(settings), sample.file_name, sample.file(), 10)
        run = runs.create_run(settings, path, sample.file_name, sample.goal, auto_confirm=True)
        runs.claim_next(settings, "1-00000001")
        child = context.Process(
            target=runs.work_on, args=(settings, run.id, offline, {"plan": plan, "n_trials": 2})
        )
        child.start()
        child.join(600)
        status = runs.get_run(settings, run.id).status
        print(f"  {key}: exit code {child.exitcode}, run status {status}")
    _ = LLMClient  # imported for offline()


def offline(settings, *, run_id, seed, use_cache):
    from automl_agent.agent.llm_client import LLMClient

    return LLMClient([], run_id=run_id)


if __name__ == "__main__":  # not in the spawned children, which import this file
    WORK = Path(tempfile.mkdtemp(prefix="exit_crash_"))
    TEMPLATE = make_run(WORK / "template")
    PARQUET = next(TEMPLATE.rglob("*.parquet"))  # the locked test file (diagnosis only)
    READ_BYTES = f"b = open({str(PARQUET)!r}, 'rb').read(); import pandas as pd, io; "

    VARIANTS = {
        "original: open_test_set (the failing test)": "OPEN",
        "import automl_agent.ml.evaluator only (no read)": "import automl_agent.ml.evaluator",
        "pandas read_parquet(BytesIO)": READ_BYTES + "pd.read_parquet(io.BytesIO(b))",
        "pandas read_parquet(path)": f"import pandas as pd; pd.read_parquet({str(PARQUET)!r})",
        "pyarrow read_table(BufferReader)": (
            f"b = open({str(PARQUET)!r}, 'rb').read(); "
            "import pyarrow as pa, pyarrow.parquet as pq; "
            "pq.read_table(pa.BufferReader(b)).to_pandas()"
        ),
        "read_parquet(BytesIO, use_threads=False)": READ_BYTES
        + "pd.read_parquet(io.BytesIO(b), use_threads=False)",
        "read_parquet(BytesIO, pre_buffer=False)": READ_BYTES
        + "pd.read_parquet(io.BytesIO(b), pre_buffer=False)",
    }
    MODULES = [
        "numpy",
        "scipy",
        "sklearn",
        "joblib",
        "threadpoolctl",
        "psutil",
        "pyarrow",
        "pandas",
        "pydantic",
        "rich",
        "cloudpickle",
        "narwhals",
    ]
    for name in MODULES:
        VARIANTS[f"import {name}, then read_parquet(BytesIO)"] = (
            f"import {name}; " + READ_BYTES + "pd.read_parquet(io.BytesIO(b))"
        )
        VARIANTS[f"import {name} only"] = f"import {name}"
    versions()
    table()
    backtrace()
    children()
    print(json.dumps({"work": str(WORK)}))
