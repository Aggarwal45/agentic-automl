"""TEMPORARY check (Phase 11): is the Linux crash at exit fixed?

The first diagnosis found: pd.read_parquet(io.BytesIO(...)) sometimes made Python crash at
exit ("terminate called without an active exception", code -6, about 1 run in 20). The fix
reads with pa.BufferReader. This compares old and new, each in RUNS fresh processes, and
checks the worker's child processes. Delete this file and .github/workflows/diagnose.yml
once the result is clear.
"""

import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUNS = int(os.environ.get("RUNS", "60"))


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


def count_crashes(make_command) -> tuple[int, str]:
    found, note = 0, ""
    for number in range(RUNS):
        done = subprocess.run(make_command(number), capture_output=True, text=True)
        if done.returncode != 0:
            found += 1
            note = f"code {done.returncode}: {done.stderr.strip()[-120:]}"
    return found, note


def offline(settings, *, run_id, seed, use_cache):
    from automl_agent.agent.llm_client import LLMClient

    return LLMClient([], run_id=run_id)


def children(work: Path) -> None:
    """The worker's child processes (spawn), as in the demo and in Docker."""
    from automl_agent.config import Settings
    from automl_agent.schemas import PipelinePlan
    from automl_agent.services import runs
    from automl_agent.services.uploads import save_upload
    from automl_agent.ui.samples import SAMPLES

    print("\n=== worker child processes (spawn), exit codes ===")
    settings = Settings(
        _env_file=None,
        database_path=work / "worker" / "automl.db",
        artifacts_dir=work / "worker",
        llm_provider="none",
        llm_fallback="none",
    )
    plan = PipelinePlan(models=["linear", "lightgbm"], rationale="check")
    context = multiprocessing.get_context("spawn")
    for round_number in range(3):
        for key, sample in SAMPLES.items():
            path = save_upload(runs.uploads_folder(settings), sample.file_name, sample.file(), 10)
            run = runs.create_run(settings, path, sample.file_name, sample.goal, auto_confirm=True)
            runs.claim_next(settings, "1-00000001")
            child = context.Process(
                target=runs.work_on,
                args=(settings, run.id, offline, {"plan": plan, "n_trials": 2}),
            )
            child.start()
            child.join(600)
            status = runs.get_run(settings, run.id).status
            print(f"  round {round_number + 1}, {key}: exit code {child.exitcode}, {status}")


def main() -> None:
    import pandas
    import pyarrow

    print("python", sys.version.split()[0], platform.platform())
    print(f"  pyarrow {pyarrow.__version__}, pandas {pandas.__version__}, cpu {os.cpu_count()}")
    work = Path(tempfile.mkdtemp(prefix="exit_crash_"))
    template = make_run(work / "template")
    parquet = next(template.rglob("*.parquet"))
    read = f"b = open({str(parquet)!r}, 'rb').read(); import io, pandas as pd, pyarrow as pa; "

    def python(code: str):
        return lambda number: [sys.executable, "-c", code]

    def open_fresh(number: int) -> list[str]:
        run = Path(tempfile.mkdtemp(dir=work)) / "run"
        shutil.copytree(template, run)
        code = f"from automl_agent.ml.evaluator import open_test_set; open_test_set({str(run)!r})"
        return [sys.executable, "-c", code]

    checks = {
        "OLD  pd.read_parquet(io.BytesIO(b))": python(read + "pd.read_parquet(io.BytesIO(b))"),
        "NEW  pd.read_parquet(pa.BufferReader(b))": python(
            read + "pd.read_parquet(pa.BufferReader(b))"
        ),
        "NEW  open_test_set (the fixed code)": open_fresh,
    }
    print(f"\n=== crashes out of {RUNS} fresh processes ===")
    for title, make_command in checks.items():
        found, note = count_crashes(make_command)
        print(f"{found:>3}/{RUNS}  {title}  {note}", flush=True)
    children(work)


if __name__ == "__main__":  # not in the spawned children, which import this file
    main()
