"""The only place in the project that may open the locked test set.

The test set is used once per run, after the winner is chosen (section 4, rule 1).
The single use is recorded in a file next to the test set, so it is still known
after the program restarts. Only ml/final_test.py calls it, after the winner, its
settings and its threshold are saved.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa

from automl_agent.data.splitter import LOCKED_DIR, SPLIT_FILE, TEST_FILE

OPENED_FILE = f"{LOCKED_DIR}/opened.json"


class TestSetError(RuntimeError):
    """The test set cannot be opened: already used, changed or missing."""

    __test__ = False  # not a pytest test class, despite the name


def open_test_set(run_dir: str | Path) -> pd.DataFrame:
    """Return the test rows of a run. Works once per run; a second call raises.

    1. Check that the file is the one the splitter wrote (SHA-256 in split.json).
    2. Claim the single use: create opened.json in "x" mode. Creating a file that
       already exists fails, even in another process, so only one call can win.
    3. Return the rows.
    """
    run_dir = Path(run_dir)
    test_path, split_path = run_dir / TEST_FILE, run_dir / SPLIT_FILE
    if not test_path.is_file() or not split_path.is_file():
        raise TestSetError(f"The folder {run_dir} has no locked test set.")
    content = test_path.read_bytes()
    expected = json.loads(split_path.read_text(encoding="utf-8"))["test_sha256"]
    if hashlib.sha256(content).hexdigest() != expected:
        raise TestSetError("The test set file was changed after the split. It cannot be used.")

    # pa.BufferReader, not io.BytesIO: pyarrow reads the bytes in its own C++ code. With a
    # Python file object, its background threads call back into Python, and on Linux the
    # process then sometimes crashed at exit ("terminate called without an active
    # exception", exit code -6). Found by the Phase 11 Linux CI.
    test = pd.read_parquet(pa.BufferReader(content))
    record = {"opened_at": datetime.now(UTC).isoformat(timespec="seconds"), "rows": len(test)}
    try:
        with open(run_dir / OPENED_FILE, "x", encoding="utf-8") as file:
            json.dump(record, file)
    except FileExistsError:
        first = json.loads((run_dir / OPENED_FILE).read_text(encoding="utf-8"))["opened_at"]
        raise TestSetError(
            f"The test set of this run was already opened at {first}. "
            "It may be opened only once per run."
        ) from None
    return test
