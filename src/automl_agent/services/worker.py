"""The background worker (Phase 9). Start it with: uv run automl worker

Every 2 seconds it looks for a queued run and takes ONE (services/runs.claim_next). It
works on that run in a child process, so cancel and the time limit can really stop it:
Process.kill() ends the child and every thread in it (TerminateProcess on Windows).
"spawn" starts the child the same way on Windows, macOS and Linux.

While the child works, the worker writes the run's heartbeat every 5 seconds. A run
whose heartbeat is old AND whose worker is gone is marked as failed (runs.fail_stale).
Whether a worker is gone is checked with its lock file: a living worker holds a lock on
it, and the operating system frees the lock when the process ends. So a worker that was
only asleep (a laptop that wakes up) never loses its runs.
"""

import multiprocessing
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import BinaryIO

from automl_agent.config import Settings
from automl_agent.services import db, runs

POLL_SECONDS = 2.0  # how often an idle worker looks for a queued run
CHECK_SECONDS = 0.5  # how often a working worker checks cancel and the time limit
HEARTBEAT_SECONDS = 5.0
STALE_SECONDS = 60.0  # a heartbeat older than this, and no living worker: the run failed
KILL_WAIT_SECONDS = 10.0
WORKER_ID = re.compile(r"\d+-[0-9a-f]{8}")


# ---------- lock files: is a worker still alive? ----------


def _lock(file: BinaryIO) -> bool:
    """Lock the first byte of the file without waiting. False if another process (or
    another open handle) holds it."""
    file.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(file: BinaryIO) -> None:
    file.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def locks_folder(settings: Settings) -> Path:
    return Path(settings.artifacts_dir) / "workers"


class WorkerLock:
    """Held for the whole life of a worker."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = path.open("a+b")
        if not _lock(self.file):
            self.file.close()
            raise RuntimeError(f"The lock file {path} is already held by another worker.")

    def release(self) -> None:
        if self.file.closed:
            return
        _unlock(self.file)
        self.file.close()
        self.path.unlink(missing_ok=True)


def owner_alive(settings: Settings, worker_id: str | None) -> bool:
    """True while the worker with this ID still runs (it holds its lock file)."""
    if not worker_id or not WORKER_ID.fullmatch(worker_id):
        return False
    path = locks_folder(settings) / f"{worker_id}.lock"
    if not path.is_file():
        return False
    with path.open("a+b") as file:
        if not _lock(file):
            return True  # someone holds it: the worker is alive
        _unlock(file)
    path.unlink(missing_ok=True)  # a lock file left behind by a worker that ended
    return False


# ---------- the worker ----------


class Worker:
    def __init__(
        self,
        settings: Settings,
        *,
        make_client=None,
        run_options: dict | None = None,
        poll_seconds: float = POLL_SECONDS,
        stale_seconds: float = STALE_SECONDS,
    ):
        """make_client: how the child makes its LLM client (tests give a fake one).
        run_options: extra options for run_file, for example fewer models (tests and
        demo mode). The API never sets them."""
        self.settings = settings
        self.make_client = make_client
        self.run_options = run_options or {}
        self.poll_seconds = poll_seconds
        self.stale_seconds = stale_seconds
        self.worker_id = f"{os.getpid()}-{secrets.token_hex(4)}"
        self.lock = WorkerLock(locks_folder(settings) / f"{self.worker_id}.lock")

    def close(self) -> None:
        self.lock.release()

    def run_forever(self, stop: threading.Event | None = None) -> None:
        """Work until Ctrl+C (or until `stop` is set)."""
        stop = stop or threading.Event()
        try:
            while not stop.is_set():
                if self.work_once() is None:
                    stop.wait(self.poll_seconds)
        finally:
            self.close()

    def work_until_idle(self, max_parts: int = 20) -> int:
        """Work on queued runs until none is left. Returns how many parts were worked on."""
        done = 0
        while done < max_parts and self.work_once() is not None:
            done += 1
        return done

    def work_once(self) -> str | None:
        """Mark stale runs, then take one queued run and work on one part of it.
        Returns how that part ended, or None if no run was queued."""
        runs.fail_stale(self.settings, self.alive, self.stale_seconds)
        row = runs.claim_next(self.settings, self.worker_id)
        if row is None:
            return None
        return self.supervise(row)

    def alive(self, worker_id: str | None) -> bool:
        return worker_id == self.worker_id or owner_alive(self.settings, worker_id)

    def supervise(self, row: dict) -> str:
        """Start the child for one part and watch it until it ends or must be stopped."""
        run_id = row["id"]
        context = multiprocessing.get_context("spawn")
        process = context.Process(
            target=runs.work_on,
            args=(self.settings, run_id, self.make_client, self.run_options),
            name=f"automl-run-{run_id[:8]}",
        )
        started = last_beat = time.monotonic()
        seconds_left = row["time_limit_seconds"] - row["worked_seconds"]
        process.start()
        try:
            while True:
                process.join(CHECK_SECONDS)
                if not process.is_alive():
                    break
                now = time.monotonic()
                if now - last_beat >= HEARTBEAT_SECONDS:
                    runs.heartbeat(self.settings, run_id, self.worker_id)
                    last_beat = now
                if db.read_run(self.settings.database_path, run_id)["cancel_requested"]:
                    _kill(process)
                    runs.stop_run(
                        self.settings,
                        run_id,
                        "cancelled",
                        "Cancelled by you. Its process was stopped.",
                    )
                    return "cancelled"
                if now - started >= seconds_left:
                    _kill(process)
                    minutes = row["time_limit_seconds"] / 60
                    runs.stop_run(
                        self.settings,
                        run_id,
                        "failed",
                        f"The run reached its time limit of {minutes:g} minutes, so its "
                        "process was stopped. Try a smaller file or a longer time limit.",
                    )
                    return "time limit"
        except KeyboardInterrupt:
            _kill(process)
            runs.stop_run(
                self.settings, run_id, "failed", "The worker was stopped (Ctrl+C) during this run."
            )
            raise
        finally:
            _kill(process)
            runs.add_worked(self.settings, run_id, time.monotonic() - started)
        status = db.read_run(self.settings.database_path, run_id)["status"]
        if status in runs.WORKING:  # the child ended without saying how
            runs.stop_run(
                self.settings,
                run_id,
                "failed",
                f"The run's process stopped unexpectedly (exit code {process.exitcode}).",
            )
            return "failed"
        return status


def _kill(process) -> None:
    if process.is_alive():
        process.kill()
        process.join(KILL_WAIT_SECONDS)
