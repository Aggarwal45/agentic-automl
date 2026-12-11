"""Check free memory before a dataset, so a big one (Credit Card Fraud) does not crash the
laptop halfway. Rows are never sampled: if memory is too low, that dataset is skipped (the
others go on), the skipped ones are listed at the end, and the user decides.

The need is a rough guess from the CSV size: the data is held several times (loaded,
cleaned, split, folds, each model's copy), plus a fixed part for Python, the libraries and
the models themselves. Only one tool runs at a time, so the guess is for one run.
"""

import ctypes
import os
import sys
from collections.abc import Callable
from pathlib import Path

GB = 1024**3
TIMES_CSV_SIZE = 15  # the data in memory, many times over
BASE_GB = 2.0  # Python, pandas, scikit-learn, AutoGluon and the models

FreeMemory = Callable[[], int]


class MemoryTooLow(RuntimeError):
    """Not enough free memory for the next dataset. The message says what to do."""


def needed_bytes(csv: Path) -> int:
    return int(BASE_GB * GB + TIMES_CSV_SIZE * csv.stat().st_size)


def free_memory_bytes() -> int:
    """Physical memory that is free now (bytes)."""
    if sys.platform == "win32":
        return _windows_free()
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _windows_free() -> int:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Windows did not say how much memory is free")
    return int(status.ullAvailPhys)


def check_memory(name: str, csv: Path, free_memory: FreeMemory = free_memory_bytes) -> str:
    """A line for the log, or MemoryTooLow when the guess does not fit in free memory."""
    free, needed = free_memory(), needed_bytes(csv)
    said = f"{name}: {free / GB:.1f} GB memory free, about {needed / GB:.1f} GB needed"
    if free < needed:
        raise MemoryTooLow(
            f"{said}. {name} is skipped; the other datasets go on. To run it, close other "
            "programs and start the same command again (finished runs are kept). Rows are "
            "not sampled unless you decide so."
        )
    return said
