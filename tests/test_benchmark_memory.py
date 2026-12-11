"""Phase 5: free memory is checked before each dataset; rows are never sampled."""

import pytest

from automl_agent.benchmark.memory import (
    BASE_GB,
    GB,
    TIMES_CSV_SIZE,
    MemoryTooLow,
    check_memory,
    free_memory_bytes,
    needed_bytes,
)


def test_the_need_grows_with_the_csv_size(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_bytes(b"x" * 1000)
    assert needed_bytes(csv) == int(BASE_GB * GB) + TIMES_CSV_SIZE * 1000


def test_enough_memory_gives_a_log_line(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n")
    line = check_memory("cards", csv, free_memory=lambda: 8 * GB)
    assert line.startswith("cards: 8.0 GB memory free, about 2.0 GB needed")


def test_too_little_memory_stops_and_says_what_to_do(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n")
    with pytest.raises(MemoryTooLow) as caught:
        check_memory("cards", csv, free_memory=lambda: 1 * GB)
    message = str(caught.value)
    assert "1.0 GB memory free" in message and "stopped before cards" in message
    assert "not sampled" in message


def test_free_memory_is_read_from_the_computer():
    assert free_memory_bytes() > 0
