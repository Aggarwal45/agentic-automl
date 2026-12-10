import pytest

from automl_agent.data.loader import LoadError, load_csv
from tests.conftest import MESSY


def write(tmp_path, content: bytes, name: str = "file.csv"):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def load(path, max_mb: float = 10, max_rows: int = 1000):
    return load_csv(path, max_mb=max_mb, max_rows=max_rows)


def test_messy_file_loads_as_text():
    loaded = load(MESSY)
    assert loaded.separator == ","
    assert loaded.encoding == "utf-8"
    assert loaded.data.shape == (24, 14)
    assert all(str(dtype) == "str" for dtype in loaded.data.dtypes)


@pytest.mark.parametrize("separator", [";", "\t", "|"])
def test_separator_is_detected(tmp_path, separator):
    rows = ["name,with comma", "b", "c"], ["x", "1", "2"]
    lines = [separator.join(f'"{v}"' if "," in v else v for v in row) for row in rows]
    loaded = load(write(tmp_path, "\n".join(lines).encode()))
    assert loaded.separator == separator
    assert list(loaded.data.columns) == ["name,with comma", "b", "c"]


def test_windows_1252_file_is_read(tmp_path):
    loaded = load(write(tmp_path, "city,price\nCafé town,5\n".encode("cp1252")))
    assert loaded.encoding == "cp1252"
    assert loaded.data.loc[0, "city"] == "Café town"


def test_utf8_bom_from_excel_is_removed(tmp_path):
    loaded = load(write(tmp_path, b"\xef\xbb\xbfid,name\n1,a\n"))
    assert loaded.encoding == "utf-8-sig"
    assert list(loaded.data.columns) == ["id", "name"]


def test_leading_zeros_are_kept_when_reading(tmp_path):
    loaded = load(write(tmp_path, b"zip,phone\n00123,0091234567\n02139,0099876543\n"))
    assert loaded.data["zip"].tolist() == ["00123", "02139"]
    assert loaded.data["phone"].tolist() == ["0091234567", "0099876543"]


def test_too_large_file_is_rejected_before_reading(tmp_path):
    path = write(tmp_path, b"a,b\n" + b"1,2\n" * 1000)
    with pytest.raises(LoadError, match="limit is"):
        load(path, max_mb=0.001)


def test_too_many_rows_is_rejected(tmp_path):
    path = write(tmp_path, b"a,b\n" + b"1,2\n" * 11)
    with pytest.raises(LoadError, match="more than 10 rows"):
        load(path, max_rows=10)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"  \n\n", "empty"),
        (b"a,b\n", "no data rows"),
        (b"only\n1\n2\n", "only one column"),
        (b"a,b,a\n1,2,3\n", "duplicate column names: a"),
        (b"a, b,b \n1,2,3\n", "duplicate column names: b"),
        (b"a,b\n1,2\n3,4,5\n", "could not be read"),
    ],
)
def test_bad_files_get_clear_messages(tmp_path, content, message):
    with pytest.raises(LoadError, match=message):
        load(write(tmp_path, content))


def test_missing_file_gives_clear_message(tmp_path):
    with pytest.raises(LoadError, match="not found"):
        load(tmp_path / "nothing.csv")


def test_empty_column_name_gets_a_name(tmp_path):
    loaded = load(write(tmp_path, b",a,b\n0,1,2\n"))
    assert list(loaded.data.columns) == ["unnamed_1", "a", "b"]
    assert any("unnamed_1" in note for note in loaded.notes)


def test_short_rows_are_filled_with_empty_values(tmp_path):
    loaded = load(write(tmp_path, b"a,b,c\n1,2\n"))
    assert loaded.data.loc[0, "c"] == ""
