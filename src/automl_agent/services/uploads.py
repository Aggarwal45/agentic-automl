"""Where an uploaded file is stored. The user's file name is never used as a path.

A name such as "../../config.csv" or "C:\\Windows\\x.csv" could otherwise write
outside the upload folder. So the app stores every upload under its own random
name, and keeps the original name only as text to show to the user.
The API and the Streamlit app (Phases 9 and 10) use these functions.

save_upload accepts CSV files only, and checks the size while the bytes are copied:
it stops at the limit and never keeps a part of a file that is too large.
"""

import codecs
import re
import secrets
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

MAX_SHOWN_NAME = 100
CHUNK_BYTES = 1024 * 1024
UTF16_MARKS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


class NotCsv(ValueError):
    """The upload is not a CSV file."""


class TooLarge(ValueError):
    """The upload is bigger than MAX_UPLOAD_MB."""


UNSAFE_NAME_CHARACTERS = re.compile(r"[\x00-\x1f\x7f<>:\"|?*]")


def upload_path(folder: str | Path, original_name: str) -> Path:
    """A new path inside `folder` with a random name. The original name is ignored."""
    folder = Path(folder).resolve()
    path = folder / f"{secrets.token_hex(8)}.csv"
    if path.parent != folder:  # cannot happen with a hex name; a second safety net
        raise ValueError("The upload path is outside the upload folder.")
    return path


def shown_name(original_name: str) -> str:
    """The original file name, for display only: no folders, no control characters."""
    name = PureWindowsPath(original_name).name  # removes both / and \ folder parts
    name = UNSAFE_NAME_CHARACTERS.sub("_", name).strip(" .")
    return name[:MAX_SHOWN_NAME] or "upload.csv"


def save_upload(folder: str | Path, original_name: str, source: BinaryIO, max_mb: float) -> Path:
    """Copy an uploaded CSV file to a new random name in `folder` and return the path.

    Raises NotCsv for another kind of file and TooLarge as soon as the copy passes the
    limit. In both cases nothing is left in the folder.
    """
    name = PureWindowsPath(original_name).name.strip(" .")
    if not name.casefold().endswith(".csv"):
        raise NotCsv("Only CSV files are accepted: the file name must end with .csv.")
    max_bytes = int(max_mb * 1024 * 1024)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = upload_path(folder, original_name)
    try:
        _copy(source, path, max_bytes, max_mb)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _copy(source: BinaryIO, path: Path, max_bytes: int, max_mb: float) -> None:
    size = 0
    with path.open("xb") as out:  # "x": never overwrite a file
        while chunk := source.read(CHUNK_BYTES):
            if size == 0:
                check_csv_start(chunk)
            size += len(chunk)
            if size > max_bytes:
                raise TooLarge(f"The file is larger than the limit of {max_mb:g} MB.")
            out.write(chunk)
    if size == 0:
        raise NotCsv("The file is empty.")


def check_csv_start(chunk: bytes) -> None:
    """A text file has no NUL bytes (except UTF-16 text, which starts with a BOM mark).
    Excel files, ZIP files, pictures and saved models all have them."""
    if b"\x00" in chunk and not chunk.startswith(UTF16_MARKS):
        raise NotCsv(
            "This is not a CSV text file (it looks like a binary file, for example an "
            "Excel or ZIP file). Save it as CSV and upload it again."
        )
