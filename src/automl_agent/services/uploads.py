"""Where an uploaded file is stored. The user's file name is never used as a path.

A name such as "../../config.csv" or "C:\\Windows\\x.csv" could otherwise write
outside the upload folder. So the app stores every upload under its own random
name, and keeps the original name only as text to show to the user.
The API and the Streamlit app (Phases 9 and 10) use these functions.
"""

import re
import secrets
from pathlib import Path, PureWindowsPath

MAX_SHOWN_NAME = 100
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
