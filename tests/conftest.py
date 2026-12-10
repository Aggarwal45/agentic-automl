from pathlib import Path

import pandas as pd
import pytest

from automl_agent.data.loader import load_csv

DATA = Path(__file__).parent / "data"
MESSY = DATA / "messy.csv"


@pytest.fixture
def messy_raw() -> pd.DataFrame:
    """The messy test file, loaded as text, exactly as the loader returns it."""
    return load_csv(MESSY, max_mb=10, max_rows=1000).data


def text_frame(**columns: list) -> pd.DataFrame:
    """A small table of text values, like the loader produces."""
    return pd.DataFrame(columns, dtype="str")
