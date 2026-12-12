"""The Streamlit app (Phase 10). Start it with: uv run automl app

The screens live in src/automl_agent/ui/; this file only starts them.

Phase 11, Streamlit Community Cloud:
- The cloud installs the packages from uv.lock, but its docs do not promise that our own
  package in src/ is installed too. So src/ is added to the import path here. The run's
  child processes get the same path.
- API keys are kept in the app's secrets settings, never in the repository. Root-level
  secrets (GEMINI_API_KEY = "...") are copied into the environment, where config.py reads
  them. A value that is already set is kept. Nothing is printed.
"""

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from automl_agent.ui.main import main  # noqa: E402


def copy_secrets_to_environment() -> None:
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets file: a run on your own computer uses .env
        return
    for name, value in secrets.items():
        if isinstance(value, str | int | float | bool):  # sections are skipped
            os.environ.setdefault(name.upper(), str(value))


copy_secrets_to_environment()
main()
