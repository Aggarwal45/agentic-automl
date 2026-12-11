from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_secrets_and_data_are_ignored():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in [".env", "/data/", "/artifacts/", "/.venv-autogluon/"]:
        assert pattern in lines, f"{pattern} is missing from .gitignore"


def test_env_example_has_no_real_keys():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.endswith("_API_KEY"):
            assert value == "", f"{name} must be empty in .env.example"
