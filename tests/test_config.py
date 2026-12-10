"""Settings tests. They never read the real .env file (_env_file=None)."""

import pytest

from automl_agent.config import Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Remove any real settings from this computer's environment during tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_defaults_work_without_env_file():
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "none"
    assert settings.random_seed == 42
    assert settings.app_mode == "local"
    assert settings.gemini_api_key is None


def test_model_ids_are_not_hardcoded():
    settings = Settings(_env_file=None)
    assert settings.gemini_model is None
    assert settings.groq_model is None
    assert settings.groq_model_2 is None
    assert settings.ollama_model is None


def test_empty_key_counts_as_not_set(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    assert Settings(_env_file=None).groq_api_key is None


def test_api_key_is_never_printed():
    fake_key = "fake-key-123456"
    settings = Settings(_env_file=None, gemini_api_key=fake_key)
    assert fake_key not in repr(settings)
    assert fake_key not in str(settings)
    assert fake_key not in settings.model_dump_json()
    assert settings.gemini_api_key.get_secret_value() == fake_key


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, llm_provider="paid-service")
