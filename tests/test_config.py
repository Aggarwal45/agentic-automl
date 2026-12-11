"""Settings tests. They never read the real .env file (_env_file=None)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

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


# ---------- Phase 6 ----------

ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"


def example_values() -> dict[str, str]:
    """NAME=value lines of .env.example (the example file only, never .env)."""
    values = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip()
    return values


def test_env_example_lists_every_setting():
    assert set(example_values()) == {name.upper() for name in Settings.model_fields}


def test_env_example_has_empty_keys_and_the_second_groq_model():
    values = example_values()
    assert values["GEMINI_API_KEY"] == "" and values["GROQ_API_KEY"] == ""
    assert "GROQ_MODEL_2" in values


def test_env_example_values_are_valid_settings(monkeypatch):
    for name, value in example_values().items():
        if value:
            monkeypatch.setenv(name, value)
    settings = Settings(_env_file=None)
    assert settings.llm_tokens_per_minute == 7500
    assert settings.llm_cache is False


def test_new_llm_limits_have_safe_defaults():
    settings = Settings(_env_file=None)
    assert settings.llm_tokens_per_minute <= 8000  # Groq free plan
    assert settings.llm_requests_per_minute <= 10  # Groq from 14 December 2026
    assert settings.llm_max_tokens_per_run > 0
    assert settings.llm_cache is False  # the cache is for development only
    assert settings.llm_reasoning_effort == "low"


def test_one_call_must_fit_in_the_tokens_per_minute():
    with pytest.raises(ValueError, match="LLM_TOKENS_PER_MINUTE"):
        Settings(_env_file=None, llm_tokens_per_minute=6000)


def test_the_provider_timeout_is_short_so_the_fallback_starts_soon(monkeypatch):
    assert Settings(_env_file=None).llm_timeout_seconds == 20
    assert example_values()["LLM_TIMEOUT_SECONDS"] == "20"
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")
    assert Settings(_env_file=None).llm_timeout_seconds == 45


def test_the_number_of_llm_rounds_is_a_setting_from_0_to_3(monkeypatch):
    assert Settings(_env_file=None).agent_max_llm_rounds == 3
    assert example_values()["AGENT_MAX_LLM_ROUNDS"] == "3"
    for value in ["0", "1"]:  # Phase 12: versions C and B
        monkeypatch.setenv("AGENT_MAX_LLM_ROUNDS", value)
        assert Settings(_env_file=None).agent_max_llm_rounds == int(value)
    for bad in ["-1", "4"]:
        monkeypatch.setenv("AGENT_MAX_LLM_ROUNDS", bad)
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
