"""Settings, read from environment variables and the .env file.

Model IDs are not written here: they change often, so they come from .env only.
API keys are SecretStr, so printing the settings shows ********** instead of the key.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "groq", "ollama", "none"]
AppMode = Literal["local", "demo"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # "GEMINI_API_KEY=" counts as not set
        extra="ignore",
    )

    # Which LLM to use. "none" means: always use the built-in default plan.
    llm_provider: Provider = "none"
    llm_fallback: Provider = "none"

    gemini_api_key: SecretStr | None = None
    gemini_model: str | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    groq_model_2: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Optional. Nothing in setup or tests needs Ollama.
    ollama_model: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"

    # Limits that keep us inside the free plans
    llm_requests_per_minute: int = Field(default=8, ge=1)
    llm_max_calls_per_run: int = Field(default=15, ge=0)
    llm_max_input_tokens: int = Field(default=5000, ge=100)
    llm_max_output_tokens: int = Field(default=2000, ge=100)

    run_max_minutes: int = Field(default=20, ge=1)
    max_upload_mb: int = Field(default=200, ge=1)
    max_rows: int = Field(default=500_000, ge=1)
    random_seed: int = 42

    app_mode: AppMode = "local"


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them."""
    return Settings()
