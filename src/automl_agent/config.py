"""Settings, read from environment variables and the .env file.

Model IDs are not written here: they change often, so they come from .env only.
API keys are SecretStr, so printing the settings shows ********** instead of the key.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "groq", "ollama", "none"]
AppMode = Literal["local", "demo"]
ReasoningEffort = Literal["off", "minimal", "low", "medium", "high"]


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
    llm_tokens_per_minute: int = Field(default=7500, ge=200)
    llm_max_tokens_per_run: int = Field(default=60_000, ge=0)
    llm_max_wait_seconds: float = Field(default=60, ge=0)  # longer 429 waits: use the fallback
    # Seconds to wait for one answer. Short, so the fallback starts soon if a provider hangs.
    llm_timeout_seconds: float = Field(default=20, gt=0)
    # Sent to reasoning models so their thinking fits in the output limit. "off": not sent.
    llm_reasoning_effort: ReasoningEffort = "low"
    # Saved answers, for development only. Never used by the benchmark or check-llm.
    llm_cache: bool = False
    llm_cache_dir: Path = Path("artifacts/llm_cache")
    # SQLite file with the llm_calls, rounds, runs and events tables
    database_path: Path = Path("artifacts/automl.db")
    # Phase 9: the API and the worker keep run folders and uploads here
    artifacts_dir: Path = Path("artifacts")

    # Phase 7: LLM review rounds after the default plan (round 0). 0 = default plan only.
    agent_max_llm_rounds: int = Field(default=3, ge=0, le=3)
    run_max_minutes: int = Field(default=20, ge=1)
    max_upload_mb: int = Field(default=200, ge=1)
    max_rows: int = Field(default=500_000, ge=1)
    random_seed: int = 42

    # Phase 10: the Streamlit app calls this API in local mode (services/runs.py in demo mode)
    app_mode: AppMode = "local"
    api_url: str = "http://127.0.0.1:8000"

    @model_validator(mode="after")
    def check_token_limits(self) -> "Settings":
        """One call (input plus output) must fit in the tokens allowed per minute."""
        if self.llm_max_input_tokens + self.llm_max_output_tokens > self.llm_tokens_per_minute:
            raise ValueError(
                "LLM_MAX_INPUT_TOKENS + LLM_MAX_OUTPUT_TOKENS must not be more than "
                "LLM_TOKENS_PER_MINUTE, or one call could never be sent"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them."""
    return Settings()
