"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal[
    "google",
    "openai",
    "anthropic",
    "browser_use",
    "openrouter",
    "groq",
    "openai_compatible",
]
BrowserMode = Literal["chromium", "chrome"]

PROVIDER_API_KEY_ENV: dict[LLMProvider, str] = {
    "google": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "browser_use": "BROWSER_USE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
}

PROVIDER_DEFAULT_BASE_URL: dict[LLMProvider, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
}


class Settings(BaseSettings):
    """Typed runtime settings for ApplyPilot loaded from `.env` and OS environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    anonymized_telemetry: bool = False

    llm_provider: LLMProvider = "google"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_base_url: str | None = None

    google_api_key: str | None = Field(default=None, repr=False)
    openai_api_key: str | None = Field(default=None, repr=False)
    anthropic_api_key: str | None = Field(default=None, repr=False)
    browser_use_api_key: str | None = Field(default=None, repr=False)
    openrouter_api_key: SecretStr | None = Field(default=None, repr=False)
    groq_api_key: SecretStr | None = Field(default=None, repr=False)
    openai_compatible_api_key: SecretStr | None = Field(default=None, repr=False)

    max_steps: int = Field(default=40, ge=1, le=200)
    enable_judge: bool = False
    headless: bool = False
    browser_mode: BrowserMode = "chromium"

    llm_max_retries: int = Field(default=4, ge=0, le=20)
    llm_retry_base_delay_sec: float = Field(default=3.0, gt=0.0)
    llm_max_retry_wait_sec: float = Field(default=65.0, ge=1.0)
    llm_min_request_interval_sec: float = Field(default=0.0, ge=0.0)
    llm_fallback_provider: LLMProvider | None = None
    llm_fallback_model: str | None = None

    browser_profile_dir: Path = Path("./data/browser_profile")
    profile_path: Path = Path("./data/profile.json")
    qa_bank_path: Path = Path("./data/qa_bank.json")
    tracker_db_path: Path = Path("./data/applications.db")

    @field_validator(
        "google_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "browser_use_api_key",
        "openrouter_api_key",
        "groq_api_key",
        "openai_compatible_api_key",
        "llm_base_url",
        "llm_fallback_provider",
        "llm_fallback_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    def get_api_key(self, provider: LLMProvider | None = None) -> str | None:
        """Return the configured plain API key for `provider` (defaults to `llm_provider`)."""
        target = provider if provider is not None else self.llm_provider
        raw: str | SecretStr | None
        if target == "google":
            raw = self.google_api_key
        elif target == "openai":
            raw = self.openai_api_key
        elif target == "anthropic":
            raw = self.anthropic_api_key
        elif target == "browser_use":
            raw = self.browser_use_api_key
        elif target == "openrouter":
            raw = self.openrouter_api_key
        elif target == "groq":
            raw = self.groq_api_key
        elif target == "openai_compatible":
            raw = self.openai_compatible_api_key
        else:
            raw = None

        if isinstance(raw, SecretStr):
            val = raw.get_secret_value().strip()
            return val or None
        if isinstance(raw, str):
            val = raw.strip()
            return val or None
        return None

    def api_key_env_var(self, provider: LLMProvider | None = None) -> str:
        """Return the environment variable name required for `provider`."""
        target = provider if provider is not None else self.llm_provider
        return PROVIDER_API_KEY_ENV[target]

    def get_base_url(self, provider: LLMProvider | None = None) -> str | None:
        """Return the resolved API base URL for OpenAI-compatible providers, if applicable."""
        target = provider if provider is not None else self.llm_provider
        if target == "openai_compatible":
            return self.llm_base_url.strip() if self.llm_base_url else None
        if target in PROVIDER_DEFAULT_BASE_URL:
            if target == self.llm_provider and self.llm_base_url:
                return self.llm_base_url.strip()
            return PROVIDER_DEFAULT_BASE_URL[target]
        return None

    def effective_fallback_provider(self) -> LLMProvider | None:
        """Return the fallback provider when `llm_fallback_model` is configured."""
        if not self.llm_fallback_model:
            return None
        return self.llm_fallback_provider or self.llm_provider


def load_settings(**overrides: object) -> Settings:
    """Load runtime settings from `.env` / environment with optional overrides."""
    return Settings(**overrides)
