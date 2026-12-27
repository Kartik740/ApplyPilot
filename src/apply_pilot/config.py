"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["google", "openai", "anthropic", "browser_use"]
BrowserMode = Literal["chromium", "chrome"]

PROVIDER_API_KEY_ENV: dict[LLMProvider, str] = {
    "google": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "browser_use": "BROWSER_USE_API_KEY",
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

    google_api_key: str | None = Field(default=None, repr=False)
    openai_api_key: str | None = Field(default=None, repr=False)
    anthropic_api_key: str | None = Field(default=None, repr=False)
    browser_use_api_key: str | None = Field(default=None, repr=False)

    max_steps: int = Field(default=40, ge=1, le=200)
    enable_judge: bool = False
    headless: bool = False
    browser_mode: BrowserMode = "chromium"

    llm_max_retries: int = Field(default=4, ge=0, le=20)
    llm_retry_base_delay_sec: float = Field(default=3.0, gt=0.0)
    llm_max_retry_wait_sec: float = Field(default=65.0, ge=1.0)
    llm_min_request_interval_sec: float = Field(default=0.0, ge=0.0)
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
        "llm_fallback_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    def get_api_key(self) -> str | None:
        """Return the configured API key for the active `llm_provider`, if any."""
        mapping: dict[LLMProvider, str | None] = {
            "google": self.google_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "browser_use": self.browser_use_api_key,
        }
        return mapping[self.llm_provider]

    def api_key_env_var(self) -> str:
        """Return the environment variable name required for the active provider."""
        return PROVIDER_API_KEY_ENV[self.llm_provider]


def load_settings(**overrides: object) -> Settings:
    """Load runtime settings from `.env` / environment with optional overrides."""
    return Settings(**overrides)
