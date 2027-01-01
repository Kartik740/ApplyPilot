"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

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

PROVIDER_DEFAULT_PACE_SEC: dict[LLMProvider, float] = {
    "google": 4.2,
    "groq": 6.5,
    "openrouter": 3.2,
}

VALID_LLM_PROVIDERS: frozenset[str] = frozenset(get_args(LLMProvider))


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

    llm_max_retries: int = Field(default=2, ge=0, le=20)
    llm_retry_base_delay_sec: float = Field(default=3.0, gt=0.0)
    llm_max_retry_wait_sec: float = Field(default=65.0, ge=1.0)
    llm_min_request_interval_sec: float = Field(default=0.0, ge=0.0)
    llm_auto_pace: bool = True
    llm_fast_failover_wait_sec: float = Field(default=15.0, ge=0.0)
    llm_fallback_chain: str | None = None
    llm_fallback_provider: LLMProvider | None = None
    llm_fallback_model: str | None = None
    agent_max_context_chars: int = Field(default=48000, ge=0)

    browser_profile_dir: Path = Path("./data/browser_profile")
    session_state_path: Path = Path("./data/browser_sessions/cookies.json")
    session_cookie_ttl_hours: float = Field(default=24.0, gt=0.0)
    session_idle_prune_days: int = Field(default=30, gt=0)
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
        "llm_fallback_chain",
        "llm_fallback_provider",
        "llm_fallback_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("agent_max_context_chars")
    @classmethod
    def _validate_max_context_chars(cls, value: int) -> int:
        if value != 0 and value < 8000:
            raise ValueError("AGENT_MAX_CONTEXT_CHARS must be 0 (disabled) or >= 8000.")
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

    def parse_fallback_chain(self) -> list[tuple[LLMProvider, str]]:
        """Parse `LLM_FALLBACK_CHAIN` (`provider|model,...`), falling back to single-pair settings."""
        if self.llm_fallback_chain:
            entries: list[tuple[LLMProvider, str]] = []
            for raw_item in self.llm_fallback_chain.split(","):
                item = raw_item.strip()
                if not item:
                    continue
                if "|" not in item:
                    raise ValueError(
                        f"Invalid LLM_FALLBACK_CHAIN entry {item!r}: expected 'provider|model'."
                    )
                raw_provider, raw_model = item.split("|", 1)
                provider = raw_provider.strip().lower()
                model = raw_model.strip()
                if provider not in VALID_LLM_PROVIDERS:
                    allowed = ", ".join(sorted(VALID_LLM_PROVIDERS))
                    raise ValueError(
                        f"Unknown provider {raw_provider!r} in LLM_FALLBACK_CHAIN. Allowed: {allowed}"
                    )
                if not model:
                    raise ValueError(
                        f"Empty model name in LLM_FALLBACK_CHAIN entry {item!r}."
                    )
                entries.append((provider, model))  # type: ignore[arg-type]
            return entries

        fb_provider = self.effective_fallback_provider()
        if fb_provider and self.llm_fallback_model:
            return [(fb_provider, self.llm_fallback_model.strip())]
        return []

    def get_min_request_interval(self, provider: LLMProvider | None = None) -> float:
        """Return effective pacing interval (seconds) for `provider`."""
        if self.llm_min_request_interval_sec > 0:
            return self.llm_min_request_interval_sec
        if self.llm_auto_pace:
            target = provider if provider is not None else self.llm_provider
            return PROVIDER_DEFAULT_PACE_SEC.get(target, 0.0)
        return 0.0


def load_settings(**overrides: object) -> Settings:
    """Load runtime settings from `.env` / environment with optional overrides."""
    return Settings(**overrides)
