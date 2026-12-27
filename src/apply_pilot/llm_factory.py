"""LLM provider factory wrapping browser-use 1.0 built-in chat models."""

from __future__ import annotations

import os
from typing import Any

# Ensure browser-use telemetry is disabled before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import ChatAnthropic, ChatBrowserUse, ChatGoogle, ChatOpenAI

from apply_pilot.config import Settings


def create_llm(settings: Settings) -> Any:
    """Instantiate the configured browser-use 1.0 LLM wrapper.

    Raises:
        ValueError: If the active provider is unsupported or its API key is missing.
    """
    api_key = settings.get_api_key()
    env_var = settings.api_key_env_var()
    if not api_key:
        raise ValueError(
            f"Missing API key for LLM_PROVIDER='{settings.llm_provider}'. "
            f"Copy .env.example to .env and set {env_var}."
        )

    provider = settings.llm_provider
    model = settings.llm_model

    if provider == "google":
        return ChatGoogle(model=model, api_key=api_key)
    if provider == "openai":
        return ChatOpenAI(model=model, api_key=api_key)
    if provider == "anthropic":
        return ChatAnthropic(model=model, api_key=api_key)
    if provider == "browser_use":
        return ChatBrowserUse(model=model, api_key=api_key)

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. "
        "Supported values: google, openai, anthropic, browser_use."
    )
