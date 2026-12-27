"""LLM provider factory wrapping browser-use 1.0 models with Phase 5 resilience."""

from __future__ import annotations

import os
from typing import Any

# Ensure browser-use telemetry is disabled before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import ChatAnthropic, ChatBrowserUse, ChatGoogle, ChatOpenAI

from apply_pilot.config import Settings
from apply_pilot.llm_resilience import ResilientLLMTelemetry, ResilientModel


def create_raw_llm(settings: Settings, *, model_override: str | None = None) -> Any:
    """Instantiate the raw browser-use 1.0 Chat* wrapper for the active provider."""
    api_key = settings.get_api_key()
    env_var = settings.api_key_env_var()
    if not api_key:
        raise ValueError(
            f"Missing API key for LLM_PROVIDER='{settings.llm_provider}'. "
            f"Copy .env.example to .env and set {env_var}."
        )

    provider = settings.llm_provider
    model = model_override if model_override is not None else settings.llm_model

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


def create_resilient_llm(settings: Settings) -> tuple[ResilientModel, ResilientLLMTelemetry]:
    """Instantiate a Pydantic AI Model wrapped with pacing, retries, backoff, and optional fallback."""
    primary_chat = create_raw_llm(settings)
    primary_model = primary_chat.pydantic_model()
    extra_settings = primary_chat.model_settings() or None

    fallback_name = settings.llm_fallback_model
    fallback_factory = None
    if fallback_name and fallback_name != settings.llm_model:
        def _build_fallback() -> Any:
            return create_raw_llm(settings, model_override=fallback_name).pydantic_model()

        fallback_factory = _build_fallback

    telemetry = ResilientLLMTelemetry(active_model=settings.llm_model)
    wrapped = ResilientModel(
        primary_model,
        telemetry=telemetry,
        max_retries=settings.llm_max_retries,
        base_delay=settings.llm_retry_base_delay_sec,
        max_wait=settings.llm_max_retry_wait_sec,
        min_request_interval=settings.llm_min_request_interval_sec,
        fallback_factory=fallback_factory,
        extra_model_settings=extra_settings,
    )
    return wrapped, telemetry


def create_llm(settings: Settings) -> ResilientModel:
    """Instantiate the configured, resilience-wrapped LLM ready for browser-use Agent."""
    wrapped, _ = create_resilient_llm(settings)
    return wrapped
