"""Multi-provider LLM factory wrapping browser-use 1.0 models with resilience and fallback."""

from __future__ import annotations

import os
from typing import Any

# Ensure browser-use telemetry is disabled before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import ChatAnthropic, ChatBrowserUse, ChatGoogle, ChatOpenAI
from rich.console import Console
from rich.markup import escape

from apply_pilot.config import LLMProvider, Settings
from apply_pilot.llm_resilience import ResilientLLMTelemetry, ResilientModel

console = Console()


def create_raw_llm(
    settings: Settings,
    *,
    provider_override: LLMProvider | None = None,
    model_override: str | None = None,
) -> Any:
    """Instantiate the raw browser-use 1.0 Chat* wrapper for the selected provider."""
    provider: LLMProvider = provider_override if provider_override is not None else settings.llm_provider
    model = model_override if model_override is not None else settings.llm_model

    api_key = settings.get_api_key(provider)
    env_var = settings.api_key_env_var(provider)
    if not api_key:
        raise ValueError(
            f"Missing API key for provider '{provider}'. "
            f"Copy .env.example to .env and set {env_var}."
        )

    if provider == "google":
        return ChatGoogle(model=model, api_key=api_key)
    if provider == "openai":
        return ChatOpenAI(model=model, api_key=api_key)
    if provider == "anthropic":
        return ChatAnthropic(model=model, api_key=api_key)
    if provider == "browser_use":
        return ChatBrowserUse(model=model, api_key=api_key)
    if provider in ("openrouter", "groq", "openai_compatible"):
        base_url = settings.get_base_url(provider)
        if not base_url:
            raise ValueError(
                f"Missing LLM_BASE_URL for provider '{provider}'. "
                "Set LLM_BASE_URL in your .env file (e.g., http://localhost:11434/v1)."
            )
        return ChatOpenAI(model=model, api_key=api_key, base_url=base_url)

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. Supported values: "
        "google, openai, anthropic, browser_use, openrouter, groq, openai_compatible."
    )


def create_resilient_llm(settings: Settings) -> tuple[ResilientModel, ResilientLLMTelemetry]:
    """Instantiate a Pydantic AI Model wrapped with pacing, retries, vision fallback, and cross-provider fallback."""
    primary_provider = settings.llm_provider
    primary_model_name = settings.llm_model

    primary_chat = create_raw_llm(settings)
    primary_model = primary_chat.pydantic_model()
    extra_settings = primary_chat.model_settings() or None

    fb_provider = settings.effective_fallback_provider()
    fb_model_name = settings.llm_fallback_model
    fallback_factory = None
    if (
        fb_provider is not None
        and fb_model_name is not None
        and (fb_provider, fb_model_name) != (primary_provider, primary_model_name)
    ):
        fb_key = settings.get_api_key(fb_provider)
        fb_base_ok = (
            fb_provider not in ("openrouter", "groq", "openai_compatible")
            or bool(settings.get_base_url(fb_provider))
        )
        if not fb_key:
            console.print(
                f"[yellow]Warning: Fallback {escape(fb_provider)} / {escape(fb_model_name)} "
                f"is configured, but {escape(settings.api_key_env_var(fb_provider))} is missing. "
                "Fallback disabled for this run.[/yellow]"
            )
        elif not fb_base_ok:
            console.print(
                f"[yellow]Warning: Fallback {escape(fb_provider)} / {escape(fb_model_name)} "
                "is missing LLM_BASE_URL. Fallback disabled for this run.[/yellow]"
            )
        else:
            def _build_fallback() -> tuple[str, Any]:
                fb_chat = create_raw_llm(
                    settings,
                    provider_override=fb_provider,
                    model_override=fb_model_name,
                )
                return fb_provider, fb_chat.pydantic_model()

            fallback_factory = _build_fallback

    telemetry = ResilientLLMTelemetry(
        active_provider=primary_provider,
        active_model=primary_model_name,
    )
    wrapped = ResilientModel(
        primary_model,
        provider_name=primary_provider,
        telemetry=telemetry,
        max_retries=settings.llm_max_retries,
        base_delay=settings.llm_retry_base_delay_sec,
        max_wait=settings.llm_max_retry_wait_sec,
        min_request_interval=settings.llm_min_request_interval_sec,
        fallback_factory=fallback_factory,
        fallback_provider_name=fb_provider or "",
        extra_model_settings=extra_settings,
    )
    return wrapped, telemetry


def create_llm(settings: Settings) -> ResilientModel:
    """Instantiate the configured, resilience-wrapped LLM ready for browser-use Agent."""
    wrapped, _ = create_resilient_llm(settings)
    return wrapped
