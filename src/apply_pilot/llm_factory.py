"""Multi-provider LLM factory building a cooldown-aware ResilientModel pool."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

# Ensure browser-use telemetry is disabled before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import ChatAnthropic, ChatBrowserUse, ChatGoogle, ChatOpenAI
from rich.console import Console
from rich.markup import escape

from apply_pilot.config import LLMProvider, Settings
from apply_pilot.llm_resilience import CandidateEntry, ResilientLLMTelemetry, ResilientModel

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


def create_resilient_llm(
    settings: Settings,
    *,
    event_callback: Callable[[str, dict[str, Any]], Any] | None = None,
) -> tuple[ResilientModel, ResilientLLMTelemetry]:
    """Build a cooldown-aware ResilientModel pool from primary + fallback chain/pair."""
    primary_provider = settings.llm_provider
    primary_model_name = settings.llm_model

    primary_chat = create_raw_llm(settings)
    primary_model = primary_chat.pydantic_model()
    extra_settings = primary_chat.model_settings() or None

    candidates: list[CandidateEntry] = [
        CandidateEntry(
            provider=primary_provider,
            model_name=primary_model_name,
            model=primary_model,
            min_request_interval=settings.get_min_request_interval(primary_provider),
            extra_model_settings=extra_settings,
        )
    ]
    seen_pairs: set[tuple[str, str]] = {(primary_provider, primary_model_name)}

    for fb_provider, fb_model_name in settings.parse_fallback_chain():
        pair = (fb_provider, fb_model_name)
        if pair in seen_pairs:
            continue
        fb_key = settings.get_api_key(fb_provider)
        fb_base_ok = (
            fb_provider not in ("openrouter", "groq", "openai_compatible")
            or bool(settings.get_base_url(fb_provider))
        )
        if not fb_key:
            console.print(
                f"[yellow]Warning: Fallback {escape(fb_provider)}/{escape(fb_model_name)} "
                f"skipped because {escape(settings.api_key_env_var(fb_provider))} is missing.[/yellow]"
            )
            continue
        if not fb_base_ok:
            console.print(
                f"[yellow]Warning: Fallback {escape(fb_provider)}/{escape(fb_model_name)} "
                "skipped because LLM_BASE_URL is missing.[/yellow]"
            )
            continue

        def _make_factory(p: LLMProvider, m: str) -> Any:
            def _build() -> Any:
                return create_raw_llm(settings, provider_override=p, model_override=m).pydantic_model()

            return _build

        candidates.append(
            CandidateEntry(
                provider=fb_provider,
                model_name=fb_model_name,
                factory=_make_factory(fb_provider, fb_model_name),
                min_request_interval=settings.get_min_request_interval(fb_provider),
            )
        )
        seen_pairs.add(pair)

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
        fast_failover_wait_sec=settings.llm_fast_failover_wait_sec,
        candidates=candidates,
        extra_model_settings=extra_settings,
        event_callback=event_callback,
    )
    return wrapped, telemetry


def create_llm(settings: Settings) -> ResilientModel:
    """Instantiate the configured, resilience-wrapped LLM pool ready for browser-use Agent."""
    wrapped, _ = create_resilient_llm(settings)
    return wrapped
