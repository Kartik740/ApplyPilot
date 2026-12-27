"""Rate-limit pacing, retry/backoff with server retryDelay parsing, and fallback model wrapper."""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from rich.console import Console
from rich.markup import escape

console = Console()

_PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

_PERMANENT_CLASS_NAMES = frozenset(
    {
        "ModelNotFoundError",
        "InvalidArgument",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "BadRequestError",
        "UnprocessableEntityError",
    }
)
_RETRYABLE_CLASS_NAMES = frozenset(
    {
        "RateLimitError",
        "ModelRateLimitError",
        "ResourceExhausted",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailable",
        "TimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "ConnectError",
        "RemoteProtocolError",
    }
)

_PERMANENT_TEXT_PATTERNS = (
    "status_code: 400",
    "status_code: 401",
    "status_code: 403",
    "status_code: 404",
    "invalid_argument",
    "invalid api key",
    "api_key_invalid",
    "api key not valid",
    "permission_denied",
    "unauthenticated",
    "authentication",
    "not_found",
    "model not found",
)
_RATE_LIMIT_TEXT_PATTERNS = (
    "429",
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "too many requests",
    "quota",
)
_RETRYABLE_TEXT_PATTERNS = (
    *_RATE_LIMIT_TEXT_PATTERNS,
    "status_code: 500",
    "status_code: 502",
    "status_code: 503",
    "status_code: 504",
    "status_code: 408",
    "overloaded",
    "service unavailable",
    "temporarily unavailable",
    "internal server error",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection error",
)

_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(
    r"['\"]?retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s?['\"]?",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(
    r"retry[-_\s]after['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s?['\"]?",
    re.IGNORECASE,
)


@dataclass
class ResilientLLMTelemetry:
    """Mutable retry/pacing/fallback metrics captured across a single agent run."""

    retry_count: int = 0
    rate_limit_wait_seconds: float = 0.0
    fallback_triggered: bool = False
    active_model: str = ""


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    return " ".join(parts).lower()


def _class_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True when the error represents a rate-limit / quota exhaustion condition."""
    status = _extract_status_code(exc)
    if status == 429:
        return True
    names = _class_names(exc)
    if names & {"RateLimitError", "ModelRateLimitError", "ResourceExhausted"}:
        return True
    text = _error_text(exc)
    return any(token in text for token in _RATE_LIMIT_TEXT_PATTERNS)


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Return True for transient rate-limit, server, or network errors; False for permanent client/auth errors."""
    status = _extract_status_code(exc)
    if status in _PERMANENT_STATUS_CODES:
        return False
    if status in _RETRYABLE_STATUS_CODES:
        return True

    names = _class_names(exc)
    if names & _PERMANENT_CLASS_NAMES:
        return False
    if names & _RETRYABLE_CLASS_NAMES:
        return True

    text = _error_text(exc)
    if any(token in text for token in _PERMANENT_TEXT_PATTERNS):
        return False
    if any(token in text for token in _RETRYABLE_TEXT_PATTERNS):
        return True

    return False


def extract_retry_delay_seconds(exc: BaseException) -> float | None:
    """Parse server-provided retry delay hints (Gemini prose, retryDelay, Retry-After)."""
    direct_retry_after = getattr(exc, "retry_after", None)
    if isinstance(direct_retry_after, (int, float)) and direct_retry_after > 0:
        return float(direct_retry_after)

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None and hasattr(headers, "get"):
        raw_header = headers.get("retry-after") or headers.get("Retry-After")
        if raw_header is not None:
            try:
                parsed = float(str(raw_header).strip())
                if parsed > 0:
                    return parsed
            except ValueError:
                pass

    text = _error_text(exc)
    for pattern in (_RETRY_IN_RE, _RETRY_DELAY_RE, _RETRY_AFTER_RE):
        match = pattern.search(text)
        if match:
            try:
                val = float(match.group(1))
                if val > 0:
                    return val
            except ValueError:
                continue
    return None


def compute_backoff_delay(
    attempt: int,
    base_delay: float,
    max_wait: float,
    server_hint: float | None = None,
    *,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute retry wait time combining exponential backoff and any server-supplied hint."""
    jitter = max(0.0, jitter_fn(0.1, 0.5))
    exp_delay = base_delay * (2 ** max(0, attempt)) + jitter
    hint_delay = (server_hint + jitter) if server_hint is not None else 0.0
    return min(max_wait, max(hint_delay, exp_delay))


class ResilientModel(WrapperModel):
    """Pydantic AI WrapperModel adding RPM pacing, retry/backoff, and rate-limit fallback."""

    def __init__(
        self,
        wrapped: Model,
        *,
        telemetry: ResilientLLMTelemetry | None = None,
        max_retries: int = 4,
        base_delay: float = 3.0,
        max_wait: float = 65.0,
        min_request_interval: float = 0.0,
        fallback_factory: Callable[[], Model] | None = None,
        extra_model_settings: ModelSettings | None = None,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        super().__init__(wrapped)
        self.telemetry = telemetry if telemetry is not None else ResilientLLMTelemetry()
        self.telemetry.active_model = getattr(wrapped, "model_name", "")
        self.max_retries = max(0, max_retries)
        self.base_delay = base_delay
        self.max_wait = max_wait
        self.min_request_interval = max(0.0, min_request_interval)
        self.fallback_factory = fallback_factory
        self.extra_model_settings = extra_model_settings
        self._sleep_fn = sleep_fn
        self._pace_lock = asyncio.Lock()
        self._last_request_at: float | None = None
        self._switched_to_fallback = False

    async def _pace(self) -> None:
        if self.min_request_interval <= 0:
            return
        async with self._pace_lock:
            now = time.monotonic()
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                remaining = self.min_request_interval - elapsed
                if remaining > 0:
                    self.telemetry.rate_limit_wait_seconds += remaining
                    await self._sleep_fn(remaining)
            self._last_request_at = time.monotonic()

    def _merge_settings(self, model_settings: ModelSettings | None) -> ModelSettings | None:
        if not self.extra_model_settings:
            return model_settings
        merged: dict[str, Any] = dict(self.extra_model_settings)
        if model_settings:
            merged.update(model_settings)
        return merged  # type: ignore[return-value]

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        effective_settings = self._merge_settings(model_settings)
        attempt = 0
        while True:
            await self._pace()
            try:
                return await self.wrapped.request(
                    messages,
                    effective_settings,
                    model_request_parameters,
                )
            except Exception as exc:
                if not is_retryable_llm_error(exc):
                    raise

                if attempt < self.max_retries:
                    hint = extract_retry_delay_seconds(exc)
                    wait_sec = compute_backoff_delay(
                        attempt,
                        self.base_delay,
                        self.max_wait,
                        server_hint=hint,
                    )
                    attempt += 1
                    self.telemetry.retry_count += 1
                    self.telemetry.rate_limit_wait_seconds += wait_sec
                    console.print(
                        f"[yellow]Rate-limited / transient LLM error (attempt {attempt}/{self.max_retries}). "
                        f"Waiting {wait_sec:.1f}s before retry...[/yellow]"
                    )
                    await self._sleep_fn(wait_sec)
                    continue

                if (
                    not self._switched_to_fallback
                    and self.fallback_factory is not None
                    and is_rate_limit_error(exc)
                ):
                    fallback_model = self.fallback_factory()
                    self.wrapped = fallback_model
                    self._switched_to_fallback = True
                    self.telemetry.fallback_triggered = True
                    self.telemetry.active_model = getattr(fallback_model, "model_name", "fallback")
                    console.print(
                        "[bold yellow]Primary model exhausted; switching to fallback model:[/bold yellow] "
                        f"{escape(self.telemetry.active_model)}"
                    )
                    attempt = 0
                    continue

                raise
