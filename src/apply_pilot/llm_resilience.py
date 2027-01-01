"""Rate-limit pacing, retry/backoff, cross-provider fallback, and vision-to-text 400 fallback."""

from __future__ import annotations

import asyncio
import random
import re
import sys
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from rich.console import Console
from rich.markup import escape

console = Console()

IMAGE_OMITTED_PLACEHOLDER = (
    "[Screenshot omitted: active model rejected image input (HTTP 400); "
    "rely on DOM/accessibility inspection via js()]"
)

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
    "no endpoints found",
    "not_found",
    "model not found",
)
_RATE_LIMIT_TEXT_PATTERNS = (
    "429",
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "rate_limit_exceeded",
    "temporarily rate-limited",
    "tokens per minute",
    "requests per minute",
    "free-models-per-min",
    "free-models-per-day",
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
    "provider returned error",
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

_MODEL_UNAVAILABLE_FALLBACK_PATTERNS = (
    "no endpoints found",
    "model not found",
    "not_found",
    "quota",
    "temporarily rate-limited",
    "rate_limit_exceeded",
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
    """Mutable retry, pacing, fallback, and vision-degradation metrics across a single run."""

    retry_count: int = 0
    rate_limit_wait_seconds: float = 0.0
    fallback_triggered: bool = False
    vision_fallback_triggered: bool = False
    stripped_image_count: int = 0
    active_provider: str = ""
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


def _is_image_item(item: Any) -> bool:
    if isinstance(item, ImageUrl):
        return True
    if isinstance(item, BinaryContent):
        media = (getattr(item, "media_type", "") or "").lower()
        return bool(getattr(item, "is_image", False)) or media.startswith("image/")
    if isinstance(item, FilePart):
        return _is_image_item(getattr(item, "content", None))
    return False


def _sequence_contains_images(seq: Any) -> bool:
    if _is_image_item(seq):
        return True
    if isinstance(seq, (list, tuple)):
        return any(_is_image_item(item) for item in seq)
    return False


def messages_contain_images(messages: list[ModelMessage]) -> bool:
    """Return True if any ModelRequest part contains an image attachment."""
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, (UserPromptPart, ToolReturnPart, RetryPromptPart)):
                if _sequence_contains_images(part.content):
                    return True
    return False


def _strip_images_from_content(content: Any) -> tuple[Any, int]:
    if _is_image_item(content):
        return IMAGE_OMITTED_PLACEHOLDER, 1
    if not isinstance(content, (list, tuple)):
        return content, 0

    new_items: list[Any] = []
    removed = 0
    for item in content:
        if _is_image_item(item):
            removed += 1
            new_items.append(IMAGE_OMITTED_PLACEHOLDER)
        else:
            new_items.append(item)
    if removed == 0:
        return content, 0
    if not new_items:
        new_items = [IMAGE_OMITTED_PLACEHOLDER]
    return (tuple(new_items) if isinstance(content, tuple) else new_items), removed


def strip_images_from_messages(messages: list[ModelMessage]) -> tuple[list[ModelMessage], int]:
    """Return a shallow-copied message list with image attachments replaced by text placeholders."""
    total_removed = 0
    new_messages: list[ModelMessage] = []

    for message in messages:
        if not isinstance(message, ModelRequest):
            new_messages.append(message)
            continue

        new_parts: list[Any] = []
        msg_changed = False
        for part in message.parts:
            if isinstance(part, (UserPromptPart, ToolReturnPart, RetryPromptPart)):
                new_content, removed = _strip_images_from_content(part.content)
                if removed > 0:
                    total_removed += removed
                    msg_changed = True
                    new_parts.append(replace(part, content=new_content))
                    continue
            new_parts.append(part)

        if msg_changed:
            new_messages.append(replace(message, parts=new_parts))
        else:
            new_messages.append(message)

    return new_messages, total_removed


def is_vision_400_error(exc: BaseException, had_images: bool) -> bool:
    """Return True when an image-bearing request fails with HTTP 400 (model rejected image input)."""
    if not had_images:
        return False
    status = _extract_status_code(exc)
    if status == 400:
        return True
    names = _class_names(exc)
    if names & {"BadRequestError", "InvalidArgument"}:
        return True
    text = _error_text(exc)
    return any(
        token in text
        for token in ("status_code: 400", "http 400", "error code: 400", "bad request")
    )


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


def _is_fallback_eligible_error(exc: BaseException) -> bool:
    status = _extract_status_code(exc)
    if status in (401, 403):
        return False
    if is_rate_limit_error(exc) or is_retryable_llm_error(exc):
        return True
    if status == 404:
        return True
    text = _error_text(exc)
    return any(token in text for token in _MODEL_UNAVAILABLE_FALLBACK_PATTERNS)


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
    """Pydantic AI WrapperModel adding pacing, retries, cross-provider fallback, and vision-to-text 400 fallback."""

    def __init__(
        self,
        wrapped: Model,
        *,
        provider_name: str = "",
        telemetry: ResilientLLMTelemetry | None = None,
        max_retries: int = 4,
        base_delay: float = 3.0,
        max_wait: float = 65.0,
        min_request_interval: float = 0.0,
        fallback_factory: Callable[[], tuple[str, Model]] | Callable[[], Model] | None = None,
        fallback_provider_name: str = "",
        extra_model_settings: ModelSettings | None = None,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        super().__init__(wrapped)
        self.telemetry = telemetry if telemetry is not None else ResilientLLMTelemetry()
        self._active_provider = provider_name or getattr(wrapped, "system", "")
        self.telemetry.active_provider = self._active_provider
        self.telemetry.active_model = getattr(wrapped, "model_name", "")
        self.max_retries = max(0, max_retries)
        self.base_delay = base_delay
        self.max_wait = max_wait
        self.min_request_interval = max(0.0, min_request_interval)
        self.fallback_factory = fallback_factory
        self.fallback_provider_name = fallback_provider_name
        self.extra_model_settings = extra_model_settings
        self._sleep_fn = sleep_fn
        self._pace_lock = asyncio.Lock()
        self._last_request_at: float | None = None
        self._switched_to_fallback = False
        self._vision_disabled_models: set[tuple[str, str]] = set()

    def _current_key(self) -> tuple[str, str]:
        return (self.telemetry.active_provider, self.telemetry.active_model)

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

    def _prepare_messages_for_active_model(
        self,
        messages: list[ModelMessage],
    ) -> tuple[list[ModelMessage], bool]:
        if self._current_key() in self._vision_disabled_models:
            stripped, count = strip_images_from_messages(messages)
            if count > 0:
                self.telemetry.stripped_image_count += count
            return stripped, False
        return messages, messages_contain_images(messages)

    def _handle_vision_400(self) -> None:
        key = self._current_key()
        self._vision_disabled_models.add(key)
        self.telemetry.vision_fallback_triggered = True
        console.print(
            f"[yellow]Active model '{escape(self.telemetry.active_model)}' rejected "
            "screenshot/image input (HTTP 400). Retrying as text-only for this model...[/yellow]"
        )

    def _activate_fallback(self) -> None:
        assert self.fallback_factory is not None
        built = self.fallback_factory()
        if isinstance(built, tuple):
            fb_provider, fallback_model = built
        else:
            fallback_model = built
            fb_provider = self.fallback_provider_name or getattr(fallback_model, "system", "")

        self.wrapped = fallback_model
        self._switched_to_fallback = True
        self._active_provider = fb_provider
        self.telemetry.fallback_triggered = True
        self.telemetry.active_provider = fb_provider
        self.telemetry.active_model = getattr(fallback_model, "model_name", "fallback")
        console.print(
            "[bold yellow]Primary model exhausted; switching to fallback:[/bold yellow] "
            f"{escape(self.telemetry.active_provider)} / {escape(self.telemetry.active_model)}"
        )

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        effective_settings = self._merge_settings(model_settings)
        attempt = 0
        while True:
            send_messages, had_images = self._prepare_messages_for_active_model(messages)
            await self._pace()
            try:
                return await self.wrapped.request(
                    send_messages,
                    effective_settings,
                    model_request_parameters,
                )
            except Exception as exc:
                if is_vision_400_error(exc, had_images):
                    self._handle_vision_400()
                    continue

                if is_retryable_llm_error(exc) and attempt < self.max_retries:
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
                    and _is_fallback_eligible_error(exc)
                ):
                    self._activate_fallback()
                    attempt = 0
                    continue

                raise

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncGenerator[StreamedResponse]:
        effective_settings = self._merge_settings(model_settings)
        attempt = 0
        while True:
            send_messages, had_images = self._prepare_messages_for_active_model(messages)
            await self._pace()
            stream_cm = self.wrapped.request_stream(
                send_messages,
                effective_settings,
                model_request_parameters,
                run_context,
            )
            try:
                response_stream = await stream_cm.__aenter__()
            except Exception as exc:
                if is_vision_400_error(exc, had_images):
                    self._handle_vision_400()
                    continue

                if is_retryable_llm_error(exc) and attempt < self.max_retries:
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
                    and _is_fallback_eligible_error(exc)
                ):
                    self._activate_fallback()
                    attempt = 0
                    continue

                raise

            try:
                yield response_stream
            except BaseException as exc:
                await stream_cm.__aexit__(type(exc), exc, exc.__traceback__)
                raise
            else:
                await stream_cm.__aexit__(None, None, None)
            return
