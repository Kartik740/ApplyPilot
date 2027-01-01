"""Cooldown-aware LLM pool with HTTP 413/429 fast failover, per-provider pacing, and vision 400 fallback."""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections.abc import AsyncGenerator, Callable, Mapping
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

_PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 413, 422})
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
    "status_code: 413",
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

_PAYLOAD_TOO_LARGE_TEXT_PATTERNS = (
    "request entity too large",
    "payload too large",
    "request too large",
    "entity too large",
    "status_code: 413",
    "error code: 413",
)
_TPM_OVERFLOW_RE = re.compile(r"limit\s+\d+,\s*requested\s+\d+", re.IGNORECASE)

_MODEL_UNAVAILABLE_FALLBACK_PATTERNS = (
    "no endpoints found",
    "model not found",
    "not_found",
    "quota",
    "temporarily rate-limited",
    "rate_limit_exceeded",
)

_RETRY_IN_RE = re.compile(
    r"retry\s+in\s+(\d+(?:\.\d+)?(?:ms|h|m|s)(?:\s*\d+(?:\.\d+)?(?:ms|h|m|s))*)",
    re.IGNORECASE,
)
_RETRY_DELAY_RE = re.compile(
    r"['\"]?retryDelay['\"]?\s*[:=]\s*['\"]?([0-9hms.]+)['\"]?",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(
    r"retry[-_\s]after['\"]?\s*[:=]\s*['\"]?([0-9hms.]+)['\"]?",
    re.IGNORECASE,
)
_GO_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)", re.IGNORECASE)
_PLAIN_NUMBER_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")


@dataclass
class ResilientLLMTelemetry:
    """Mutable retry, pacing, rotation, fallback, and vision-degradation metrics."""

    retry_count: int = 0
    rate_limit_wait_seconds: float = 0.0
    rotations: int = 0
    fallback_triggered: bool = False
    vision_fallback_triggered: bool = False
    stripped_image_count: int = 0
    active_provider: str = ""
    active_model: str = ""


@dataclass
class CandidateEntry:
    """Single LLM candidate in the cooldown-aware failover pool."""

    provider: str
    model_name: str
    model: Model | None = None
    factory: Callable[[], Model] | None = None
    min_request_interval: float = 0.0
    extra_model_settings: ModelSettings | None = None
    cooldown_until: float = 0.0
    last_request_at: float | None = None
    payload_limited: bool = False

    def get_model(self) -> Model:
        if self.model is None:
            if self.factory is None:
                raise RuntimeError(f"Candidate {self.provider}/{self.model_name} has no model or factory.")
            self.model = self.factory()
            if not self.model_name:
                self.model_name = getattr(self.model, "model_name", "fallback")
            if not self.provider:
                self.provider = getattr(self.model, "system", "")
        return self.model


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


def _collect_headers(exc: BaseException) -> dict[str, str]:
    merged: dict[str, str] = {}
    for source in (
        getattr(exc, "headers", None),
        getattr(getattr(exc, "response", None), "headers", None),
    ):
        if isinstance(source, Mapping):
            for k, v in source.items():
                if v is not None:
                    merged[str(k).lower()] = str(v)
        elif source is not None and hasattr(source, "get"):
            for key in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
                val = source.get(key) or source.get(key.title())
                if val is not None:
                    merged[key] = str(val)
    return merged


def parse_duration_seconds(raw: str | float | int | None) -> float | None:
    """Parse numeric seconds or Go/Groq duration strings ('7.66s', '1m2.5s', '500ms')."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) if raw > 0 else None
    text = str(raw).strip()
    if not text:
        return None
    plain = _PLAIN_NUMBER_RE.match(text)
    if plain:
        val = float(plain.group(1))
        return val if val > 0 else None

    matches = _GO_DURATION_PART_RE.findall(text)
    if not matches:
        return None
    total = 0.0
    for num_str, unit in matches:
        num = float(num_str)
        u = unit.lower()
        if u == "h":
            total += num * 3600.0
        elif u == "m":
            total += num * 60.0
        elif u == "s":
            total += num
        elif u == "ms":
            total += num / 1000.0
    return total if total > 0 else None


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


def is_payload_too_large_error(exc: BaseException) -> bool:
    """Return True for HTTP 413 / single-request TPM overflow errors."""
    status = _extract_status_code(exc)
    if status == 413:
        return True
    text = _error_text(exc)
    if any(token in text for token in _PAYLOAD_TOO_LARGE_TEXT_PATTERNS):
        return True
    return bool(_TPM_OVERFLOW_RE.search(text))


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True when the error represents a rate-limit / quota exhaustion condition."""
    if is_payload_too_large_error(exc):
        return False
    status = _extract_status_code(exc)
    if status == 429:
        return True
    names = _class_names(exc)
    if names & {"RateLimitError", "ModelRateLimitError", "ResourceExhausted"}:
        return True
    text = _error_text(exc)
    return any(token in text for token in _RATE_LIMIT_TEXT_PATTERNS)


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Return True for transient rate-limit, server, or network errors; False for permanent client/auth/413 errors."""
    if is_payload_too_large_error(exc):
        return False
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
    if is_payload_too_large_error(exc) or is_rate_limit_error(exc) or is_retryable_llm_error(exc):
        return True
    if status == 404:
        return True
    text = _error_text(exc)
    return any(token in text for token in _MODEL_UNAVAILABLE_FALLBACK_PATTERNS)


def extract_retry_delay_seconds(exc: BaseException) -> float | None:
    """Parse server-provided retry hints from attributes, headers, and error text."""
    direct_retry_after = parse_duration_seconds(getattr(exc, "retry_after", None))
    if direct_retry_after is not None:
        return direct_retry_after

    headers = _collect_headers(exc)
    for key in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        val = parse_duration_seconds(headers.get(key))
        if val is not None:
            return val

    text = _error_text(exc)
    for pattern in (_RETRY_IN_RE, _RETRY_DELAY_RE, _RETRY_AFTER_RE):
        match = pattern.search(text)
        if match:
            val = parse_duration_seconds(match.group(1))
            if val is not None:
                return val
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
    """Cooldown-aware Pydantic AI WrapperModel with pacing, 413/429 fast failover, and vision 400 fallback."""

    def __init__(
        self,
        wrapped: Model,
        *,
        provider_name: str = "",
        telemetry: ResilientLLMTelemetry | None = None,
        max_retries: int = 2,
        base_delay: float = 3.0,
        max_wait: float = 65.0,
        min_request_interval: float = 0.0,
        fast_failover_wait_sec: float = 15.0,
        fallback_factory: Callable[[], tuple[str, Model]] | Callable[[], Model] | None = None,
        fallback_provider_name: str = "",
        candidates: list[CandidateEntry] | None = None,
        extra_model_settings: ModelSettings | None = None,
        event_callback: Callable[[str, dict[str, Any]], Any] | None = None,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(wrapped)
        self.telemetry = telemetry if telemetry is not None else ResilientLLMTelemetry()
        self.max_retries = max(0, max_retries)
        self.base_delay = base_delay
        self.max_wait = max_wait
        self.fast_failover_wait_sec = max(0.0, fast_failover_wait_sec)
        self.fallback_factory = fallback_factory
        self.fallback_provider_name = fallback_provider_name
        self.extra_model_settings = extra_model_settings
        self._event_callback = event_callback
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._pace_lock = asyncio.Lock()
        self._vision_disabled_models: set[tuple[str, str]] = set()

        if candidates:
            self._candidates = list(candidates)
            if self._candidates[0].model is None:
                self._candidates[0].model = wrapped
            if self.fallback_factory is None and len(self._candidates) > 1:
                self.fallback_factory = self._candidates[1].factory
        else:
            primary_provider = provider_name or getattr(wrapped, "system", "")
            primary_name = getattr(wrapped, "model_name", "")
            self._candidates = [
                CandidateEntry(
                    provider=primary_provider,
                    model_name=primary_name,
                    model=wrapped,
                    min_request_interval=max(0.0, min_request_interval),
                    extra_model_settings=extra_model_settings,
                )
            ]
            if fallback_factory is not None:
                self._candidates.append(
                    CandidateEntry(
                        provider=fallback_provider_name,
                        model_name="",
                        factory=self._wrap_legacy_fallback(fallback_factory),
                        min_request_interval=max(0.0, min_request_interval),
                    )
                )

        self._current_idx = 0
        self._sync_active_telemetry()

    def _wrap_legacy_fallback(
        self,
        factory: Callable[[], tuple[str, Model]] | Callable[[], Model],
    ) -> Callable[[], Model]:
        def _build() -> Model:
            built = factory()
            if isinstance(built, tuple):
                fb_provider, fb_model = built
                self._candidates[1].provider = fb_provider
                self._candidates[1].model_name = getattr(fb_model, "model_name", "fallback")
                return fb_model
            self._candidates[1].provider = self.fallback_provider_name or getattr(built, "system", "")
            self._candidates[1].model_name = getattr(built, "model_name", "fallback")
            return built

        return _build

    def _current_candidate(self) -> CandidateEntry:
        return self._candidates[self._current_idx]

    def _sync_active_telemetry(self) -> None:
        cand = self._current_candidate()
        if cand.model is not None:
            self.wrapped = cand.model
            if not cand.model_name:
                cand.model_name = getattr(cand.model, "model_name", "")
            if not cand.provider:
                cand.provider = getattr(cand.model, "system", "")
        self.telemetry.active_provider = cand.provider
        self.telemetry.active_model = cand.model_name

    def _current_key(self) -> tuple[str, str]:
        cand = self._current_candidate()
        return (cand.provider, cand.model_name)

    def _find_healthy_candidate(
        self,
        exclude_idx: int,
        now: float,
        *,
        avoid_payload_limited: bool = False,
    ) -> int | None:
        n = len(self._candidates)
        if n <= 1:
            return None
        fallback_limited: int | None = None
        for offset in range(1, n):
            idx = (exclude_idx + offset) % n
            cand = self._candidates[idx]
            if cand.cooldown_until <= now:
                if avoid_payload_limited and cand.payload_limited:
                    if fallback_limited is None:
                        fallback_limited = idx
                    continue
                return idx
        return fallback_limited if not avoid_payload_limited else None

    def _emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._event_callback is None:
            return
        try:
            self._event_callback(event_type, payload)
        except Exception:
            pass

    def _switch_to(self, next_idx: int, reason_message: str) -> None:
        cand = self._candidates[next_idx]
        model_obj = cand.get_model()
        cand.model = model_obj
        self._current_idx = next_idx
        self._sync_active_telemetry()
        self.telemetry.rotations += 1
        if next_idx != 0:
            self.telemetry.fallback_triggered = True
        console.print(reason_message)

    async def _pace(self, cand: CandidateEntry) -> None:
        if cand.min_request_interval <= 0:
            return
        async with self._pace_lock:
            now = self._clock_fn()
            if cand.last_request_at is not None:
                elapsed = now - cand.last_request_at
                remaining = cand.min_request_interval - elapsed
                if remaining > 0:
                    self.telemetry.rate_limit_wait_seconds += remaining
                    await self._sleep_fn(remaining)
            cand.last_request_at = self._clock_fn()

    def _merge_settings(
        self,
        cand: CandidateEntry,
        model_settings: ModelSettings | None,
    ) -> ModelSettings | None:
        extra = cand.extra_model_settings or self.extra_model_settings
        if not extra:
            return model_settings
        merged: dict[str, Any] = dict(extra)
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
        self._vision_disabled_models.add(self._current_key())
        self.telemetry.vision_fallback_triggered = True
        msg = (
            f"Active model '{self.telemetry.active_model}' rejected screenshot/image input "
            "(HTTP 400). Retrying as text-only for this model..."
        )
        console.print(f"[yellow]{escape(msg)}[/yellow]")
        self._emit_event(
            "rate_limit",
            {
                "kind": "vision_fallback",
                "provider": self.telemetry.active_provider,
                "model": self.telemetry.active_model,
                "message": msg,
            },
        )

    async def _handle_attempt_error(
        self,
        exc: Exception,
        *,
        had_images: bool,
        attempt: int,
        pool_waits: int,
    ) -> tuple[bool, int, int]:
        """Handle error for the active candidate.

        Returns `(should_continue, next_attempt, next_pool_waits)`.
        """
        cand = self._current_candidate()
        now = self._clock_fn()

        if is_vision_400_error(exc, had_images):
            self._handle_vision_400()
            return True, attempt, pool_waits

        if is_payload_too_large_error(exc):
            cand.cooldown_until = now + 60.0
            cand.payload_limited = True
            next_idx = self._find_healthy_candidate(
                self._current_idx, now, avoid_payload_limited=True
            )
            if next_idx is None:
                next_idx = self._find_healthy_candidate(self._current_idx, now)
            if next_idx is not None:
                target = self._candidates[next_idx]
                plain_msg = (
                    f"{cand.provider}/{cand.model_name} hit HTTP 413 payload limit; "
                    f"rotating immediately to {target.provider or 'fallback'}/{target.model_name or 'fallback'}..."
                )
                self._switch_to(
                    next_idx,
                    f"[bold yellow]{escape(plain_msg)}[/bold yellow]",
                )
                self._emit_event(
                    "rate_limit",
                    {
                        "kind": "payload_413_rotation",
                        "from_provider": cand.provider,
                        "from_model": cand.model_name,
                        "to_provider": self.telemetry.active_provider,
                        "to_model": self.telemetry.active_model,
                        "message": plain_msg,
                    },
                )
                return True, 0, pool_waits
            return False, attempt, pool_waits

        if is_rate_limit_error(exc):
            hint = extract_retry_delay_seconds(exc)
            wait_sec = compute_backoff_delay(
                attempt,
                self.base_delay,
                self.max_wait,
                server_hint=hint,
            )
            cand.cooldown_until = now + wait_sec

            next_idx = self._find_healthy_candidate(self._current_idx, now)
            if next_idx is not None and (
                wait_sec > self.fast_failover_wait_sec or attempt >= self.max_retries
            ):
                target = self._candidates[next_idx]
                plain_msg = (
                    f"{cand.provider}/{cand.model_name} rate-limited (wait {wait_sec:.1f}s); "
                    f"rotating to {target.provider or 'fallback'}/{target.model_name or 'fallback'}..."
                )
                self._switch_to(
                    next_idx,
                    f"[bold yellow]{escape(plain_msg)}[/bold yellow]",
                )
                self._emit_event(
                    "rate_limit",
                    {
                        "kind": "rate_limit_rotation",
                        "wait_sec": round(wait_sec, 1),
                        "from_provider": cand.provider,
                        "from_model": cand.model_name,
                        "to_provider": self.telemetry.active_provider,
                        "to_model": self.telemetry.active_model,
                        "message": plain_msg,
                    },
                )
                return True, 0, pool_waits

            # If all pool models are cooling down, sleep only until the earliest one recovers
            # whenever another candidate frees up sooner than retrying the current model.
            if len(self._candidates) > 1 and next_idx is None:
                earliest_idx = min(
                    range(len(self._candidates)),
                    key=lambda idx: self._candidates[idx].cooldown_until,
                )
                shortest_wait = min(
                    self.max_wait,
                    max(0.0, self._candidates[earliest_idx].cooldown_until - now),
                )
                if (
                    (earliest_idx != self._current_idx and shortest_wait < wait_sec)
                    or attempt >= self.max_retries
                ) and pool_waits < max(1, self.max_retries):
                    pool_waits += 1
                    self.telemetry.rate_limit_wait_seconds += shortest_wait
                    target = self._candidates[earliest_idx]
                    plain_msg = (
                        f"All pool models cooling down; waiting {shortest_wait:.1f}s "
                        f"for earliest candidate {target.provider or 'model'}/{target.model_name or 'model'}..."
                    )
                    console.print(f"[yellow]{escape(plain_msg)}[/yellow]")
                    self._emit_event(
                        "rate_limit",
                        {
                            "kind": "pool_cooldown_wait",
                            "wait_sec": round(shortest_wait, 1),
                            "to_provider": target.provider,
                            "to_model": target.model_name,
                            "message": plain_msg,
                        },
                    )
                    if shortest_wait > 0:
                        await self._sleep_fn(shortest_wait)
                    if earliest_idx != self._current_idx:
                        self._switch_to(
                            earliest_idx,
                            f"[yellow]Resuming with {escape(target.provider or 'model')}/{escape(target.model_name or 'model')}...[/yellow]",
                        )
                    return True, 0, pool_waits

            if attempt < self.max_retries:
                attempt += 1
                self.telemetry.retry_count += 1
                self.telemetry.rate_limit_wait_seconds += wait_sec
                plain_msg = (
                    f"Rate-limited on {cand.provider}/{cand.model_name} "
                    f"(attempt {attempt}/{self.max_retries}). Waiting {wait_sec:.1f}s before retry..."
                )
                console.print(f"[yellow]{escape(plain_msg)}[/yellow]")
                self._emit_event(
                    "rate_limit",
                    {
                        "kind": "retry",
                        "attempt": attempt,
                        "max_retries": self.max_retries,
                        "wait_sec": round(wait_sec, 1),
                        "provider": cand.provider,
                        "model": cand.model_name,
                        "message": plain_msg,
                    },
                )
                await self._sleep_fn(wait_sec)
                return True, attempt, pool_waits

            return False, attempt, pool_waits

        if is_retryable_llm_error(exc):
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
                plain_msg = (
                    f"Transient LLM error on {cand.provider}/{cand.model_name} "
                    f"(attempt {attempt}/{self.max_retries}). Waiting {wait_sec:.1f}s before retry..."
                )
                console.print(f"[yellow]{escape(plain_msg)}[/yellow]")
                self._emit_event(
                    "rate_limit",
                    {
                        "kind": "transient_retry",
                        "attempt": attempt,
                        "max_retries": self.max_retries,
                        "wait_sec": round(wait_sec, 1),
                        "provider": cand.provider,
                        "model": cand.model_name,
                        "message": plain_msg,
                    },
                )
                await self._sleep_fn(wait_sec)
                return True, attempt, pool_waits

            next_idx = self._find_healthy_candidate(self._current_idx, now)
            if next_idx is not None:
                target = self._candidates[next_idx]
                plain_msg = (
                    f"{cand.provider}/{cand.model_name} exhausted retries; "
                    f"rotating to {target.provider or 'fallback'}/{target.model_name or 'fallback'}..."
                )
                self._switch_to(
                    next_idx,
                    f"[bold yellow]{escape(plain_msg)}[/bold yellow]",
                )
                self._emit_event(
                    "rate_limit",
                    {
                        "kind": "exhausted_rotation",
                        "from_provider": cand.provider,
                        "from_model": cand.model_name,
                        "to_provider": self.telemetry.active_provider,
                        "to_model": self.telemetry.active_model,
                        "message": plain_msg,
                    },
                )
                return True, 0, pool_waits
            return False, attempt, pool_waits

        # Non-retryable 404 / model unavailable: rotate immediately without burning retries.
        if _is_fallback_eligible_error(exc):
            cand.cooldown_until = now + 300.0
            next_idx = self._find_healthy_candidate(self._current_idx, now)
            if next_idx is not None:
                target = self._candidates[next_idx]
                plain_msg = (
                    f"{cand.provider}/{cand.model_name} unavailable; "
                    f"rotating to {target.provider or 'fallback'}/{target.model_name or 'fallback'}..."
                )
                self._switch_to(
                    next_idx,
                    f"[bold yellow]{escape(plain_msg)}[/bold yellow]",
                )
                self._emit_event(
                    "rate_limit",
                    {
                        "kind": "unavailable_rotation",
                        "from_provider": cand.provider,
                        "from_model": cand.model_name,
                        "to_provider": self.telemetry.active_provider,
                        "to_model": self.telemetry.active_model,
                        "message": plain_msg,
                    },
                )
                return True, 0, pool_waits

        return False, attempt, pool_waits

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        attempt = 0
        pool_waits = 0
        while True:
            cand = self._current_candidate()
            model_obj = cand.get_model()
            self._sync_active_telemetry()
            effective_settings = self._merge_settings(cand, model_settings)
            send_messages, had_images = self._prepare_messages_for_active_model(messages)
            await self._pace(cand)
            try:
                return await model_obj.request(
                    send_messages,
                    effective_settings,
                    model_request_parameters,
                )
            except Exception as exc:
                should_retry, attempt, pool_waits = await self._handle_attempt_error(
                    exc,
                    had_images=had_images,
                    attempt=attempt,
                    pool_waits=pool_waits,
                )
                if should_retry:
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
        attempt = 0
        pool_waits = 0
        while True:
            cand = self._current_candidate()
            model_obj = cand.get_model()
            self._sync_active_telemetry()
            effective_settings = self._merge_settings(cand, model_settings)
            send_messages, had_images = self._prepare_messages_for_active_model(messages)
            await self._pace(cand)
            stream_cm = model_obj.request_stream(
                send_messages,
                effective_settings,
                model_request_parameters,
                run_context,
            )
            try:
                response_stream = await stream_cm.__aenter__()
            except Exception as exc:
                should_retry, attempt, pool_waits = await self._handle_attempt_error(
                    exc,
                    had_images=had_images,
                    attempt=attempt,
                    pool_waits=pool_waits,
                )
                if should_retry:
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
