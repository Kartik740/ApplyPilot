"""Decoupled interaction bridge for CLI and Web UI (SSE + async futures)."""

from __future__ import annotations

import asyncio
import logging
import re
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from apply_pilot.schemas import ApplicationReport

console = Console()

RunEventType = Literal[
    "log",
    "step",
    "rate_limit",
    "prompt_required",
    "prompt_resolved",
    "review_ready",
    "qa_learn_required",
    "run_started",
    "run_finished",
    "error",
]

_STEP_RE = re.compile(r"\bstep\s+(\d+)\b", re.IGNORECASE)
_MAX_LOG_MESSAGE_LEN = 2000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class RunEvent(BaseModel):
    """Monotonic event streamed to Web UI subscribers via Server-Sent Events."""

    id: int
    timestamp: str
    type: RunEventType
    payload: dict[str, Any] = Field(default_factory=dict)


class InteractionBridge(ABC):
    """Abstract human-in-the-loop & live-event bridge used by `runner.py` and `tools.py`."""

    @abstractmethod
    async def emit(self, event_type: RunEventType, payload: dict[str, Any]) -> RunEvent | None:
        """Emit a structured runtime event."""

    def emit_threadsafe(self, event_type: RunEventType, payload: dict[str, Any]) -> None:
        """Best-effort non-async event emitter safe to call from worker threads/log handlers."""
        return

    @abstractmethod
    async def ask_human(
        self,
        category: str,
        field_name: str | None,
        question: str,
        current_url: str = "",
    ) -> str:
        """Prompt the human operator for an answer or resolution; return raw reply string."""

    @abstractmethod
    async def confirm_duplicate(self, existing_records: list[Any]) -> bool:
        """Ask whether to proceed when a canonical URL is already tracked."""

    @abstractmethod
    async def prompt_qa_learning(
        self,
        candidates: list[dict[str, Any]],
        *,
        detected_company: str | None = None,
        qa_bank_path: str = "",
    ) -> list[dict[str, Any]]:
        """Collect opt-in Q&A memory bank persistence decisions for learnable interventions."""

    @abstractmethod
    async def wait_for_review_and_status(
        self,
        app_id: int | None,
        report: ApplicationReport,
        default_status: str,
    ) -> str | None:
        """Pause while Chrome stays open for manual inspection, then return chosen status or None."""

    def pop_review_notes(self) -> str | None:
        """Return optional notes entered during Web UI review (clears buffered value)."""
        return None


class CLIInteractionBridge(InteractionBridge):
    """Default bridge preserving ApplyPilot's existing Rich terminal panels and stdin prompts."""

    async def emit(self, event_type: RunEventType, payload: dict[str, Any]) -> RunEvent | None:
        return None

    async def ask_human(
        self,
        category: str,
        field_name: str | None,
        question: str,
        current_url: str = "",
    ) -> str:
        lines = [f"[bold]Category:[/bold] {escape(category)}"]
        if field_name:
            lines.append(f"[bold]Field:[/bold] {escape(field_name)}")
        lines.append(f"[bold]Question:[/bold] {escape(question)}")
        lines.append("")
        lines.append(
            "[dim]Reply options:\n"
            "  • Type the exact value to fill into the field\n"
            "  • Press Enter or type 'done' after resolving it directly in Chrome\n"
            "  • Type 'skip' to leave it blank and flag for later review\n"
            "  • Type 'abort' to stop this run immediately[/dim]"
        )

        print("\a", end="", flush=True)
        console.print()
        console.print(
            Panel(
                "\n".join(lines),
                title="Human Intervention Needed",
                border_style="bold yellow",
            )
        )
        return await asyncio.to_thread(
            input,
            "Your response (value / done / skip / abort): ",
        )

    async def confirm_duplicate(self, existing_records: list[Any]) -> bool:
        table = Table(title="Duplicate URL Already Tracked", show_lines=True, border_style="yellow")
        table.add_column("ID", style="cyan")
        table.add_column("Status", style="yellow")
        table.add_column("Company", style="white")
        table.add_column("Role", style="white")
        table.add_column("Created", style="dim")
        for rec in existing_records:
            table.add_row(
                str(rec.id),
                escape(rec.status),
                escape(rec.company or "-"),
                escape(rec.role_title or "-"),
                escape(rec.created_at),
            )
        console.print(table)
        try:
            ans = await asyncio.to_thread(
                input,
                "Already tracked above. Continue anyway? [y/N]: ",
            )
        except (EOFError, KeyboardInterrupt):
            return False
        return ans.strip().lower() in ("y", "yes")

    async def prompt_qa_learning(
        self,
        candidates: list[dict[str, Any]],
        *,
        detected_company: str | None = None,
        qa_bank_path: str = "",
    ) -> list[dict[str, Any]]:
        return []

    async def wait_for_review_and_status(
        self,
        app_id: int | None,
        report: ApplicationReport,
        default_status: str,
    ) -> str | None:
        return None


class WebInteractionBridge(InteractionBridge):
    """Web UI bridge backed by a bounded ring buffer, SSE queues, and asyncio futures."""

    def __init__(
        self,
        *,
        maxlen: int = 1000,
        on_state_change: Callable[[str], None] | None = None,
        on_event: Callable[[RunEvent], None] | None = None,
    ) -> None:
        self._events: deque[RunEvent] = deque(maxlen=max(50, maxlen))
        self._next_id: int = 1
        self._subscribers: set[asyncio.Queue[RunEvent]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._on_state_change = on_state_change
        self._on_event = on_event

        self.pending_prompt: dict[str, Any] | None = None
        self._prompt_future: asyncio.Future[str] | None = None

        self.pending_qa_learn: dict[str, Any] | None = None
        self._qa_learn_future: asyncio.Future[list[dict[str, Any]]] | None = None

        self.pending_review: dict[str, Any] | None = None
        self._review_future: asyncio.Future[tuple[str | None, str | None]] | None = None
        self._buffered_review_notes: str | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Bind the running asyncio event loop so background threads can emit events safely."""
        if loop is not None:
            self._loop = loop
        else:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None

    def _notify_state(self, state: str) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(state)
            except Exception:
                pass

    def _record_event_sync(self, event_type: RunEventType, payload: dict[str, Any]) -> RunEvent:
        event = RunEvent(
            id=self._next_id,
            timestamp=_utc_now_iso(),
            type=event_type,
            payload=dict(payload),
        )
        self._next_id += 1
        self._events.append(event)

        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass

        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        return event

    async def emit(self, event_type: RunEventType, payload: dict[str, Any]) -> RunEvent:
        if self._loop is None:
            self.bind_loop()
        return self._record_event_sync(event_type, payload)

    def emit_threadsafe(self, event_type: RunEventType, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
                self._loop = loop
            except RuntimeError:
                # No event loop running yet; record directly if safe.
                self._record_event_sync(event_type, payload)
                return

        if loop.is_closed():
            return
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None

        if current is loop:
            self._record_event_sync(event_type, payload)
        else:
            try:
                loop.call_soon_threadsafe(self._record_event_sync, event_type, dict(payload))
            except RuntimeError:
                pass

    def subscribe(self, maxsize: int = 250) -> asyncio.Queue[RunEvent]:
        queue: asyncio.Queue[RunEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[RunEvent]) -> None:
        self._subscribers.discard(queue)

    def events_since(self, last_event_id: int = 0) -> list[RunEvent]:
        return [ev for ev in self._events if ev.id > last_event_id]

    def recent_events(self, limit: int = 250) -> list[RunEvent]:
        items = list(self._events)
        return items[-max(1, limit) :] if limit > 0 else items

    def clear_events(self) -> None:
        self._events.clear()

    def clear_pending(self) -> None:
        self.pending_prompt = None
        self._prompt_future = None
        self.pending_qa_learn = None
        self._qa_learn_future = None
        self.pending_review = None
        self._review_future = None
        self._buffered_review_notes = None

    def snapshot(self, *, event_limit: int = 300) -> dict[str, Any]:
        return {
            "pending_prompt": self.pending_prompt,
            "pending_qa_learn": self.pending_qa_learn,
            "pending_review": self.pending_review,
            "last_event_id": self._events[-1].id if self._events else 0,
            "events": [ev.model_dump(mode="json") for ev in self.recent_events(event_limit)],
        }

    async def ask_human(
        self,
        category: str,
        field_name: str | None,
        question: str,
        current_url: str = "",
    ) -> str:
        loop = asyncio.get_running_loop()
        self.bind_loop(loop)
        fut: asyncio.Future[str] = loop.create_future()
        payload = {
            "category": category,
            "field_name": field_name,
            "question": question,
            "current_url": current_url,
            "created_at": _utc_now_iso(),
        }
        self.pending_prompt = payload
        self._prompt_future = fut
        self._notify_state("waiting_human")
        await self.emit("prompt_required", payload)
        try:
            response = await fut
        except asyncio.CancelledError:
            await self.emit(
                "prompt_resolved",
                {"category": category, "field_name": field_name, "response": "abort"},
            )
            raise
        finally:
            self.pending_prompt = None
            self._prompt_future = None

        await self.emit(
            "prompt_resolved",
            {
                "category": category,
                "field_name": field_name,
                "response": response if response in ("done", "skip", "abort") else "[value provided]",
            },
        )
        self._notify_state("running")
        return response

    def resolve_prompt(self, response: str) -> bool:
        fut = self._prompt_future
        if fut is None or fut.done():
            return False
        fut.set_result(response)
        return True

    async def confirm_duplicate(self, existing_records: list[Any]) -> bool:
        # Web UI exposes an explicit Force toggle; non-forced duplicates fail fast with HTTP/event notice.
        return False

    async def prompt_qa_learning(
        self,
        candidates: list[dict[str, Any]],
        *,
        detected_company: str | None = None,
        qa_bank_path: str = "",
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        loop = asyncio.get_running_loop()
        self.bind_loop(loop)
        fut: asyncio.Future[list[dict[str, Any]]] = loop.create_future()
        payload = {
            "candidates": candidates,
            "detected_company": detected_company or "",
            "qa_bank_path": qa_bank_path,
            "created_at": _utc_now_iso(),
        }
        self.pending_qa_learn = payload
        self._qa_learn_future = fut
        self._notify_state("waiting_qa_learn")
        await self.emit("qa_learn_required", payload)
        try:
            return await fut
        finally:
            self.pending_qa_learn = None
            self._qa_learn_future = None

    def resolve_qa_learn(self, decisions: list[dict[str, Any]]) -> bool:
        fut = self._qa_learn_future
        if fut is None or fut.done():
            return False
        fut.set_result(decisions)
        return True

    async def wait_for_review_and_status(
        self,
        app_id: int | None,
        report: ApplicationReport,
        default_status: str,
    ) -> str | None:
        loop = asyncio.get_running_loop()
        self.bind_loop(loop)
        fut: asyncio.Future[tuple[str | None, str | None]] = loop.create_future()
        payload = {
            "app_id": app_id,
            "default_status": default_status,
            "report": report.model_dump(mode="json"),
            "has_screenshot": bool(report.screenshot_path),
            "created_at": _utc_now_iso(),
        }
        self.pending_review = payload
        self._review_future = fut
        self._buffered_review_notes = None
        self._notify_state("waiting_review")
        await self.emit("review_ready", payload)
        try:
            status, notes = await fut
            self._buffered_review_notes = notes
            return status
        finally:
            self.pending_review = None
            self._review_future = None

    def resolve_review(self, status: str | None, notes: str | None = None) -> bool:
        fut = self._review_future
        if fut is None or fut.done():
            return False
        fut.set_result((status, notes))
        return True

    def pop_review_notes(self) -> str | None:
        notes = self._buffered_review_notes
        self._buffered_review_notes = None
        return notes

    def abort(self) -> None:
        """Unblock any pending interactive futures so run teardown completes promptly."""
        if self._prompt_future is not None and not self._prompt_future.done():
            self._prompt_future.set_result("abort")
        if self._qa_learn_future is not None and not self._qa_learn_future.done():
            self._qa_learn_future.set_result([])
        if self._review_future is not None and not self._review_future.done():
            self._review_future.set_result((None, None))


class BridgeLogHandler(logging.Handler):
    """Scoped logging handler forwarding browser_use & apply_pilot logs into a WebInteractionBridge."""

    def __init__(self, bridge: WebInteractionBridge, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self._bridge = bridge
        self._in_emit = False

    def emit(self, record: logging.LogRecord) -> None:
        if self._in_emit:
            return
        self._in_emit = True
        try:
            msg = record.getMessage().strip()
            if not msg:
                return
            if len(msg) > _MAX_LOG_MESSAGE_LEN:
                msg = msg[:_MAX_LOG_MESSAGE_LEN] + "... [truncated]"
            payload = {
                "level": record.levelname.lower(),
                "logger": record.name,
                "message": msg,
            }
            step_match = _STEP_RE.search(msg)
            if step_match and ("browser_use" in record.name or "apply_pilot" in record.name):
                try:
                    step_num = int(step_match.group(1))
                except ValueError:
                    step_num = 0
                if step_num > 0:
                    self._bridge.emit_threadsafe("step", {"step": step_num, "message": msg})
            self._bridge.emit_threadsafe("log", payload)
        except Exception:
            pass
        finally:
            self._in_emit = False
