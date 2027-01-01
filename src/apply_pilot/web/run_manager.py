"""Single-run lifecycle manager coordinating background agent execution with the Web UI."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from apply_pilot.config import Settings
from apply_pilot.interaction import RunEvent, WebInteractionBridge
from apply_pilot.runner import DuplicateApplicationError, RunOutcome, run_application_async
from apply_pilot.schemas import validate_http_url
from apply_pilot.tracker import ApplicationTracker, QueueStatus

ManagerState = Literal["idle", "running", "waiting_human", "waiting_qa_learn", "waiting_review"]
RunnerFn = Callable[..., Awaitable[RunOutcome]]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class RunBusyError(RuntimeError):
    """Raised when attempting to start a new run while another browser run is active."""


class RunManager:
    """Enforces one active browser run at a time and exposes live state/events for SSE."""

    def __init__(
        self,
        *,
        runner_fn: RunnerFn | None = None,
    ) -> None:
        self._runner_fn: RunnerFn = runner_fn if runner_fn is not None else run_application_async
        self.bridge = WebInteractionBridge(
            on_state_change=self._handle_state_change,
            on_event=self._handle_event,
        )
        self.state: ManagerState = "idle"
        self.active_url: str = ""
        self.active_provider: str = ""
        self.active_model: str = ""
        self.active_resume_label: str = ""
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.step_count: int = 0
        self.rotations: int = 0
        self.retry_count: int = 0
        self.vision_fallback: bool = False
        self.queue_item_id: int | None = None
        self.last_error: str | None = None
        self.last_outcome: dict[str, Any] | None = None
        self._task: asyncio.Task[None] | None = None

    def is_busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def _handle_state_change(self, new_state: str) -> None:
        if new_state in ("idle", "running", "waiting_human", "waiting_qa_learn", "waiting_review"):
            self.state = new_state  # type: ignore[assignment]

    def _handle_event(self, event: RunEvent) -> None:
        etype = event.type
        p = event.payload
        if etype == "step":
            step_val = p.get("step")
            if isinstance(step_val, int) and step_val > self.step_count:
                self.step_count = step_val
        elif etype == "rate_limit":
            kind = str(p.get("kind", ""))
            if "rotation" in kind:
                self.rotations += 1
                to_p = p.get("to_provider")
                to_m = p.get("to_model")
                if isinstance(to_p, str) and to_p:
                    self.active_provider = to_p
                if isinstance(to_m, str) and to_m:
                    self.active_model = to_m
            elif "retry" in kind:
                self.retry_count += 1
            elif kind == "vision_fallback":
                self.vision_fallback = True
        elif etype == "run_started":
            prov = p.get("provider")
            mod = p.get("model")
            res = p.get("resume_label")
            if isinstance(prov, str) and prov:
                self.active_provider = prov
            if isinstance(mod, str) and mod:
                self.active_model = mod
            if isinstance(res, str) and res:
                self.active_resume_label = res
        elif etype == "run_finished":
            meta = p.get("meta")
            if isinstance(meta, dict):
                if isinstance(meta.get("provider"), str) and meta["provider"]:
                    self.active_provider = meta["provider"]
                if isinstance(meta.get("model"), str) and meta["model"]:
                    self.active_model = meta["model"]
                if isinstance(meta.get("steps"), int):
                    self.step_count = max(self.step_count, meta["steps"])
                if isinstance(meta.get("retry_count"), int):
                    self.retry_count = max(self.retry_count, meta["retry_count"])
                if meta.get("vision_fallback_used"):
                    self.vision_fallback = True

    def start_run(
        self,
        *,
        url: str,
        profile_path: Path,
        settings: Settings,
        qa_bank_path: Path,
        tracker_db_path: Path,
        session_state_path: Path | None,
        runs_dir: Path,
        resume_label: str | None = None,
        force: bool = False,
        queue_item_id: int | None = None,
    ) -> dict[str, Any]:
        """Validate inputs and spawn a single background application fill run."""
        if self.is_busy():
            raise RunBusyError("A browser run is already active. Wait for it to finish or abort it first.")

        validated_url = validate_http_url(url)
        loop = asyncio.get_running_loop()
        self.bridge.bind_loop(loop)
        self.bridge.clear_pending()
        self.bridge.clear_events()

        self.state = "running"
        self.active_url = validated_url
        self.active_provider = settings.llm_provider
        self.active_model = settings.llm_model
        self.active_resume_label = resume_label or "auto"
        self.started_at = _utc_now_iso()
        self.finished_at = None
        self.step_count = 0
        self.rotations = 0
        self.retry_count = 0
        self.vision_fallback = False
        self.queue_item_id = queue_item_id
        self.last_error = None
        self.last_outcome = None

        if queue_item_id is not None:
            try:
                ApplicationTracker(tracker_db_path).update_queue_item(queue_item_id, "processing")
            except Exception:
                pass

        self._task = asyncio.create_task(
            self._execute(
                url=validated_url,
                profile_path=profile_path,
                settings=settings,
                qa_bank_path=qa_bank_path,
                tracker_db_path=tracker_db_path,
                session_state_path=session_state_path,
                runs_dir=runs_dir,
                resume_label=resume_label,
                force=force,
                queue_item_id=queue_item_id,
            )
        )
        return self.get_state(event_limit=50)

    async def _execute(
        self,
        *,
        url: str,
        profile_path: Path,
        settings: Settings,
        qa_bank_path: Path,
        tracker_db_path: Path,
        session_state_path: Path | None,
        runs_dir: Path,
        resume_label: str | None,
        force: bool,
        queue_item_id: int | None,
    ) -> None:
        tracker = ApplicationTracker(tracker_db_path)
        try:
            outcome = await self._runner_fn(
                url=url,
                profile_path=profile_path,
                settings=settings,
                dry_run=True,
                runs_dir=runs_dir,
                wait_for_human=not settings.headless,
                interactive=not settings.headless,
                learn=not settings.headless,
                qa_bank_path=qa_bank_path,
                session_state_path=session_state_path,
                persist_session=settings.browser_mode == "chromium",
                tracker_db_path=tracker_db_path,
                force=force,
                confirm_status=not settings.headless,
                resume_label=resume_label,
                bridge=self.bridge,
            )
            status_val = outcome.final_status or outcome.report.status
            self.last_outcome = {
                "application_id": outcome.application_id,
                "status": status_val,
                "report_status": outcome.report.status,
                "url": outcome.report.url,
                "stop_reason": outcome.report.stop_reason,
                "has_screenshot": bool(outcome.report.screenshot_path),
                "meta": outcome.meta.model_dump(mode="json"),
            }
            if queue_item_id is not None:
                q_status: QueueStatus
                note_update: str | None = None
                if status_val == "skipped":
                    q_status = "skipped"
                elif status_val == "failed":
                    q_status = "failed"
                elif status_val == "incomplete":
                    q_status = "failed"
                    note_update = "incomplete"
                elif status_val == "blocked_auth_or_captcha":
                    q_status = "failed"
                    note_update = "blocked_auth_or_captcha"
                else:
                    q_status = "completed"
                tracker.update_queue_item(
                    queue_item_id,
                    q_status,
                    application_id=outcome.application_id,
                    note=note_update,
                )
        except DuplicateApplicationError as exc:
            self.last_error = str(exc)
            if queue_item_id is not None:
                tracker.update_queue_item(queue_item_id, "skipped", note=str(exc)[:300])
            await self.bridge.emit("error", {"level": "warning", "message": str(exc)})
            await self.bridge.emit(
                "run_finished",
                {
                    "application_id": None,
                    "status": "duplicate_skipped",
                    "report_status": "skipped",
                    "url": url,
                    "stop_reason": str(exc)[:300],
                },
            )
        except asyncio.CancelledError:
            self.last_error = "Aborted by user."
            if queue_item_id is not None:
                try:
                    tracker.update_queue_item(queue_item_id, "pending", note="Aborted from Web UI")
                except Exception:
                    pass
            await self.bridge.emit("log", {"level": "warning", "message": "Run aborted from Web UI."})
            raise
        except Exception as exc:
            self.last_error = str(exc)
            if queue_item_id is not None:
                try:
                    tracker.update_queue_item(queue_item_id, "failed", note=str(exc)[:500])
                except Exception:
                    pass
            await self.bridge.emit("error", {"level": "error", "message": str(exc)})
            await self.bridge.emit(
                "run_finished",
                {
                    "application_id": None,
                    "status": "failed",
                    "report_status": "failed",
                    "url": url,
                    "stop_reason": str(exc)[:300],
                },
            )
        finally:
            self.finished_at = _utc_now_iso()
            self.bridge.clear_pending()
            self.state = "idle"
            self._task = None

    def abort(self) -> bool:
        """Abort the active run cleanly, unblocking any pending future or cancelling the task."""
        had_pending = (
            self.bridge.pending_prompt is not None
            or self.bridge.pending_qa_learn is not None
            or self.bridge.pending_review is not None
        )
        self.bridge.abort()
        if self._task is not None and not self._task.done():
            if not had_pending:
                self._task.cancel()
            return True
        return had_pending

    def get_state(self, *, event_limit: int = 300) -> dict[str, Any]:
        snap = self.bridge.snapshot(event_limit=event_limit)
        return {
            "state": self.state,
            "busy": self.is_busy(),
            "active_url": self.active_url,
            "active_provider": self.active_provider,
            "active_model": self.active_model,
            "active_resume_label": self.active_resume_label,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "step_count": self.step_count,
            "rotations": self.rotations,
            "retry_count": self.retry_count,
            "vision_fallback": self.vision_fallback,
            "queue_item_id": self.queue_item_id,
            "last_error": self.last_error,
            "last_outcome": self.last_outcome,
            **snap,
        }
