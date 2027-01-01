"""Local-only FastAPI + SSE server powering the ApplyPilot Web UI."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import tempfile
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from apply_pilot.config import (
    PROVIDER_API_KEY_ENV,
    VALID_LLM_PROVIDERS,
    LLMProvider,
    Settings,
    load_settings,
)
from apply_pilot.qa_memory import QAMemoryStore, normalize_company
from apply_pilot.resume_router import select_best_resume
from apply_pilot.schemas import QAScope, load_profile, validate_http_url
from apply_pilot.tracker import (
    VALID_APPLICATION_STATUSES,
    ApplicationRecord,
    ApplicationStatus,
    ApplicationTracker,
)
from apply_pilot.web.run_manager import RunBusyError, RunManager, RunnerFn

STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Request payloads
# ---------------------------------------------------------------------------


class StartRunRequest(BaseModel):
    url: str = Field(min_length=1)
    resume_label: str | None = None
    provider: str | None = None
    model: str | None = None
    max_steps: int | None = Field(default=None, ge=1, le=200)
    force: bool = False
    queue_item_id: int | None = None


class RespondPromptRequest(BaseModel):
    response: str


class QALearnDecision(BaseModel):
    field_key: str
    question: str = ""
    answer: str = ""
    scope: str = "skip"
    company: str | None = None


class QALearnSubmitRequest(BaseModel):
    decisions: list[QALearnDecision] = Field(default_factory=list)


class ReviewSubmitRequest(BaseModel):
    status: str | None = None
    notes: str | None = None


class UpdateApplicationRequest(BaseModel):
    status: str | None = None
    notes: str | None = None


class EnqueueRequest(BaseModel):
    urls: list[str] = Field(default_factory=list)
    note: str = ""
    force: bool = False


class ClearQueueRequest(BaseModel):
    only_done: bool = True


class UpsertQARequest(BaseModel):
    field_key: str = Field(min_length=1)
    question: str = ""
    answer: str = Field(min_length=1)
    scope: QAScope = "global"
    company: str | None = None


# ---------------------------------------------------------------------------
# Security & serialization helpers
# ---------------------------------------------------------------------------


def _is_within_dir(target: Path, base_dir: Path) -> bool:
    try:
        resolved_target = target.expanduser().resolve()
        resolved_base = base_dir.expanduser().resolve()
        return resolved_target.is_relative_to(resolved_base)
    except Exception:
        return False


def _resolve_screenshot_path(raw_path: str, runs_dir: Path) -> tuple[Path | None, int]:
    """Validate screenshot path containment inside `runs_dir`.

    Returns `(resolved_path, 200)` if valid & present, `(None, 403)` if outside `runs_dir`,
    or `(None, 404)` if empty or missing.
    """
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return None, 404
    candidate = Path(cleaned).expanduser().resolve()
    if not _is_within_dir(candidate, runs_dir):
        return None, 403
    if not candidate.exists() or not candidate.is_file():
        return None, 404
    return candidate, 200


def _safe_json_loads(raw: str, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except Exception:
        return default


def _serialize_app_summary(rec: ApplicationRecord, runs_dir: Path) -> dict[str, Any]:
    shot_path, shot_code = _resolve_screenshot_path(rec.screenshot_path, runs_dir)
    return {
        **rec.model_dump(mode="json"),
        "has_screenshot": shot_code == 200 and shot_path is not None,
    }


def _load_report_extras(rec: ApplicationRecord, runs_dir: Path) -> dict[str, Any]:
    """Safely read filled_fields/interventions/stage details from report.json inside `runs_dir`."""
    defaults: dict[str, Any] = {
        "filled_fields": [],
        "human_interventions": [],
        "job_context": None,
        "current_stage": "",
        "remaining_stages": [],
        "reached_final_review": False,
        "stop_reason": "",
        "resume_uploaded": False,
        "stopped_before_submit": True,
    }
    raw_report = (rec.report_path or "").strip()
    if not raw_report:
        return defaults
    report_file = Path(raw_report).expanduser().resolve()
    if not _is_within_dir(report_file, runs_dir) or not report_file.exists() or not report_file.is_file():
        return defaults
    try:
        data = json.loads(report_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
        for key in defaults:
            if key in data:
                defaults[key] = data[key]
    except Exception:
        pass
    return defaults


def _get_session_summary(settings: Settings, session_state_path: Path | None) -> dict[str, Any]:
    """Return strictly redacted session store summary (never cookie values)."""
    profile_dir = settings.browser_profile_dir.expanduser().resolve()
    target_session = session_state_path if session_state_path is not None else settings.session_state_path
    try:
        from apply_pilot.session_store import BrowserSessionStore

        store = BrowserSessionStore(
            target_session,
            session_ttl_hours=settings.session_cookie_ttl_hours,
            idle_prune_days=settings.session_idle_prune_days,
        )
        summary = store.get_summary()
        return {
            "enabled": True,
            "browser_profile_dir": str(profile_dir),
            "browser_profile_exists": profile_dir.exists(),
            "session_cookie_ttl_hours": settings.session_cookie_ttl_hours,
            "session_idle_prune_days": settings.session_idle_prune_days,
            **summary.model_dump(mode="json"),
        }
    except ImportError:
        return {
            "enabled": False,
            "path": str(target_session),
            "exists": False,
            "total_cookies": 0,
            "session_cookies": 0,
            "persistent_cookies": 0,
            "distinct_domains": 0,
            "updated_at": None,
            "domains": [],
            "browser_profile_dir": str(profile_dir),
            "browser_profile_exists": profile_dir.exists(),
            "note": "Session cookie store module is not installed.",
        }


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    profile_path: Path | None = None,
    qa_bank_path: Path | None = None,
    tracker_db_path: Path | None = None,
    session_state_path: Path | None = None,
    runs_dir: Path | None = None,
    settings_loader: Callable[..., Settings] = load_settings,
    runner_fn: RunnerFn | None = None,
) -> FastAPI:
    """Create and configure the local ApplyPilot FastAPI application."""
    app = FastAPI(title="ApplyPilot Local UI", version="0.1.0", docs_url="/api/docs", redoc_url=None)
    manager = RunManager(runner_fn=runner_fn)
    resolved_runs_dir = (runs_dir if runs_dir is not None else Path("data/runs")).expanduser().resolve()

    def _settings(**overrides: object) -> Settings:
        return settings_loader(**overrides)

    def _profile_path(settings: Settings) -> Path:
        return (profile_path if profile_path is not None else settings.profile_path).expanduser()

    def _qa_path(settings: Settings) -> Path:
        return (qa_bank_path if qa_bank_path is not None else settings.qa_bank_path).expanduser()

    def _db_path(settings: Settings) -> Path:
        return (tracker_db_path if tracker_db_path is not None else settings.tracker_db_path).expanduser()

    def _session_path(settings: Settings) -> Path:
        return (
            session_state_path if session_state_path is not None else settings.session_state_path
        ).expanduser()

    @app.middleware("http")
    async def _no_store_api(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------
    # Static frontend
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_file, media_type="text/html; charset=utf-8")

    @app.get("/static/{file_path:path}", include_in_schema=False)
    async def serve_static(file_path: str) -> FileResponse:
        target = (STATIC_DIR / file_path).resolve()
        if not _is_within_dir(target, STATIC_DIR):
            raise HTTPException(status_code=403, detail="Access outside static directory denied.")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Static asset not found.")
        media_type, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            media_type = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            media_type = "text/css; charset=utf-8"
        return FileResponse(target, media_type=media_type or "application/octet-stream")

    # ------------------------------------------------------------------
    # Live Run & SSE
    # ------------------------------------------------------------------

    @app.get("/api/run/state")
    async def get_run_state() -> dict[str, Any]:
        return manager.get_state(event_limit=300)

    @app.get("/api/run/stream")
    async def stream_run_events(
        request: Request,
        last_event_id: int | None = Query(default=None),
    ) -> StreamingResponse:
        header_id = request.headers.get("last-event-id", "").strip()
        cursor = 0
        if last_event_id is not None and last_event_id >= 0:
            cursor = last_event_id
        elif header_id.isdigit():
            cursor = int(header_id)

        async def _event_gen() -> AsyncGenerator[str, None]:
            queue = manager.bridge.subscribe(maxsize=300)
            try:
                # Replay any events missed since Last-Event-ID.
                replayed_max = cursor
                for event in manager.bridge.events_since(cursor):
                    replayed_max = max(replayed_max, event.id)
                    data = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
                    yield f"id: {event.id}\nevent: {event.type}\ndata: {data}\n\n"

                # Send initial keepalive comment immediately so headers flush cleanly.
                yield ": connected\n\n"

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        continue
                    if event.id <= replayed_max:
                        continue
                    replayed_max = event.id
                    data = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
                    yield f"id: {event.id}\nevent: {event.type}\ndata: {data}\n\n"
            finally:
                manager.bridge.unsubscribe(queue)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/run/start")
    async def start_run(body: StartRunRequest) -> JSONResponse:
        if manager.is_busy():
            raise HTTPException(
                status_code=409,
                detail="A browser run is already active. Wait for it to finish or abort it first.",
            )

        overrides: dict[str, object] = {}
        if body.provider and body.provider.strip():
            prov = body.provider.strip().lower()
            if prov not in VALID_LLM_PROVIDERS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported provider {body.provider!r}. Allowed: {', '.join(sorted(VALID_LLM_PROVIDERS))}",
                )
            overrides["llm_provider"] = prov
        if body.model and body.model.strip():
            overrides["llm_model"] = body.model.strip()
        if body.max_steps is not None:
            overrides["max_steps"] = body.max_steps

        try:
            settings = _settings(**overrides)
            validated_url = validate_http_url(body.url)
            target_profile = _profile_path(settings)
            candidate = load_profile(target_profile)
            resume_label = body.resume_label.strip() if body.resume_label and body.resume_label.strip() else None
            if resume_label is not None:
                select_best_resume(candidate, explicit_label=resume_label)
        except (FileNotFoundError, ValueError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            state = manager.start_run(
                url=validated_url,
                profile_path=target_profile,
                settings=settings,
                qa_bank_path=_qa_path(settings),
                tracker_db_path=_db_path(settings),
                session_state_path=_session_path(settings),
                runs_dir=resolved_runs_dir,
                resume_label=resume_label,
                force=body.force,
                queue_item_id=body.queue_item_id,
            )
        except RunBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return JSONResponse(status_code=202, content=state)

    @app.post("/api/run/respond")
    async def respond_prompt(body: RespondPromptRequest) -> dict[str, Any]:
        ok = manager.bridge.resolve_prompt(body.response)
        if not ok:
            raise HTTPException(status_code=409, detail="No active human prompt is waiting for a response.")
        return {"ok": True}

    @app.post("/api/run/qa-learn")
    async def submit_qa_learn(body: QALearnSubmitRequest) -> dict[str, Any]:
        decisions = [d.model_dump(mode="json") for d in body.decisions]
        ok = manager.bridge.resolve_qa_learn(decisions)
        if not ok:
            raise HTTPException(status_code=409, detail="No active Q&A learning prompt is waiting.")
        return {"ok": True}

    @app.post("/api/run/review")
    async def submit_review(body: ReviewSubmitRequest) -> dict[str, Any]:
        chosen: str | None = None
        if body.status is not None and body.status.strip():
            norm = body.status.strip().lower()
            if norm not in VALID_APPLICATION_STATUSES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid status {body.status!r}. Allowed: {', '.join(sorted(VALID_APPLICATION_STATUSES))}",
                )
            chosen = norm
        ok = manager.bridge.resolve_review(chosen, notes=body.notes)
        if not ok:
            raise HTTPException(status_code=409, detail="No active review session is waiting.")
        return {"ok": True}

    @app.post("/api/run/abort")
    async def abort_run() -> dict[str, Any]:
        aborted = manager.abort()
        return {"ok": True, "aborted": aborted}

    # ------------------------------------------------------------------
    # Applications & Artifacts
    # ------------------------------------------------------------------

    @app.get("/api/stats")
    async def get_stats() -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        stats = tracker.get_stats()
        pending_queue = len(tracker.list_queue(status="pending"))
        qa_count = 0
        try:
            qa_count = len(QAMemoryStore(_qa_path(settings)).load())
        except Exception:
            pass
        return {
            **stats.model_dump(mode="json"),
            "pending_queue": pending_queue,
            "qa_entries": qa_count,
        }

    @app.get("/api/applications")
    async def list_applications(
        status: str | None = Query(default=None),
        company: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        norm_status = status.strip().lower() if status and status.strip() else None
        try:
            rows = tracker.list_applications(status=norm_status, company=company, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if search and search.strip():
            needle = search.strip().lower()
            rows = [
                r
                for r in rows
                if needle in r.company.lower()
                or needle in r.role_title.lower()
                or needle in r.canonical_url.lower()
                or needle in r.raw_url.lower()
                or needle in r.notes.lower()
            ]
        return {
            "items": [_serialize_app_summary(r, resolved_runs_dir) for r in rows],
            "total": len(rows),
        }

    @app.get("/api/applications/export.csv")
    async def export_applications_csv() -> Response:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            tracker.export_csv(tmp_path)
            csv_bytes = tmp_path.read_bytes()
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="applypilot_applications.csv"'},
        )

    @app.get("/api/applications/{app_id}")
    async def get_application_detail(app_id: int) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        rec = tracker.get_application(app_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Application #{app_id} not found.")

        extras = _load_report_extras(rec, resolved_runs_dir)
        shot_path, shot_code = _resolve_screenshot_path(rec.screenshot_path, resolved_runs_dir)
        return {
            **rec.model_dump(mode="json"),
            "tailored_responses": _safe_json_loads(rec.tailored_responses_json, []),
            "flagged_fields": _safe_json_loads(rec.flagged_fields_json, []),
            "qa_memory_hits": _safe_json_loads(rec.qa_memory_hits_json, []),
            "has_screenshot": shot_code == 200 and shot_path is not None,
            **extras,
        }

    @app.patch("/api/applications/{app_id}")
    async def patch_application(app_id: int, body: UpdateApplicationRequest) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        existing = tracker.get_application(app_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Application #{app_id} not found.")

        target_status: str = existing.status
        if body.status is not None and body.status.strip():
            norm = body.status.strip().lower()
            if norm not in VALID_APPLICATION_STATUSES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid status {body.status!r}. Allowed: {', '.join(sorted(VALID_APPLICATION_STATUSES))}",
                )
            target_status = norm

        try:
            updated = tracker.update_status(
                app_id,
                target_status,  # type: ignore[arg-type]
                notes=body.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return _serialize_app_summary(updated, resolved_runs_dir)

    @app.get("/api/applications/{app_id}/screenshot")
    async def get_application_screenshot(app_id: int) -> FileResponse:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        rec = tracker.get_application(app_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Application #{app_id} not found.")

        shot_path, code = _resolve_screenshot_path(rec.screenshot_path, resolved_runs_dir)
        if code == 403:
            raise HTTPException(status_code=403, detail="Screenshot path is outside data/runs/.")
        if shot_path is None:
            raise HTTPException(status_code=404, detail="Screenshot not found.")
        return FileResponse(shot_path, media_type="image/png")

    # ------------------------------------------------------------------
    # Batch Queue
    # ------------------------------------------------------------------

    @app.get("/api/queue")
    async def get_queue(status: str | None = Query(default=None)) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        norm = status.strip().lower() if status and status.strip() else None
        try:
            items = tracker.list_queue(status=norm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"items": [item.model_dump(mode="json") for item in items]}

    @app.post("/api/queue")
    async def add_to_queue(body: EnqueueRequest) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        result = tracker.enqueue_urls(body.urls, note=body.note, force=body.force)
        return result.model_dump(mode="json")

    @app.delete("/api/queue/{queue_id}")
    async def delete_queue_item(queue_id: int) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        removed = tracker.remove_queue_item(queue_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Queue item #{queue_id} not found.")
        return {"ok": True}

    @app.post("/api/queue/clear")
    async def clear_queue(body: ClearQueueRequest) -> dict[str, Any]:
        settings = _settings()
        tracker = ApplicationTracker(_db_path(settings))
        removed = tracker.clear_queue(only_done=body.only_done)
        return {"ok": True, "removed": removed}

    # ------------------------------------------------------------------
    # Q&A Memory Bank
    # ------------------------------------------------------------------

    @app.get("/api/qa")
    async def list_qa(
        search: str | None = Query(default=None),
        scope: str | None = Query(default=None),
        company: str | None = Query(default=None),
    ) -> dict[str, Any]:
        settings = _settings()
        store = QAMemoryStore(_qa_path(settings))
        try:
            if search and search.strip():
                entries = store.search(search.strip(), company=company, limit=100)
            else:
                entries = store.load()
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        norm_scope = scope.strip().lower() if scope and scope.strip() else None
        if norm_scope in ("global", "company"):
            entries = [e for e in entries if e.scope == norm_scope]
        elif norm_scope and norm_scope != "all":
            raise HTTPException(status_code=400, detail=f"Invalid scope filter {scope!r}.")

        norm_co = normalize_company(company)
        if norm_co and not (search and search.strip()):
            entries = [e for e in entries if e.scope == "global" or e.company == norm_co]

        entries.sort(key=lambda e: e.updated_at, reverse=True)
        return {"items": [e.model_dump(mode="json") for e in entries]}

    @app.post("/api/qa")
    async def upsert_qa(body: UpsertQARequest) -> dict[str, Any]:
        settings = _settings()
        store = QAMemoryStore(_qa_path(settings))
        try:
            entry = store.upsert(
                field_key=body.field_key,
                question=body.question,
                answer=body.answer,
                scope=body.scope,
                company=body.company,
                source="manual_cli",
            )
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return entry.model_dump(mode="json")

    @app.delete("/api/qa/{entry_id}")
    async def delete_qa(entry_id: str) -> dict[str, Any]:
        settings = _settings()
        store = QAMemoryStore(_qa_path(settings))
        try:
            deleted = store.delete(entry_id)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Q&A entry {entry_id!r} not found.")
        return {"ok": True}

    # ------------------------------------------------------------------
    # Profile, System & Sessions (STRICTLY REDACTED)
    # ------------------------------------------------------------------

    @app.get("/api/overview")
    async def get_overview() -> dict[str, Any]:
        settings = _settings()
        target_profile = _profile_path(settings)
        profile_payload: dict[str, Any] | None = None
        profile_error: str | None = None
        resumes_list: list[dict[str, Any]] = []

        try:
            candidate = load_profile(target_profile)
            has_explicit_default = any(v.default for v in candidate.files.resumes.values())
            default_pdf = candidate.files.resume_pdf
            resumes_list.append(
                {
                    "label": "default",
                    "default": not has_explicit_default,
                    "tags": [],
                    "description": "Primary fallback resume PDF",
                    "path": str(default_pdf),
                    "exists": default_pdf.exists(),
                }
            )
            for label, var in candidate.files.resumes.items():
                resumes_list.append(
                    {
                        "label": label,
                        "default": var.default,
                        "tags": list(var.tags),
                        "description": var.description,
                        "path": str(var.path),
                        "exists": var.path.exists(),
                    }
                )
            dumped = candidate.model_dump(mode="json")
            # Remove redundant Path strings inside nested files dict? Keep clean structured profile.
            profile_payload = {
                "path": str(target_profile.resolve()),
                "personal": dumped["personal"],
                "education": dumped["education"],
                "experience": dumped["experience"],
                "projects": dumped["projects"],
                "skills": dumped["skills"],
                "work_authorization": dumped["work_authorization"],
                "custom_qa": dumped["custom_qa"],
            }
        except (FileNotFoundError, ValueError, ValidationError) as exc:
            profile_error = str(exc)

        # Boolean-only API key map — NEVER include secret values!
        api_keys: dict[str, bool] = {}
        for prov_key in sorted(PROVIDER_API_KEY_ENV):
            api_keys[prov_key] = settings.get_api_key(prov_key) is not None  # type: ignore[arg-type]

        fallback_chain: list[dict[str, Any]] = []
        fallback_error: str | None = None
        try:
            for p, m in settings.parse_fallback_chain():
                fallback_chain.append(
                    {
                        "provider": p,
                        "model": m,
                        "key_configured": settings.get_api_key(p) is not None,
                    }
                )
        except ValueError as exc:
            fallback_error = str(exc)

        tracker = ApplicationTracker(_db_path(settings))
        total_apps = tracker.count_applications()
        pending_queue = len(tracker.list_queue(status="pending"))
        qa_count = 0
        try:
            qa_count = len(QAMemoryStore(_qa_path(settings)).load())
        except Exception:
            pass

        active_base_url = settings.get_base_url(settings.llm_provider)
        llm_config = {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "base_url": active_base_url,
            "fallback_chain": fallback_chain,
            "fallback_error": fallback_error,
            "auto_pace": settings.llm_auto_pace,
            "min_request_interval_sec": settings.llm_min_request_interval_sec,
            "effective_pace_sec": settings.get_min_request_interval(settings.llm_provider),
            "fast_failover_wait_sec": settings.llm_fast_failover_wait_sec,
            "max_retries": settings.llm_max_retries,
            "retry_base_delay_sec": settings.llm_retry_base_delay_sec,
            "max_retry_wait_sec": settings.llm_max_retry_wait_sec,
            "max_context_chars": settings.agent_max_context_chars,
            "max_steps": settings.max_steps,
            "headless": settings.headless,
            "browser_mode": settings.browser_mode,
            "telemetry_disabled": not settings.anonymized_telemetry,
            "api_keys": api_keys,
            "providers": sorted(VALID_LLM_PROVIDERS),
        }

        return {
            "profile": profile_payload,
            "profile_error": profile_error,
            "resumes": resumes_list,
            "llm": llm_config,
            "sessions": _get_session_summary(settings, _session_path(settings)),
            "counts": {
                "applications": total_apps,
                "pending_queue": pending_queue,
                "qa_entries": qa_count,
            },
            "run_state": manager.state,
        }

    @app.delete("/api/sessions")
    async def clear_sessions(domain: str | None = Query(default=None)) -> dict[str, Any]:
        settings = _settings()
        target_session = _session_path(settings)
        try:
            from apply_pilot.session_store import BrowserSessionStore
        except ImportError:
            return {"ok": False, "enabled": False, "removed": 0, "message": "Session store not available."}

        store = BrowserSessionStore(
            target_session,
            session_ttl_hours=settings.session_cookie_ttl_hours,
            idle_prune_days=settings.session_idle_prune_days,
        )
        removed = store.clear(domain=domain)
        return {
            "ok": True,
            "enabled": True,
            "domain": domain,
            "removed": removed,
        }

    return app
