"""Unit tests for Phase 5: LLM resilience, multi-resume routing, screenshot archiving, SQLite migration, and CLI."""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters
from typer.testing import CliRunner

from apply_pilot.cli import app
from apply_pilot.config import Settings
from apply_pilot.llm_factory import create_resilient_llm
from apply_pilot.llm_resilience import (
    ResilientLLMTelemetry,
    ResilientModel,
    compute_backoff_delay,
    extract_retry_delay_seconds,
    is_retryable_llm_error,
)
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.resume_router import select_best_resume
from apply_pilot.runner import RunOutcome, _capture_final_screenshot
from apply_pilot.schemas import (
    ApplicationReport,
    CandidateProfile,
    JobContext,
    RunExecutionMeta,
    load_profile,
)
from apply_pilot.tools import AgentRunState, build_agent_tools, get_registered_tool
from apply_pilot.tracker import ApplicationTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


class _FakeStatusError(Exception):
    def __init__(self, message: str, status_code: int | None = None, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(headers=headers or {})


class _FakeModel(Model):
    def __init__(self, model_name: str, outcomes: list[Any]) -> None:
        super().__init__()
        self._model_name = model_name
        self._outcomes = list(outcomes)
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return "google-gla"

    async def request(
        self,
        messages: list[Any],
        model_settings: Any,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _ok_response(text: str = "ok") -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


def test_is_retryable_and_extract_retry_delay() -> None:
    gemini_429 = _FakeStatusError(
        "RESOURCE_EXHAUSTED: Quota exceeded. Please retry in 5.683699676s. {'retryDelay': '5s'}",
        status_code=429,
    )
    assert is_retryable_llm_error(gemini_429) is True
    assert extract_retry_delay_seconds(gemini_429) == pytest.approx(5.683699676, rel=1e-6)

    retry_delay_only = Exception("Error {'retryDelay': '5s'}")
    assert extract_retry_delay_seconds(retry_delay_only) == pytest.approx(5.0)

    header_429 = _FakeStatusError("Too Many Requests", status_code=429, headers={"Retry-After": "7"})
    assert extract_retry_delay_seconds(header_429) == pytest.approx(7.0)

    assert is_retryable_llm_error(_FakeStatusError("Overloaded", status_code=503)) is True
    assert is_retryable_llm_error(TimeoutError("timed out")) is True
    assert is_retryable_llm_error(_FakeStatusError("Not found", status_code=404)) is False
    assert is_retryable_llm_error(_FakeStatusError("Invalid API key", status_code=401)) is False
    assert is_retryable_llm_error(_FakeStatusError("Bad request", status_code=400)) is False
    assert is_retryable_llm_error(ValueError("bug")) is False

    # Backoff combines hint vs exponential and caps at max_wait
    assert compute_backoff_delay(0, 3.0, 65.0, server_hint=5.68, jitter_fn=lambda _a, _b: 0.2) == pytest.approx(5.88)
    assert compute_backoff_delay(2, 3.0, 65.0, server_hint=1.0, jitter_fn=lambda _a, _b: 0.2) == pytest.approx(12.2)
    assert compute_backoff_delay(5, 3.0, 20.0, server_hint=90.0, jitter_fn=lambda _a, _b: 0.2) == pytest.approx(20.0)


def test_resilient_model_retries_fatal_fallback_and_pacing() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    # 1. Two 429s then success
    primary = _FakeModel(
        "primary-model",
        [
            _FakeStatusError("429 RESOURCE_EXHAUSTED Please retry in 2.0s.", status_code=429),
            _FakeStatusError("503 Service Unavailable", status_code=503),
            _ok_response("done"),
        ],
    )
    tel = ResilientLLMTelemetry()
    wrapper = ResilientModel(
        primary,
        telemetry=tel,
        max_retries=3,
        base_delay=1.0,
        max_wait=10.0,
        sleep_fn=fake_sleep,
    )
    assert isinstance(wrapper, Model)
    res = asyncio.run(wrapper.request([], None, ModelRequestParameters()))
    assert isinstance(res, ModelResponse)
    assert primary.calls == 3
    assert tel.retry_count == 2
    assert tel.rate_limit_wait_seconds > 0
    assert tel.fallback_triggered is False
    assert len(sleeps) == 2

    # 2. Permanent 404 raises immediately without retry
    sleeps.clear()
    fatal_model = _FakeModel("fatal-model", [_FakeStatusError("Model not found", status_code=404)])
    tel2 = ResilientLLMTelemetry()
    wrapper2 = ResilientModel(fatal_model, telemetry=tel2, max_retries=4, sleep_fn=fake_sleep)
    with pytest.raises(_FakeStatusError, match="Model not found"):
        asyncio.run(wrapper2.request([], None, ModelRequestParameters()))
    assert fatal_model.calls == 1
    assert tel2.retry_count == 0
    assert sleeps == []

    # 3. Exhaust retries on 429 -> switch cleanly to fallback model
    sleeps.clear()
    exhausted = _FakeModel(
        "primary-exhausted",
        [
            _FakeStatusError("429 RESOURCE_EXHAUSTED", status_code=429),
            _FakeStatusError("429 RESOURCE_EXHAUSTED", status_code=429),
        ],
    )
    fallback = _FakeModel("fallback-lite", [_ok_response("recovered")])
    tel3 = ResilientLLMTelemetry()
    wrapper3 = ResilientModel(
        exhausted,
        telemetry=tel3,
        max_retries=1,
        base_delay=1.0,
        fallback_factory=lambda: fallback,
        sleep_fn=fake_sleep,
    )
    res3 = asyncio.run(wrapper3.request([], None, ModelRequestParameters()))
    assert isinstance(res3, ModelResponse)
    assert exhausted.calls == 2
    assert fallback.calls == 1
    assert tel3.fallback_triggered is True
    assert tel3.active_model == "fallback-lite"

    # 4. Proactive RPM pacing sleeps between back-to-back requests
    sleeps.clear()
    paced = _FakeModel("paced", [_ok_response("1"), _ok_response("2")])
    tel4 = ResilientLLMTelemetry()
    wrapper4 = ResilientModel(
        paced,
        telemetry=tel4,
        min_request_interval=10.0,
        sleep_fn=fake_sleep,
    )
    asyncio.run(wrapper4.request([], None, ModelRequestParameters()))
    asyncio.run(wrapper4.request([], None, ModelRequestParameters()))
    assert len(sleeps) == 1
    assert sleeps[0] > 9.0

    # 5. Factory returns a valid Pydantic AI Model wrapper
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="google",
        llm_model="gemini-3.5-flash-lite",
        google_api_key="dummy-key",
        llm_fallback_model="gemini-2.5-flash",
    )
    wrapped, factory_tel = create_resilient_llm(settings)
    assert isinstance(wrapped, Model)
    assert factory_tel.active_model == "gemini-3.5-flash-lite"


def test_select_best_resume_and_schema_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)

    # Backend JD -> backend_infra
    backend_ctx = JobContext(
        company="CloudScale Systems",
        role_title="Software Engineering Intern (Backend & Data Infrastructure)",
        key_requirements=["Python", "FastAPI", "PostgreSQL", "Docker"],
        summary="Build SQL query performance APIs.",
    )
    picked_be = select_best_resume(profile, backend_ctx)
    assert picked_be.label == "backend_infra"
    assert picked_be.path.name == "sample_resume.pdf"
    assert picked_be.score > 0

    # ML JD -> ml_ai
    ml_ctx = JobContext(
        company="DeepLabs",
        role_title="Machine Learning Engineer Intern",
        key_requirements=["PyTorch", "NLP", "LLM evaluation"],
        summary="Train deep learning models for text classification.",
    )
    picked_ml = select_best_resume(profile, ml_ctx)
    assert picked_ml.label == "ml_ai"
    assert picked_ml.path.name == "sample_resume_ml.pdf"
    assert picked_ml.score > 0

    # Zero-match JD (also verifies short tag 'ai' does NOT match substring in 'email')
    neutral_ctx = JobContext(
        company="OpsCo",
        role_title="Technical Writer",
        key_requirements=["email communication", "documentation"],
        summary="Maintain manuals.",
    )
    picked_default = select_best_resume(profile, neutral_ctx)
    assert picked_default.label == "backend_infra"  # default=True variant
    assert picked_default.score == 0.0

    # Explicit overrides
    assert select_best_resume(profile, ml_ctx, explicit_label="backend_infra").label == "backend_infra"
    assert select_best_resume(profile, ml_ctx, explicit_label="default").label == "default"
    with pytest.raises(ValueError, match="Unknown resume label"):
        select_best_resume(profile, explicit_label="missing_label")

    # Rejects multiple default=true variants
    raw = json.loads(EXAMPLE_PROFILE_PATH.read_text(encoding="utf-8"))
    raw["files"]["resumes"]["ml_ai"]["default"] = True
    with pytest.raises(ValidationError, match="At most one resume variant"):
        CandidateProfile.model_validate(raw)

    # Backward-compatible single-resume profile (no `resumes` dict)
    pdf = tmp_path / "single.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    raw_single = json.loads(EXAMPLE_PROFILE_PATH.read_text(encoding="utf-8"))
    raw_single["files"] = {"resume_pdf": str(pdf)}
    single_profile = CandidateProfile.model_validate(raw_single)
    picked_single = select_best_resume(single_profile, ml_ctx)
    assert picked_single.label == "default"
    assert picked_single.path == pdf.resolve()


def test_save_job_context_routes_resume_and_respects_cli_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)

    state = AgentRunState()
    tools = build_agent_tools(state, profile=profile, interactive=False, headless=True)
    save_ctx = get_registered_tool(tools, "save_job_context")

    res = asyncio.run(
        save_ctx(
            company="DeepLabs",
            role_title="Machine Learning Intern",
            key_requirements=["PyTorch", "LLM"],
            summary="Build ML pipelines.",
        )
    )
    assert state.selected_resume is not None
    assert state.selected_resume.label == "ml_ai"
    assert "sample_resume_ml.pdf" in (res.extracted_content or "")

    # CLI-locked resume must NOT be overridden by JD routing
    locked_resume = select_best_resume(profile, explicit_label="backend_infra")
    locked_state = AgentRunState(selected_resume=locked_resume)
    locked_tools = build_agent_tools(
        locked_state,
        profile=profile,
        explicit_resume_label="backend_infra",
        interactive=False,
        headless=True,
    )
    save_ctx_locked = get_registered_tool(locked_tools, "save_job_context")
    res_locked = asyncio.run(
        save_ctx_locked(
            company="DeepLabs",
            role_title="Machine Learning Intern",
            key_requirements=["PyTorch", "LLM"],
        )
    )
    assert locked_state.selected_resume is not None
    assert locked_state.selected_resume.label == "backend_infra"
    assert "Locked CLI resume" in (res_locked.extracted_content or "")


def test_sqlite_idempotent_phase4_to_phase5_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_phase4.db"
    conn = sqlite3.connect(str(db_path))
    # Exact Phase 4 schema WITHOUT screenshot_path, retry_count, fallback_used
    conn.execute(
        """
        CREATE TABLE applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_url TEXT NOT NULL,
            canonical_url TEXT NOT NULL,
            company TEXT NOT NULL DEFAULT '',
            role_title TEXT NOT NULL DEFAULT '',
            location TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            resume_path TEXT NOT NULL,
            resume_label TEXT NOT NULL DEFAULT '',
            provider TEXT NOT NULL DEFAULT '',
            model TEXT NOT NULL DEFAULT '',
            steps INTEGER,
            duration_seconds REAL,
            cost_usd REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cache_read_tokens INTEGER,
            requests INTEGER,
            pages_visited INTEGER,
            filled_count INTEGER,
            flagged_count INTEGER,
            intervention_count INTEGER,
            tailored_responses_json TEXT NOT NULL DEFAULT '[]',
            flagged_fields_json TEXT NOT NULL DEFAULT '[]',
            qa_memory_hits_json TEXT NOT NULL DEFAULT '[]',
            job_summary TEXT NOT NULL DEFAULT '',
            report_path TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO applications (raw_url, canonical_url, company, role_title, status, resume_path, created_at, updated_at)
        VALUES ('https://example.com/old', 'https://example.com/old', 'OldCorp', 'SWE Intern', 'submitted', 'old.pdf', '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')
        """
    )
    conn.commit()
    conn.close()

    # Initialize tracker twice to verify idempotency
    tracker = ApplicationTracker(db_path)
    tracker.init_schema()

    old_rec = tracker.get_application(1)
    assert old_rec is not None
    assert old_rec.company == "OldCorp"
    assert old_rec.screenshot_path == ""
    assert old_rec.retry_count == 0
    assert old_rec.fallback_used == 0

    # Insert new Phase 5 row using migrated columns
    rep = ApplicationReport(
        url="https://example.com/new",
        status="ready_for_review",
        resume_uploaded=True,
        stopped_before_submit=True,
        screenshot_path=str(tmp_path / "final_review.png"),
        selected_resume_label="backend_infra",
    )
    meta = RunExecutionMeta(
        provider="google",
        model="gemini-3.5-flash-lite",
        retry_count=2,
        fallback_used=True,
    )
    new_id = tracker.record_run(rep, meta, resume_path=tmp_path / "be.pdf", resume_label="backend_infra")
    new_rec = tracker.get_application(new_id)
    assert new_rec is not None
    assert new_rec.screenshot_path.endswith("final_review.png")
    assert new_rec.retry_count == 2
    assert new_rec.fallback_used == 1
    assert new_rec.resume_label == "backend_infra"


def test_capture_final_screenshot(tmp_path: Path) -> None:
    sample_png = b"\x89PNG\r\n\x1a\nfake-png"

    class FakeBrowser:
        def _cdp(self):
            def call(method: str, **params):
                assert method == "Page.captureScreenshot"
                assert params["format"] == "png"
                assert params["fromSurface"] is True
                return {"data": base64.b64encode(sample_png).decode("ascii")}

            return call

    saved = asyncio.run(_capture_final_screenshot(FakeBrowser(), tmp_path))  # type: ignore[arg-type]
    assert saved == str(tmp_path / "final_review.png")
    assert Path(saved).read_bytes() == sample_png

    class BrokenBrowser:
        def _cdp(self):
            def call(method: str, **params):
                raise RuntimeError("disconnected")

            return call

    assert asyncio.run(_capture_final_screenshot(BrokenBrowser(), tmp_path)) == ""  # type: ignore[arg-type]


def test_prompts_top_level_tool_rule_and_resume_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)

    sys_msg = build_system_message()
    assert "TOP-LEVEL tool calls" in sys_msg
    assert "NEVER invoke them as Python functions inside a `python` REPL block" in sys_msg
    assert "save_job_context" in sys_msg
    assert "never invent an exact calendar day" in sys_msg.lower()
    assert "YYYY-MM-01" in sys_msg
    assert "May 2027" in sys_msg

    task_prompt = build_task_prompt("http://127.0.0.1:9999/", profile, dry_run=True)
    assert "RESUME PDF ROUTING" in task_prompt
    assert "backend_infra" in task_prompt
    assert "ml_ai" in task_prompt
    assert "NEVER inside a `python` REPL block" in task_prompt


def test_cli_profile_commands_and_test_local_qa_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "160")
    runner = CliRunner()

    target_profile = tmp_path / "profile.json"
    res_init = runner.invoke(app, ["profile", "init", "--out", str(target_profile)])
    assert res_init.exit_code == 0, res_init.stdout
    assert target_profile.exists()

    # Refuses overwrite without --force
    res_dup = runner.invoke(app, ["profile", "init", "--out", str(target_profile)])
    assert res_dup.exit_code == 1
    assert "Refusing to overwrite" in res_dup.stdout

    # Overwrites with --force
    res_force = runner.invoke(app, ["profile", "init", "--out", str(target_profile), "--force"])
    assert res_force.exit_code == 0

    res_resumes = runner.invoke(app, ["profile", "resumes", "--profile", str(EXAMPLE_PROFILE_PATH)])
    assert res_resumes.exit_code == 0, res_resumes.stdout
    assert "backend_infra" in res_resumes.stdout
    assert "ml_ai" in res_resumes.stdout

    # Verify test-local isolates QA bank by default, and uses it when --qa-bank is passed
    calls: list[dict[str, Any]] = []

    def fake_run_application(**kwargs):
        calls.append(kwargs)
        rep = ApplicationReport(
            url=kwargs["url"],
            status="ready_for_review",
            resume_uploaded=True,
            stopped_before_submit=True,
        )
        return RunOutcome(report=rep, report_path=tmp_path / "r.json", meta=RunExecutionMeta())

    monkeypatch.setattr("apply_pilot.runner.run_application", fake_run_application)

    res_iso = runner.invoke(app, ["test-local", "--no-interactive"])
    assert res_iso.exit_code == 0, res_iso.stdout
    assert calls[-1]["isolate_qa_bank"] is True
    assert calls[-1]["learn"] is False

    custom_qa = tmp_path / "custom_qa.json"
    res_persisted = runner.invoke(app, ["test-local", "--no-interactive", "--qa-bank", str(custom_qa)])
    assert res_persisted.exit_code == 0, res_persisted.stdout
    assert calls[-1]["isolate_qa_bank"] is False
    assert calls[-1]["qa_bank_path"] == custom_qa


def test_tracker_list_readable_at_80_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    db_path = tmp_path / "tracker_80.db"
    tracker = ApplicationTracker(db_path)
    rep = ApplicationReport(
        url="https://example.com/swe",
        status="ready_for_review",
        resume_uploaded=True,
        stopped_before_submit=True,
        job_context=JobContext(
            company="CloudScale Systems",
            role_title="Software Engineering Intern",
        ),
    )
    meta = RunExecutionMeta(
        provider="google",
        model="gemini-3.5-flash-lite",
        steps=19,
        cost_usd=0.0042,
    )
    tracker.record_run(rep, meta, resume_path=tmp_path / "be.pdf", resume_label="backend_infra")

    runner = CliRunner()
    res = runner.invoke(app, ["tracker", "list", "--db", str(db_path)])
    assert res.exit_code == 0, res.stdout
    assert "CloudScale" in res.stdout
    assert "Software" in res.stdout
    assert "Steps" not in res.stdout
