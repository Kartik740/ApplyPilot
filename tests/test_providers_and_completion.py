"""Unit tests for multi-provider switching, vision-to-text 400 fallback, and deterministic completion guard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from typer.testing import CliRunner

from apply_pilot.cli import app
from apply_pilot.config import Settings
from apply_pilot.llm_factory import create_raw_llm, create_resilient_llm
from apply_pilot.llm_resilience import (
    IMAGE_OMITTED_PLACEHOLDER,
    ResilientLLMTelemetry,
    ResilientModel,
    is_rate_limit_error,
    is_retryable_llm_error,
    is_vision_400_error,
    messages_contain_images,
    strip_images_from_messages,
)
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.runner import (
    DOMCompletionAudit,
    RunOutcome,
    _audit_completion_state,
    _extract_report,
    _prompt_status_confirmation,
)
from apply_pilot.schemas import ApplicationReport, JobContext, RunExecutionMeta, load_profile
from apply_pilot.tracker import ApplicationTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


class _FakeHTTPError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _RecordingModel(Model):
    def __init__(self, system_name: str, model_name: str, outcomes: list[Any]) -> None:
        super().__init__()
        self._system = system_name
        self._model_name = model_name
        self._outcomes = list(outcomes)
        self.seen_messages: list[list[Any]] = []
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return self._system

    async def request(
        self,
        messages: list[Any],
        model_settings: Any,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.calls += 1
        self.seen_messages.append(messages)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[Any],
        model_settings: Any,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self.calls += 1
        self.seen_messages.append(messages)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        yield outcome


def _ok_resp(text: str = "ok") -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


def _image_messages() -> list[Any]:
    png = BinaryContent(data=b"\x89PNG\r\n\x1a\nfake", media_type="image/png")
    return [
        ModelRequest(parts=[UserPromptPart(content=["Inspect page", png])]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="python",
                    content=[ImageUrl(url="https://example.com/shot.png")],
                    tool_call_id="tc-1",
                )
            ]
        ),
    ]


def test_multi_provider_config_and_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # OpenRouter default base URL + SecretStr hidden from repr + :free slug
    or_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openrouter",
        llm_model="meta-llama/llama-3.3-70b-instruct:free",
        openrouter_api_key="sk-or-secret",
        llm_fallback_provider="google",
        llm_fallback_model="gemini-3.5-flash-lite",
        google_api_key="g-secret",
    )
    assert "sk-or-secret" not in repr(or_settings)
    assert or_settings.get_base_url("openrouter") == "https://openrouter.ai/api/v1"
    assert or_settings.get_api_key("openrouter") == "sk-or-secret"
    assert or_settings.effective_fallback_provider() == "google"
    or_chat = create_raw_llm(or_settings)
    or_pm = or_chat.pydantic_model()
    assert or_pm.model_name == "meta-llama/llama-3.3-70b-instruct:free"
    assert "openrouter.ai/api/v1" in str(or_pm.base_url)

    # Groq default base URL + LLM_BASE_URL override only applies to primary provider
    groq_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
        groq_api_key="gsk-secret",
        llm_base_url="https://custom.groq.local/v1",
        llm_fallback_provider="openrouter",
        llm_fallback_model="meta-llama/llama-3.3-70b-instruct:free",
        openrouter_api_key="sk-or-secret",
    )
    assert groq_settings.get_base_url("groq") == "https://custom.groq.local/v1"
    assert groq_settings.get_base_url("openrouter") == "https://openrouter.ai/api/v1"
    assert "gsk-secret" not in repr(groq_settings)

    # openai_compatible requires LLM_BASE_URL and its API key
    compat_missing_url = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openai_compatible",
        llm_model="qwen2.5:14b",
        openai_compatible_api_key="ollama",
    )
    with pytest.raises(ValueError, match="Missing LLM_BASE_URL"):
        create_raw_llm(compat_missing_url)

    compat_missing_key = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openai_compatible",
        llm_model="qwen2.5:14b",
        llm_base_url="http://localhost:11434/v1",
    )
    with pytest.raises(ValueError, match="OPENAI_COMPATIBLE_API_KEY"):
        create_raw_llm(compat_missing_key)

    # CLI flags pass provider/model/fallback overrides cleanly
    captured: list[Settings] = []

    def fake_run_application(*, settings: Settings, url: str, **kwargs: Any) -> RunOutcome:
        captured.append(settings)
        rep = ApplicationReport(
            url=url,
            status="ready_for_review",
            resume_uploaded=True,
            stopped_before_submit=True,
        )
        return RunOutcome(report=rep, report_path=Path("r.json"), meta=RunExecutionMeta())

    monkeypatch.setattr("apply_pilot.runner.run_application", fake_run_application)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "test-local",
            "--no-interactive",
            "--provider",
            "groq",
            "--model",
            "llama-3.3-70b-versatile",
            "--fallback-provider",
            "google",
            "--fallback-model",
            "gemini-3.5-flash-lite",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert captured[-1].llm_provider == "groq"
    assert captured[-1].llm_model == "llama-3.3-70b-versatile"
    assert captured[-1].llm_fallback_provider == "google"
    assert captured[-1].llm_fallback_model == "gemini-3.5-flash-lite"


def test_openrouter_and_groq_error_classification() -> None:
    assert is_rate_limit_error(_FakeHTTPError("rate_limit_exceeded: tokens per minute", 429)) is True
    assert is_retryable_llm_error(_FakeHTTPError("temporarily rate-limited", 429)) is True
    assert is_retryable_llm_error(_FakeHTTPError("Provider returned error", 502)) is True
    assert is_retryable_llm_error(_FakeHTTPError("No endpoints found for model", 404)) is False
    assert is_retryable_llm_error(_FakeHTTPError("Invalid API key", 401)) is False
    assert is_vision_400_error(_FakeHTTPError("Image input not supported", 400), had_images=True) is True
    assert is_vision_400_error(_FakeHTTPError("Image input not supported", 400), had_images=False) is False


def test_cross_provider_fallback_updates_active_provider_and_model() -> None:
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    primary = _RecordingModel(
        "groq",
        "llama-3.3-70b-versatile",
        [
            _FakeHTTPError("rate_limit_exceeded: tokens per minute", 429),
            _FakeHTTPError("rate_limit_exceeded: tokens per minute", 429),
        ],
    )
    fallback = _RecordingModel("google", "gemini-3.5-flash-lite", [_ok_resp("from-google")])
    tel = ResilientLLMTelemetry()
    wrapper = ResilientModel(
        primary,
        provider_name="groq",
        telemetry=tel,
        max_retries=1,
        base_delay=0.1,
        fallback_factory=lambda: ("google", fallback),
        sleep_fn=fake_sleep,
    )
    resp = asyncio.run(wrapper.request([], None, ModelRequestParameters()))
    assert isinstance(resp, ModelResponse)
    assert tel.fallback_triggered is True
    assert tel.active_provider == "google"
    assert tel.active_model == "gemini-3.5-flash-lite"
    assert tel.retry_count == 1

    # Also check factory wires cross-provider fallback cleanly
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openrouter",
        llm_model="meta-llama/llama-3.3-70b-instruct:free",
        openrouter_api_key="sk-or-dummy",
        llm_fallback_provider="google",
        llm_fallback_model="gemini-3.5-flash-lite",
        google_api_key="g-dummy",
    )
    wrapped, factory_tel = create_resilient_llm(settings)
    assert isinstance(wrapped, ResilientModel)
    assert factory_tel.active_provider == "openrouter"
    assert wrapped.fallback_factory is not None


def test_vision_to_text_400_fallback_and_latched_stripping() -> None:
    original = _image_messages()
    assert messages_contain_images(original) is True
    stripped, count = strip_images_from_messages(original)
    assert count == 2
    assert messages_contain_images(stripped) is False
    # Original objects are NOT mutated
    assert messages_contain_images(original) is True
    # Content lists are never empty and contain placeholder text
    assert IMAGE_OMITTED_PLACEHOLDER in stripped[0].parts[0].content
    assert IMAGE_OMITTED_PLACEHOLDER in stripped[1].parts[0].content

    # 1. HTTP 400 on image request retries immediately as text-only, latches for 2nd call
    primary = _RecordingModel(
        "openrouter",
        "text-only:free",
        [
            _FakeHTTPError("Image input not supported for this model", status_code=400),
            _ok_resp("step-1-ok"),
            _ok_resp("step-2-ok"),
        ],
    )
    tel = ResilientLLMTelemetry()
    wrapper = ResilientModel(primary, provider_name="openrouter", telemetry=tel, max_retries=2)
    r1 = asyncio.run(wrapper.request(original, None, ModelRequestParameters()))
    r2 = asyncio.run(wrapper.request(original, None, ModelRequestParameters()))
    assert isinstance(r1, ModelResponse) and isinstance(r2, ModelResponse)
    assert primary.calls == 3
    assert tel.retry_count == 0
    assert tel.vision_fallback_triggered is True
    assert tel.stripped_image_count == 4
    assert messages_contain_images(primary.seen_messages[0]) is True
    assert messages_contain_images(primary.seen_messages[1]) is False
    assert messages_contain_images(primary.seen_messages[2]) is False

    # 2. HTTP 400 on text-only request re-raises immediately without vision fallback
    text_only_msgs = [ModelRequest(parts=[UserPromptPart(content="hello")])]
    bad_text_model = _RecordingModel(
        "openrouter",
        "other-model",
        [_FakeHTTPError("Malformed JSON schema", status_code=400)],
    )
    tel2 = ResilientLLMTelemetry()
    wrapper2 = ResilientModel(bad_text_model, provider_name="openrouter", telemetry=tel2)
    with pytest.raises(_FakeHTTPError, match="Malformed JSON schema"):
        asyncio.run(wrapper2.request(text_only_msgs, None, ModelRequestParameters()))
    assert bad_text_model.calls == 1
    assert tel2.vision_fallback_triggered is False

    # 3. Switching to a different fallback (provider, model) keeps vision enabled for fallback
    primary_no_vision = _RecordingModel(
        "groq",
        "text-only-groq",
        [
            _FakeHTTPError("Image input not supported", status_code=400),
            _FakeHTTPError("rate_limit_exceeded", status_code=429),
        ],
    )
    vision_fallback = _RecordingModel("google", "gemini-3.5-flash-lite", [_ok_resp("vision-ok")])
    tel3 = ResilientLLMTelemetry()
    wrapper3 = ResilientModel(
        primary_no_vision,
        provider_name="groq",
        telemetry=tel3,
        max_retries=0,
        fallback_factory=lambda: ("google", vision_fallback),
    )
    r3 = asyncio.run(wrapper3.request(original, None, ModelRequestParameters()))
    assert isinstance(r3, ModelResponse)
    assert tel3.vision_fallback_triggered is True
    assert tel3.fallback_triggered is True
    assert messages_contain_images(vision_fallback.seen_messages[0]) is True

    # 4. request_stream() also intercepts vision 400 cleanly
    stream_model = _RecordingModel(
        "openrouter",
        "stream-text-only:free",
        [
            _FakeHTTPError("Image input not supported", status_code=400),
            object(),  # fake opened StreamedResponse placeholder
        ],
    )
    tel4 = ResilientLLMTelemetry()
    wrapper4 = ResilientModel(stream_model, provider_name="openrouter", telemetry=tel4)

    async def _run_stream() -> Any:
        async with wrapper4.request_stream(original, None, ModelRequestParameters()) as s:
            return s

    assert asyncio.run(_run_stream()) is not None
    assert stream_model.calls == 2
    assert tel4.vision_fallback_triggered is True
    assert messages_contain_images(stream_model.seen_messages[1]) is False


def test_audit_completion_state_downgrades_premature_ready_for_review() -> None:
    # 1. Step 81/80 on Education with forward nav and no Submit -> incomplete (max_steps_reached)
    rep1 = ApplicationReport(
        url="https://jobs.example.com/apply",
        status="ready_for_review",
        resume_uploaded=True,
        stopped_before_submit=True,
        current_stage="Education",
        reached_final_review=True,
    )
    audit_mid = DOMCompletionAudit(
        has_terminal_submit=False,
        has_forward_nav=True,
        stepper_has_remaining=True,
        remaining_stepper_labels=["Work History", "Review & Submit"],
    )
    out1 = _audit_completion_state(audit_mid, rep1, steps=81, max_steps=80)
    assert out1.status == "incomplete"
    assert out1.reached_final_review is False
    assert out1.stop_reason == "max_steps_reached"
    assert out1.remaining_stages == ["Work History", "Review & Submit"]
    assert "Verification Guard" in out1.notes

    # 2. Step 15/40 on intermediate page -> incomplete (incomplete_navigation)
    out2 = _audit_completion_state(audit_mid, rep1, steps=15, max_steps=40)
    assert out2.status == "incomplete"
    assert out2.stop_reason == "incomplete_navigation"

    # 3. Single-page / Stage 3 Review page with terminal Submit -> stays ready_for_review
    rep_final = ApplicationReport(
        url="http://127.0.0.1:8000/",
        status="ready_for_review",
        resume_uploaded=True,
        stopped_before_submit=True,
        current_stage="Review & Submit",
        reached_final_review=False,
    )
    audit_final = DOMCompletionAudit(
        has_terminal_submit=True,
        has_forward_nav=False,
        stepper_has_remaining=False,
    )
    out3 = _audit_completion_state(audit_final, rep_final, steps=12, max_steps=40)
    assert out3.status == "ready_for_review"
    assert out3.reached_final_review is True
    assert out3.stop_reason == "reached_final_review"


def test_prompts_and_tracker_incomplete_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("COLUMNS", "80")
    profile = load_profile(EXAMPLE_PROFILE_PATH)

    sys_msg = build_system_message()
    assert "CHECK AUTOFILLED VALUES FIRST" in sys_msg
    assert "HARD 2-ATTEMPT COMBOBOX" in sys_msg
    assert "incomplete" in sys_msg
    assert "reached_final_review" in sys_msg
    assert "remaining_stages" in sys_msg

    task_prompt = build_task_prompt("https://jobs.example.com", profile, dry_run=True)
    assert "reached_final_review" in task_prompt
    assert "remaining_stages" in task_prompt
    assert "stop_reason" in task_prompt

    db_path = tmp_path / "inc.db"
    tracker = ApplicationTracker(db_path)
    app_id = tracker.record_run(
        ApplicationReport(
            url="https://jobs.example.com/1",
            status="incomplete",
            resume_uploaded=True,
            stopped_before_submit=True,
            current_stage="Education",
            reached_final_review=False,
            remaining_stages=["Review & Submit"],
            stop_reason="max_steps_reached",
            job_context=JobContext(company="CloudScale Systems", role_title="SWE Intern"),
        ),
        RunExecutionMeta(
            provider="google",
            model="gemini-3.5-flash-lite",
            steps=40,
            vision_fallback_used=True,
        ),
        resume_path=tmp_path / "r.pdf",
        resume_label="backend_infra",
    )
    runner = CliRunner()
    res_list = runner.invoke(app, ["tracker", "list", "--db", str(db_path)])
    assert res_list.exit_code == 0, res_list.stdout
    assert "CloudScale" in res_list.stdout
    assert "SWE Intern" in res_list.stdout
    assert "incomplet" in res_list.stdout

    res_mark = runner.invoke(app, ["tracker", "mark", str(app_id), "incomplete", "--db", str(db_path)])
    assert res_mark.exit_code == 0

    res_stats = runner.invoke(app, ["tracker", "stats", "--db", str(db_path)])
    assert res_stats.exit_code == 0
    assert "incomplete" in res_stats.stdout


def test_extract_report_max_steps_maps_to_incomplete_and_keeps_real_failures() -> None:
    from types import SimpleNamespace

    # status='max_steps' -> incomplete
    r_max = _extract_report(
        "http://127.0.0.1:8000/",
        SimpleNamespace(status="max_steps", error=None, partial=None, steps=5, structured_output=None, final_result=lambda: None),
        max_steps=5,
    )
    assert r_max.status == "incomplete"
    assert r_max.reached_final_review is False
    assert r_max.stop_reason == "max_steps_reached"

    # DOM audit still appends remaining_stages onto already-incomplete fallback report
    audited = _audit_completion_state(
        DOMCompletionAudit(
            has_terminal_submit=False,
            has_forward_nav=True,
            stepper_has_remaining=True,
            remaining_stepper_labels=["3. Experience & Resume", "4. Review & Submit"],
        ),
        r_max,
        steps=5,
        max_steps=5,
    )
    assert audited.status == "incomplete"
    assert audited.stop_reason == "max_steps_reached"
    assert audited.remaining_stages == ["3. Experience & Resume", "4. Review & Submit"]

    # UsageLimitExceeded -> incomplete
    r_limit = _extract_report(
        "http://127.0.0.1:8000/",
        SimpleNamespace(
            status="error",
            error="UsageLimitExceeded: request_limit of 5 exceeded",
            partial=None,
            steps=5,
            structured_output=None,
            final_result=lambda: None,
        ),
        max_steps=5,
    )
    assert r_limit.status == "incomplete"
    assert r_limit.stop_reason == "max_steps_reached"

    # Genuine auth/404 failure stays failed
    r_auth = _extract_report(
        "http://127.0.0.1:8000/",
        SimpleNamespace(
            status="error",
            error="HTTP 401 Invalid API key",
            partial=None,
            steps=1,
            structured_output=None,
            final_result=lambda: None,
        ),
        max_steps=5,
    )
    assert r_auth.status == "failed"
    assert r_auth.stop_reason == "failed"


@pytest.mark.parametrize(
    ("report_status", "expected_default", "expected_code"),
    [
        ("ready_for_review", "ready_for_review", "r"),
        ("incomplete", "incomplete", "i"),
        ("failed", "failed", "f"),
        ("blocked_auth_or_captcha", "failed", "f"),
    ],
)
def test_prompt_status_confirmation_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report_status: str,
    expected_default: str,
    expected_code: str,
) -> None:
    import builtins

    seen_prompts: list[str] = []

    def fake_input(prompt: str = "") -> str:
        seen_prompts.append(prompt)
        return ""

    monkeypatch.setattr(builtins, "input", fake_input)

    db_path = tmp_path / f"status_{report_status}.db"
    tracker = ApplicationTracker(db_path)
    app_id = tracker.record_run(
        ApplicationReport(
            url="http://127.0.0.1:8000/",
            status=report_status,  # type: ignore[arg-type]
            resume_uploaded=False,
            stopped_before_submit=True,
        ),
        RunExecutionMeta(provider="google", model="gemini-3.5-flash-lite", steps=5),
        resume_path=tmp_path / "r.pdf",
    )
    chosen = asyncio.run(_prompt_status_confirmation(tracker, app_id, report_status))
    assert chosen == expected_default
    assert f"(default: {expected_code})" in seen_prompts[0]
    rec = tracker.get_application(app_id)
    assert rec is not None and rec.status == expected_default
