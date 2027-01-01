"""Unit tests for rate-limit optimization, deterministic form tools, and cooldown-aware model pool."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters

from apply_pilot.config import Settings
from apply_pilot.dom_scripts import is_terminal_submit_label, truncate_json_payload
from apply_pilot.llm_factory import create_resilient_llm
from apply_pilot.llm_resilience import (
    CandidateEntry,
    ResilientLLMTelemetry,
    ResilientModel,
    extract_retry_delay_seconds,
    is_payload_too_large_error,
    is_rate_limit_error,
    is_retryable_llm_error,
    parse_duration_seconds,
)
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.schemas import load_profile
from apply_pilot.tools import AgentRunState, build_agent_tools, get_registered_tool

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


class _FakeError(Exception):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers


class _PoolModel(Model):
    def __init__(self, system_name: str, model_name: str, outcomes: list[Any]) -> None:
        super().__init__()
        self._system = system_name
        self._model_name = model_name
        self._outcomes = list(outcomes)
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
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _ok(text: str = "ok") -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


class _FakeBrowser:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _cdp(self):
        def _call(method: str, **params: Any) -> dict[str, Any]:
            self.calls.append((method, params))
            return self._handler(method, params)

        return _call


def test_fallback_chain_parsing_auto_pace_and_context_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "LLM_MAX_RETRIES",
        "LLM_MIN_REQUEST_INTERVAL_SEC",
        "LLM_AUTO_PACE",
        "AGENT_MAX_CONTEXT_CHARS",
        "LLM_FALLBACK_CHAIN",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="google",
        llm_model="gemini-3.5-flash-lite",
        google_api_key="g-key",
        groq_api_key="gsk-key",
        llm_fallback_chain=(
            "groq|openai/gpt-oss-120b, "
            "openrouter|nvidia/nemotron-3.5-super-vl:free"
        ),
    )
    assert s.parse_fallback_chain() == [
        ("groq", "openai/gpt-oss-120b"),
        ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
    ]
    assert s.llm_max_retries == 2
    assert s.agent_max_context_chars == 48000
    assert s.get_min_request_interval("google") == pytest.approx(4.2)
    assert s.get_min_request_interval("groq") == pytest.approx(6.5)
    assert s.get_min_request_interval("openrouter") == pytest.approx(3.2)

    # Factory skips openrouter because OPENROUTER_API_KEY is missing, keeps google + groq
    wrapped, _ = create_resilient_llm(s)
    assert [(c.provider, c.model_name) for c in wrapped._candidates] == [  # noqa: SLF001
        ("google", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-120b"),
    ]

    # Backward compatibility with LLM_FALLBACK_PROVIDER + LLM_FALLBACK_MODEL
    s_legacy = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
        groq_api_key="gsk-key",
        llm_fallback_provider="google",
        llm_fallback_model="gemini-3.5-flash-lite",
        google_api_key="g-key",
    )
    assert s_legacy.parse_fallback_chain() == [("google", "gemini-3.5-flash-lite")]

    # Invalid chain & invalid AGENT_MAX_CONTEXT_CHARS rejected
    s_bad_chain = Settings(_env_file=None, llm_fallback_chain="groq:missing-pipe")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="provider\\|model"):
        s_bad_chain.parse_fallback_chain()

    with pytest.raises(ValidationError, match="AGENT_MAX_CONTEXT_CHARS"):
        Settings(_env_file=None, agent_max_context_chars=1000)  # type: ignore[call-arg]

    assert Settings(_env_file=None, agent_max_context_chars=0).agent_max_context_chars == 0  # type: ignore[call-arg]


def test_payload_413_and_go_duration_header_parsing() -> None:
    assert parse_duration_seconds("7.66s") == pytest.approx(7.66)
    assert parse_duration_seconds("1m5s") == pytest.approx(65.0)
    assert parse_duration_seconds("1m2.5s") == pytest.approx(62.5)
    assert parse_duration_seconds("500ms") == pytest.approx(0.5)
    assert parse_duration_seconds("bad") is None

    err_413 = _FakeError("Request Entity Too Large", status_code=413)
    assert is_payload_too_large_error(err_413) is True
    assert is_retryable_llm_error(err_413) is False
    assert is_rate_limit_error(err_413) is False

    err_tpm = _FakeError("Request too large for model: Limit 8000, Requested 9500", status_code=429)
    assert is_payload_too_large_error(err_tpm) is True

    http_err = ModelHTTPError(
        429,
        "openai/gpt-oss-120b",
        body="rate limit exceeded",
        headers={"x-ratelimit-reset-tokens": "1m5s"},
    )
    assert extract_retry_delay_seconds(http_err) == pytest.approx(65.0)

    http_err_req = ModelHTTPError(
        429,
        "openai/gpt-oss-120b",
        body="rate limit exceeded",
        headers={"x-ratelimit-reset-requests": "7.66s"},
    )
    assert extract_retry_delay_seconds(http_err_req) == pytest.approx(7.66)


def test_cooldown_aware_pool_fast_failover_413_shortest_wait_and_pacing() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    # 1. Primary 429 with 61s hint (> fast_failover_wait_sec=15s) -> rotates immediately without sleeping 61s
    p1 = _PoolModel(
        "google",
        "gemini-3.5-flash-lite",
        [_FakeError("429 RESOURCE_EXHAUSTED {'retryDelay': '61s'}", status_code=429)],
    )
    p2 = _PoolModel("groq", "openai/gpt-oss-120b", [_ok("from-groq")])
    tel = ResilientLLMTelemetry()
    pool = ResilientModel(
        p1,
        telemetry=tel,
        max_retries=2,
        fast_failover_wait_sec=15.0,
        candidates=[
            CandidateEntry(provider="google", model_name="gemini-3.5-flash-lite", model=p1, min_request_interval=4.2),
            CandidateEntry(provider="groq", model_name="openai/gpt-oss-120b", model=p2, min_request_interval=6.5),
        ],
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    resp = asyncio.run(pool.request([], None, ModelRequestParameters()))
    assert isinstance(resp, ModelResponse)
    assert sleeps == []  # Per-provider pacing did NOT block fresh fallback, and 61s was NOT slept!
    assert tel.rotations == 1
    assert tel.fallback_triggered is True
    assert tel.active_provider == "groq"

    # 2. Primary HTTP 413 -> rotates immediately, marks payload_limited=True, 0 retries
    sleeps.clear()
    now[0] = 0.0
    m_small = _PoolModel("groq", "small-tpm", [_FakeError("Request Entity Too Large", status_code=413)])
    m_large = _PoolModel("google", "gemini-3.5-flash-lite", [_ok("from-large")])
    tel2 = ResilientLLMTelemetry()
    c_small = CandidateEntry(provider="groq", model_name="small-tpm", model=m_small)
    c_large = CandidateEntry(provider="google", model_name="gemini-3.5-flash-lite", model=m_large)
    pool2 = ResilientModel(
        m_small,
        telemetry=tel2,
        max_retries=3,
        candidates=[c_small, c_large],
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    resp2 = asyncio.run(pool2.request([], None, ModelRequestParameters()))
    assert isinstance(resp2, ModelResponse)
    assert c_small.payload_limited is True
    assert tel2.retry_count == 0
    assert tel2.rotations == 1
    assert tel2.active_provider == "google"
    assert sleeps == []

    # 3. Both models hit 429 -> sleeps ONLY shortest cooldown (~5s, NOT 60s) and recovers on primary
    sleeps.clear()
    now[0] = 0.0
    a = _PoolModel(
        "google",
        "model-a",
        [_FakeError("429 {'retryDelay': '5s'}", status_code=429), _ok("recovered-on-a")],
    )
    b = _PoolModel(
        "groq",
        "model-b",
        [_FakeError("429 {'retryDelay': '60s'}", status_code=429)],
    )
    tel3 = ResilientLLMTelemetry()
    pool3 = ResilientModel(
        a,
        telemetry=tel3,
        max_retries=1,
        base_delay=1.0,
        max_wait=65.0,
        fast_failover_wait_sec=2.0,
        candidates=[
            CandidateEntry(provider="google", model_name="model-a", model=a),
            CandidateEntry(provider="groq", model_name="model-b", model=b),
        ],
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    resp3 = asyncio.run(pool3.request([], None, ModelRequestParameters()))
    assert isinstance(resp3, ModelResponse)
    assert len(sleeps) == 1
    assert 4.9 <= sleeps[0] <= 6.0  # Slept shortest cooldown (~5s + jitter), NOT 60s!
    assert tel3.active_model == "model-a"
    assert a.calls == 2
    assert b.calls == 1


def test_deterministic_form_tools_registration_truncation_and_guardrail() -> None:
    def fake_cdp_handler(method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert method == "Runtime.evaluate"
        expr = params["expression"]
        if "JD_SNIPPET" in expr or "INCLUDE_JD" in expr:
            # Return huge payload to verify strict truncation <= max_chars
            return {
                "result": {
                    "value": {
                        "url": "https://jobs.example.com",
                        "title": "Job",
                        "active_stage": "Step 1",
                        "jd_snippet": "A" * 2000,
                        "fields": [
                            {
                                "selector": f"#f{i}",
                                "label": f"Field {i}",
                                "kind": "select",
                                "options": [f"Option {j}" for j in range(25)],
                            }
                            for i in range(30)
                        ],
                    }
                }
            }
        if "ENTRIES" in expr:
            return {"result": {"value": {"filled": [{"selector": "#first_name", "value": "Aarav"}], "already_matched": [], "failed": []}}}
        if "TARGET_TEXT" in expr:
            return {"result": {"value": {"status": "clicked", "text": "Save and Continue", "url": "https://jobs.example.com/step2", "active_stage": "Step 2", "visible_errors": []}}}
        return {"result": {"value": {}}}

    browser = _FakeBrowser(fake_cdp_handler)
    tools = build_agent_tools(AgentRunState(), browser=browser, interactive=False, headless=True)
    assert [f.name for f in tools.functions] == [
        "ask_human",
        "save_job_context",
        "lookup_qa_memory",
        "inspect_page_form",
        "fill_form_fields",
        "click_nav_button",
    ]

    inspect_fn = get_registered_tool(tools, "inspect_page_form")
    fill_fn = get_registered_tool(tools, "fill_form_fields")
    click_fn = get_registered_tool(tools, "click_nav_button")

    # Truncation guard strictly enforces <= max_chars and stays valid JSON
    ins_res = asyncio.run(inspect_fn(include_jd=True, max_chars=900))
    assert ins_res.extracted_content is not None
    assert len(ins_res.extracted_content) <= 900
    parsed = json.loads(ins_res.extracted_content)
    assert parsed.get("truncated") is True

    # Helper directly caps payload too
    assert len(truncate_json_payload({"url": "https://x", "fields": [{"label": "Z" * 500}]}, max_chars=400)) <= 400

    # Batch fill validation
    empty_res = asyncio.run(fill_fn(entries=[]))
    assert "No entries provided" in (empty_res.extracted_content or "")
    fill_res = asyncio.run(fill_fn(entries=[{"selector": "#first_name", "value": "Aarav", "kind": "auto"}]))
    assert "Aarav" in (fill_res.extracted_content or "")

    # Hard programmatic Submit guardrail refuses BEFORE touching CDP
    calls_before = len(browser.calls)
    assert is_terminal_submit_label("Submit Application") is True
    assert is_terminal_submit_label("Confirm & Apply") is True
    assert is_terminal_submit_label("Save and Continue") is False

    blk1 = asyncio.run(click_fn(button_text="Submit Application"))
    blk2 = asyncio.run(click_fn(button_text="Confirm & Apply"))
    assert "BLOCKED: Terminal submit button detected" in (blk1.error or "")
    assert "BLOCKED: Terminal submit button detected" in (blk2.error or "")
    assert len(browser.calls) == calls_before  # Zero CDP calls executed!

    ok_click = asyncio.run(click_fn(button_text="Save and Continue"))
    assert "clicked" in (ok_click.extracted_content or "")
    assert "step2" in (ok_click.extracted_content or "")


def test_prompts_reference_fast_3_step_tool_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    sys_msg = build_system_message()
    assert "inspect_page_form" in sys_msg
    assert "fill_form_fields" in sys_msg
    assert "click_nav_button" in sys_msg
    assert "Do NOT call `screenshot()`" in sys_msg

    task_prompt = build_task_prompt("https://jobs.example.com", profile, dry_run=True)
    assert "3-STEP-PER-STAGE" in task_prompt
    assert "inspect_page_form" in task_prompt
    assert "fill_form_fields" in task_prompt
    assert "click_nav_button" in task_prompt
