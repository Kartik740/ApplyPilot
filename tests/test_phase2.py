"""Unit tests for Phase 2 features: ask_human, browser_mode, multi-page prompts, and report merging."""

from __future__ import annotations

import asyncio
import builtins
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from apply_pilot.config import Settings, load_settings
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.runner import _build_browser, _should_pause_for_review
from apply_pilot.schemas import (
    ApplicationReport,
    HumanInterventionLog,
    load_profile,
    merge_human_interventions,
)
from apply_pilot.tools import build_human_tools, get_registered_tool

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


def test_config_phase2_defaults_and_browser_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LLM_MODEL", "MAX_STEPS", "BROWSER_MODE"):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.max_steps == 40
    assert settings.browser_mode == "chromium"

    chrome_settings = load_settings(_env_file=None, browser_mode="chrome")
    assert chrome_settings.browser_mode == "chrome"

    with pytest.raises(ValidationError):
        load_settings(_env_file=None, browser_mode="firefox")


def test_build_browser_chrome_omits_user_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[tuple, dict]] = []

    class FakeBrowser:
        def __init__(self, *args, **kwargs):
            captured.append((args, kwargs))

    monkeypatch.setattr("apply_pilot.runner.Browser", FakeBrowser)

    _build_browser("chrome", browser_profile_dir=tmp_path / "prof", headless=False)
    assert len(captured) == 1
    args, kwargs = captured[0]
    assert args == ("chrome",)
    assert kwargs == {"keep_alive": True}
    assert "user_data_dir" not in kwargs
    assert "headless" not in kwargs

    _build_browser("chromium", browser_profile_dir=tmp_path / "prof2", headless=True)
    args2, kwargs2 = captured[1]
    assert args2 == ("chromium",)
    assert kwargs2["headless"] is True
    assert kwargs2["keep_alive"] is True
    assert kwargs2["user_data_dir"] == (tmp_path / "prof2").resolve()


def test_should_pause_for_review_skips_step_zero() -> None:
    settings = Settings(_env_file=None, headless=False)  # type: ignore[call-arg]
    assert _should_pause_for_review(settings, wait_for_human=True, result=SimpleNamespace(steps=0)) is False
    assert _should_pause_for_review(settings, wait_for_human=True, result=SimpleNamespace(steps=3)) is True
    assert _should_pause_for_review(settings, wait_for_human=False, result=SimpleNamespace(steps=3)) is False

    headless_settings = Settings(_env_file=None, headless=True)  # type: ignore[call-arg]
    assert (
        _should_pause_for_review(
            headless_settings, wait_for_human=True, result=SimpleNamespace(steps=3)
        )
        is False
    )


def test_ask_human_non_interactive_never_calls_input(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_input(_prompt: str = "") -> str:
        raise AssertionError("input() must never be called in non-interactive mode")

    monkeypatch.setattr(builtins, "input", fail_input)

    interventions: list[HumanInterventionLog] = []
    tools = build_human_tools(interventions, interactive=False, headless=False)
    ask_human = get_registered_tool(tools, "ask_human")

    res = asyncio.run(
        ask_human(
            category="missing_required_field",
            question="What is your earliest joining date?",
            field_name="Earliest Joining Date (Required)",
        )
    )
    assert "No human operator is available" in (res.extracted_content or "")
    assert "blocked_auth_or_captcha" in (res.extracted_content or "")
    assert len(interventions) == 1
    assert interventions[0].human_response == "[unavailable: non-interactive/headless mode]"


def test_ask_human_headless_never_calls_input(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_input(_prompt: str = "") -> str:
        raise AssertionError("input() must never be called in headless mode")

    monkeypatch.setattr(builtins, "input", fail_input)

    interventions: list[HumanInterventionLog] = []
    tools = build_human_tools(interventions, interactive=True, headless=True)
    ask_human = get_registered_tool(tools, "ask_human")

    res = asyncio.run(ask_human(category="captcha", question="Solve CAPTCHA"))
    assert "No human operator is available" in (res.extracted_content or "")
    assert len(interventions) == 1


@pytest.mark.parametrize(
    ("raw_reply", "expected_logged", "expected_snippet"),
    [
        ("25000 INR", "25000 INR", "25000 INR"),
        ("", "done", "resolved the blocker directly in Chrome"),
        ("done", "done", "resolved the blocker directly in Chrome"),
        ("skip", "skip", "SKIP this field"),
        ("abort", "abort", "ABORT this run"),
    ],
)
def test_ask_human_interactive_responses(
    monkeypatch: pytest.MonkeyPatch,
    raw_reply: str,
    expected_logged: str,
    expected_snippet: str,
) -> None:
    monkeypatch.setattr(builtins, "input", lambda _prompt="": raw_reply)

    interventions: list[HumanInterventionLog] = []
    tools = build_human_tools(interventions, interactive=True, headless=False)
    ask_human = get_registered_tool(tools, "ask_human")

    res = asyncio.run(
        ask_human(
            category="missing_required_field",
            question="Provide value",
            field_name="Earliest Joining Date",
        )
    )
    assert expected_snippet in (res.extracted_content or "")
    assert len(interventions) == 1
    assert interventions[0].category == "missing_required_field"
    assert interventions[0].field_name == "Earliest Joining Date"
    assert interventions[0].human_response == expected_logged


def test_ask_human_eof_aborts_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_eof(_prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr(builtins, "input", raise_eof)

    interventions: list[HumanInterventionLog] = []
    tools = build_human_tools(interventions, interactive=True, headless=False)
    ask_human = get_registered_tool(tools, "ask_human")

    res = asyncio.run(ask_human(category="login_or_2fa", question="Complete 2FA"))
    assert "blocked_auth_or_captcha" in (res.extracted_content or "")
    assert len(interventions) == 1
    assert interventions[0].human_response == "abort"


def test_application_report_defaults_and_intervention_merging() -> None:
    # Backward compatibility: Phase 1 payload without Phase 2 fields still validates
    report = ApplicationReport(
        url="http://127.0.0.1:8000/",
        status="ready_for_review",
        resume_uploaded=True,
        stopped_before_submit=True,
    )
    assert report.pages_visited == 1
    assert report.current_stage == ""
    assert report.human_interventions == []

    captured = [
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Earliest Joining Date",
            question="Exact date?",
            human_response="15 May 2027",
        )
    ]
    report_with_echo = report.model_copy(
        update={
            "pages_visited": 4,
            "current_stage": "Review & Submit",
            "human_interventions": [
                # Duplicate of captured (different whitespace/case) -> deduplicated
                HumanInterventionLog(
                    category="missing_required_field",
                    field_name="earliest joining date",
                    question="Exact date?",
                    human_response="15 May 2027",
                ),
                # Extra distinct entry -> preserved
                HumanInterventionLog(
                    category="custom_widget",
                    field_name="Primary Track",
                    question="Confirm selection",
                    human_response="done",
                ),
            ],
        }
    )
    merged = merge_human_interventions(report_with_echo, captured)
    assert merged.pages_visited == 4
    assert merged.current_stage == "Review & Submit"
    # Authoritative mode (default): deterministic runtime list replaces LLM-echoed entries
    assert len(merged.human_interventions) == 1
    assert merged.human_interventions[0].human_response == "15 May 2027"

    merged_non_auth = merge_human_interventions(report_with_echo, captured, authoritative=False)
    assert len(merged_non_auth.human_interventions) == 2
    assert merged_non_auth.human_interventions[1].category == "custom_widget"


def test_phase2_prompt_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)

    sys_msg = build_system_message()
    assert "Apply for this Job" in sys_msg
    assert "Save and Continue" in sys_msg
    assert "Submit Application" in sys_msg
    assert "simply labeled \"Apply\"" in sys_msg
    assert "ask_human" in sys_msg
    assert "el.value" in sys_msg
    assert "HTMLInputElement.prototype" in sys_msg
    assert "iframe" in sys_msg
    assert "finish_from_repl" in sys_msg

    task_prompt = build_task_prompt("http://127.0.0.1:9999/", profile, dry_run=True)
    assert "pages_visited" in task_prompt
    assert "current_stage" in task_prompt
    assert "human_interventions" in task_prompt
    assert "role=\"combobox\"" in task_prompt
    assert "ask_human" in task_prompt
    assert "finish_from_repl" in task_prompt
