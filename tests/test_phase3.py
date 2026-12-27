"""Unit tests for Phase 3 features: Q&A memory bank, JD context capture, tailoring, and Phase 2 fixes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from apply_pilot.cli import app
from apply_pilot.config import Settings
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.qa_memory import (
    QAMemoryStore,
    extract_learnable_interventions,
    normalize_field_key,
)
from apply_pilot.schemas import (
    ApplicationReport,
    HumanInterventionLog,
    JobContext,
    QAEntry,
    TailoredResponseLog,
    apply_runtime_state,
    load_profile,
    validate_http_url,
)
from apply_pilot.tools import AgentRunState, build_agent_tools, get_registered_tool

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


def test_qa_bank_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QA_BANK_PATH", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.qa_bank_path == Path("./data/qa_bank.json")


def test_qa_entry_requires_company_for_company_scope() -> None:
    with pytest.raises(ValidationError, match="company is required"):
        QAEntry(
            id="x-1",
            field_key="notice_period",
            question_patterns=["Notice period?"],
            answer="2 weeks",
            scope="company",
            company=None,
            created_at="2026-12-27T00:00:00Z",
            updated_at="2026-12-27T00:00:00Z",
        )


def test_qa_memory_store_crud_precedence_and_cap(tmp_path: Path) -> None:
    bank_path = tmp_path / "nested" / "qa_bank.json"
    store = QAMemoryStore(bank_path)

    # Empty load returns [] cleanly
    assert store.load() == []

    # Upsert global + update existing (deduplicates question pattern, updates answer)
    e1 = store.upsert(
        "Earliest Joining Date",
        "Earliest Joining Date (Required)",
        "2027-05-15",
        scope="global",
    )
    assert e1.field_key == "earliest_joining_date"
    assert normalize_field_key("Earliest Joining Date!") == "earliest_joining_date"

    e1_upd = store.upsert(
        "earliest_joining_date",
        "When can you start?",
        "2027-05-20",
        scope="global",
    )
    assert e1_upd.id == e1.id
    assert e1_upd.answer == "2027-05-20"
    assert e1_upd.question_patterns == ["Earliest Joining Date (Required)", "When can you start?"]

    # Company-scoped entries
    e_cs = store.upsert(
        "earliest_joining_date",
        "Earliest start date for CloudScale?",
        "2027-06-01",
        scope="company",
        company="CloudScale Systems",
    )
    assert e_cs.company == "cloudscale systems"

    store.upsert(
        "earliest_joining_date",
        "Start date at OtherCorp?",
        "2027-07-01",
        scope="company",
        company="OtherCorp",
    )

    # Search with matching company prioritizes company scope and excludes OtherCorp
    matches = store.search("joining date", company="cloudscale systems")
    assert len(matches) == 2
    assert matches[0].scope == "company"
    assert matches[0].answer == "2027-06-01"
    assert matches[1].scope == "global"
    assert matches[1].answer == "2027-05-20"

    # Search without company excludes company-scoped entries
    global_only = store.search("joining date")
    assert len(global_only) == 1
    assert global_only[0].scope == "global"

    # Prompt entry ordering + cap
    store.upsert("notice_period", "Notice period?", "Immediate", scope="global")
    store.upsert("work_hours", "Preferred hours?", "IST overlap", scope="global")
    prompt_entries = store.get_prompt_entries(company="CloudScale Systems", max_entries=2)
    assert len(prompt_entries) == 2
    assert prompt_entries[0].scope == "company"
    assert prompt_entries[1].scope == "global"

    # Atomic JSON file is valid UTF-8 array
    parsed = json.loads(bank_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, list) and len(parsed) == 5

    # Delete by ID then by key
    assert store.delete(e_cs.id) is True
    assert store.delete(e_cs.id) is False
    assert store.delete("notice_period") is True
    assert store.delete("does_not_exist") is False


def test_extract_learnable_interventions_filters_and_keeps_latest() -> None:
    interventions = [
        HumanInterventionLog(
            category="captcha",
            question="Solve CAPTCHA",
            human_response="done",
        ),
        HumanInterventionLog(
            category="login_or_2fa",
            question="Enter OTP",
            human_response="123456",
        ),
        HumanInterventionLog(
            category="custom_widget",
            field_name="Track",
            question="Select option",
            human_response="Backend Engineering",
        ),
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Earliest Joining Date",
            question="Start date?",
            human_response="skip",
        ),
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Notice Period",
            question="Notice?",
            human_response="[unavailable: non-interactive/headless mode]",
        ),
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Current Location",
            question="City?",
            human_response="done",
        ),
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Expected Stipend",
            question="Stipend?",
            human_response="abort",
        ),
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Earliest Joining Date",
            question="Start date (retry)?",
            human_response="2027-03-01",
        ),
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Work Mode",
            question="Hybrid ok?",
            human_response="Yes, hybrid preferred",
        ),
    ]

    learnable = extract_learnable_interventions(interventions)
    assert len(learnable) == 2
    assert learnable[0].field_name == "Earliest Joining Date"
    assert learnable[0].human_response == "2027-03-01"
    assert learnable[1].field_name == "Work Mode"
    assert learnable[1].human_response == "Yes, hybrid preferred"


def test_apply_runtime_state_eliminates_llm_echo_duplicates() -> None:
    llm_report = ApplicationReport(
        url="http://127.0.0.1:8000/",
        status="ready_for_review",
        resume_uploaded=True,
        stopped_before_submit=True,
        human_interventions=[
            HumanInterventionLog(
                category="missing_required_field",
                field_name="Earliest Joining Date",
                question="Exact date?",
                human_response="The human operator provided this exact value: '2027-03-01'.",
            ),
            HumanInterventionLog(
                category="missing_required_field",
                field_name="Earliest Joining Date",
                question="Exact date?",
                human_response="2027-03-01",
            ),
        ],
        qa_memory_hits=["work_mode"],
        tailored_responses=[
            TailoredResponseLog(
                field_name="why_cloudscale",
                question="Why CloudScale?",
                answer="Built QueryPulse with FastAPI and PostgreSQL.",
                grounded_sources=["project:QueryPulse", "skill:FastAPI"],
            )
        ],
    )

    runtime_interventions = [
        HumanInterventionLog(
            category="missing_required_field",
            field_name="Earliest Joining Date",
            question="Exact date?",
            human_response="2027-03-01",
        )
    ]
    runtime_ctx = JobContext(
        company="CloudScale Systems",
        role_title="SWE Intern",
        location="Bengaluru",
        key_requirements=["Python", "FastAPI", "PostgreSQL"],
        summary="Backend & Data Infrastructure internship.",
    )

    final_report = apply_runtime_state(
        llm_report,
        runtime_interventions=runtime_interventions,
        runtime_job_context=runtime_ctx,
        runtime_memory_hits=["earliest_joining_date", "work_mode"],
    )
    assert len(final_report.human_interventions) == 1
    assert final_report.human_interventions[0].human_response == "2027-03-01"
    assert final_report.job_context is not None
    assert final_report.job_context.company == "CloudScale Systems"
    assert final_report.qa_memory_hits == ["earliest_joining_date", "work_mode"]
    assert len(final_report.tailored_responses) == 1

    # Even when runtime list is empty, authoritative overwrite drops hallucinated/echoed entries
    cleared = apply_runtime_state(llm_report, runtime_interventions=[])
    assert cleared.human_interventions == []


def test_save_job_context_and_lookup_qa_memory_tools(tmp_path: Path) -> None:
    store = QAMemoryStore(tmp_path / "qa_bank.json")
    store.upsert(
        "earliest_joining_date",
        "Earliest Joining Date?",
        "2027-05-15",
        scope="global",
    )
    store.upsert(
        "earliest_joining_date",
        "CloudScale start date?",
        "2027-06-01",
        scope="company",
        company="CloudScale Systems",
    )

    state = AgentRunState()
    tools = build_agent_tools(state, qa_store=store, interactive=False, headless=True)
    save_ctx = get_registered_tool(tools, "save_job_context")
    lookup = get_registered_tool(tools, "lookup_qa_memory")

    ctx_res = asyncio.run(
        save_ctx(
            company="CloudScale Systems",
            role_title="Software Engineering Intern",
            location="Bengaluru",
            key_requirements=["Python", "FastAPI", "PostgreSQL"],
            summary="Backend & Data Infra role.",
        )
    )
    assert state.job_context is not None
    assert state.job_context.company == "CloudScale Systems"
    assert "2027-06-01" in (ctx_res.extracted_content or "")

    # Uses saved company automatically when company arg is omitted
    hit_res = asyncio.run(lookup(query="joining date"))
    text = hit_res.extracted_content or ""
    assert "2027-06-01" in text
    assert state.memory_hits == ["earliest_joining_date"]

    miss_res = asyncio.run(lookup(query="favorite planet"))
    assert "No saved Q&A memory entries matched" in (miss_res.extracted_content or "")


def test_validate_http_url() -> None:
    assert validate_http_url("https://example.com/jobs/1") == "https://example.com/jobs/1"
    assert validate_http_url("  http://127.0.0.1:8000/  ") == "http://127.0.0.1:8000/"
    for bad in ("", "ftp://example.com", "javascript:alert(1)", "example.com/job", "http://"):
        with pytest.raises(ValueError, match="Invalid URL"):
            validate_http_url(bad)


def test_phase3_prompts_include_hierarchy_tailoring_memory_and_batching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    store = QAMemoryStore(tmp_path / "qa_bank.json")
    entry = store.upsert(
        "earliest_joining_date",
        "Earliest Joining Date (Required)",
        "2027-05-15",
        scope="global",
    )

    sys_msg = build_system_message()
    assert "1st:" in sys_msg and "profile.json" in sys_msg
    assert "2nd:" in sys_msg and "qa_bank.json" in sys_msg
    assert "3rd:" in sys_msg and "custom_qa" in sys_msg
    assert "save_job_context" in sys_msg
    assert "lookup_qa_memory" in sys_msg
    assert "tailored_responses" in sys_msg
    assert "grounded_sources" in sys_msg
    assert "BATCHING" in sys_msg
    assert "Leave `human_interventions` EMPTY" in sys_msg
    assert "ZERO FABRICATION" in sys_msg

    task_prompt = build_task_prompt(
        "http://127.0.0.1:9999/",
        profile,
        dry_run=True,
        qa_entries=[entry],
    )
    assert "LEARNED Q&A MEMORY BANK" in task_prompt
    assert "earliest_joining_date" in task_prompt
    assert "2027-05-15" in task_prompt
    assert "save_job_context" in task_prompt
    assert "lookup_qa_memory" in task_prompt
    assert "tailored_responses" in task_prompt
    assert "qa_memory_hits" in task_prompt
    assert "leave EMPTY" in task_prompt


def test_cli_qa_commands_and_bad_url_fail_fast(tmp_path: Path) -> None:
    runner = CliRunner()
    qa_file = tmp_path / "qa_bank.json"

    res_add = runner.invoke(
        app,
        [
            "qa",
            "add",
            "--key",
            "Earliest Joining Date",
            "--question",
            "When can you join?",
            "--answer",
            "2027-05-15",
            "--qa-bank",
            str(qa_file),
        ],
    )
    assert res_add.exit_code == 0, res_add.stdout
    assert "earliest_joining_date" in res_add.stdout

    res_add_co = runner.invoke(
        app,
        [
            "qa",
            "add",
            "--key",
            "earliest_joining_date",
            "--question",
            "CloudScale start date?",
            "--answer",
            "2027-06-01",
            "--scope",
            "company",
            "--company",
            "CloudScale Systems",
            "--qa-bank",
            str(qa_file),
        ],
    )
    assert res_add_co.exit_code == 0, res_add_co.stdout

    res_list = runner.invoke(app, ["qa", "list", "--qa-bank", str(qa_file)])
    assert res_list.exit_code == 0
    assert "2027-05-15" in res_list.stdout
    assert "2027-06-01" in res_list.stdout

    res_search = runner.invoke(
        app,
        ["qa", "search", "joining", "--company", "CloudScale Systems", "--qa-bank", str(qa_file)],
    )
    assert res_search.exit_code == 0
    assert "2027-06-01" in res_search.stdout

    res_remove = runner.invoke(
        app,
        ["qa", "remove", "earliest_joining_date", "--qa-bank", str(qa_file)],
    )
    assert res_remove.exit_code == 0

    res_remove_missing = runner.invoke(
        app,
        ["qa", "remove", "earliest_joining_date", "--qa-bank", str(qa_file)],
    )
    assert res_remove_missing.exit_code == 1

    # Fail-fast URL validation with Rich brackets
    res_bad_apply = runner.invoke(app, ["apply", "--url", "not-a-url[test]"])
    assert res_bad_apply.exit_code == 1
    assert "Invalid URL" in res_bad_apply.stdout
    assert "[test]" in res_bad_apply.stdout

    res_bad_login = runner.invoke(app, ["login", "--url", "ftp://example.com[x]"])
    assert res_bad_login.exit_code == 1
    assert "Invalid URL" in res_bad_login.stdout
    assert "[x]" in res_bad_login.stdout
