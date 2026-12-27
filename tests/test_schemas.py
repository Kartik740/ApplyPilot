"""Unit tests for ApplyPilot schemas, configuration, and prompt generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from apply_pilot.config import Settings, load_settings
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.schemas import (
    ApplicationReport,
    CandidateProfile,
    FieldActionLog,
    FlaggedField,
    load_profile,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


def _load_example_dict() -> dict:
    return json.loads(EXAMPLE_PROFILE_PATH.read_text(encoding="utf-8"))


def test_example_profile_loads_and_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    assert profile.personal.first_name == "Aarav"
    assert profile.personal.last_name == "Sharma"
    assert profile.files.resume_pdf.is_absolute()
    assert profile.files.resume_pdf.exists()
    assert profile.files.resume_pdf.suffix.lower() == ".pdf"
    assert profile.work_authorization.willing_to_relocate is True
    # Hallucination trap: stipend/salary intentionally absent from example profile
    dumped = json.dumps(profile.model_dump(mode="json")).lower()
    assert "stipend" not in dumped
    assert "salary" not in dumped


def test_profile_rejects_missing_resume(tmp_path: Path) -> None:
    data = _load_example_dict()
    data["files"]["resume_pdf"] = str(tmp_path / "does_not_exist.pdf")
    with pytest.raises(ValidationError, match="Resume PDF not found"):
        CandidateProfile.model_validate(data)


def test_profile_rejects_non_pdf_resume(tmp_path: Path) -> None:
    txt_file = tmp_path / "resume.txt"
    txt_file.write_text("not a pdf", encoding="utf-8")
    data = _load_example_dict()
    data["files"]["resume_pdf"] = str(txt_file)
    with pytest.raises(ValidationError, match=r"\.pdf"):
        CandidateProfile.model_validate(data)


def test_profile_rejects_invalid_email(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    data = _load_example_dict()
    data["files"]["resume_pdf"] = str(pdf)
    data["personal"]["email"] = "not-an-email"
    with pytest.raises(ValidationError, match="Invalid email"):
        CandidateProfile.model_validate(data)


def test_profile_rejects_bad_education_years_and_gpa(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    data = _load_example_dict()
    data["files"]["resume_pdf"] = str(pdf)
    data["education"][0]["graduation_year"] = 2020
    data["education"][0]["start_year"] = 2023
    with pytest.raises(ValidationError, match="graduation_year"):
        CandidateProfile.model_validate(data)

    data = _load_example_dict()
    data["files"]["resume_pdf"] = str(pdf)
    data["education"][0]["gpa"] = 11.0
    data["education"][0]["gpa_scale"] = 10.0
    with pytest.raises(ValidationError, match="gpa"):
        CandidateProfile.model_validate(data)


def test_profile_rejects_unknown_extra_fields(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    data = _load_example_dict()
    data["files"]["resume_pdf"] = str(pdf)
    data["unexpected_typo_field"] = "oops"
    with pytest.raises(ValidationError):
        CandidateProfile.model_validate(data)


def test_profile_resolves_resume_relative_to_profile_dir(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    data = _load_example_dict()
    data["files"]["resume_pdf"] = "resume.pdf"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(data), encoding="utf-8")

    profile = load_profile(profile_path)
    assert profile.files.resume_pdf == pdf.resolve()


def test_application_report_schema() -> None:
    report = ApplicationReport(
        url="http://127.0.0.1:8000/",
        status="ready_for_review",
        filled_fields=[FieldActionLog(field_name="First Name", value_used="Aarav")],
        flagged_fields=[
            FlaggedField(
                field_name="Expected Monthly Stipend (USD)",
                reason="Not provided in candidate profile.json",
            )
        ],
        resume_uploaded=True,
        stopped_before_submit=True,
        notes="Stopped before Submit Application for human review.",
    )
    assert report.status == "ready_for_review"
    assert report.stopped_before_submit is True
    assert len(report.filled_fields) == 1
    assert len(report.flagged_fields) == 1

    with pytest.raises(ValidationError):
        ApplicationReport(
            url="http://127.0.0.1:8000/",
            status="submitted",  # type: ignore[arg-type]
            resume_uploaded=True,
            stopped_before_submit=False,
        )


def test_config_defaults_and_empty_key_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "ANONYMIZED_TELEMETRY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "BROWSER_USE_API_KEY",
        "MAX_STEPS",
        "ENABLE_JUDGE",
        "HEADLESS",
        "BROWSER_MODE",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None, google_api_key="   ")  # type: ignore[call-arg]
    assert settings.anonymized_telemetry is False
    assert settings.llm_provider == "google"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.google_api_key is None
    assert settings.get_api_key() is None
    assert settings.api_key_env_var() == "GOOGLE_API_KEY"
    assert settings.max_steps == 40
    assert settings.enable_judge is False
    assert settings.headless is False
    assert settings.browser_mode == "chromium"


def test_config_provider_api_key_selection() -> None:
    settings = load_settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key="sk-test-placeholder",
    )
    assert settings.get_api_key() == "sk-test-placeholder"
    assert settings.api_key_env_var() == "OPENAI_API_KEY"


def test_prompts_enforce_hard_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    target_url = "http://127.0.0.1:54321/"

    system_msg = build_system_message()
    assert "STRICTLY FORBIDDEN" in system_msg
    assert "Submit Application" in system_msg
    assert "ZERO HALLUCINATION" in system_msg
    assert "flagged_fields" in system_msg
    assert "2 attempts" in system_msg
    assert "stopped_before_submit=true" in system_msg

    task_prompt = build_task_prompt(target_url, profile, dry_run=True)
    assert target_url in task_prompt
    assert str(profile.files.resume_pdf.resolve()) in task_prompt
    assert "DRY-RUN" in task_prompt
    assert "aarav.sharma.example@example.com" in task_prompt
    assert "2 attempts" in task_prompt
    assert "HARD STOP" in task_prompt
    assert "flagged_fields" in task_prompt
