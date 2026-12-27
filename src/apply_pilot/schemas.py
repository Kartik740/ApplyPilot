"""Strict Pydantic v2 schemas for candidate profiles and application audit reports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationInfo,
    field_validator,
    model_validator,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PersonalInfo(_StrictModel):
    full_name: str = Field(min_length=1)
    first_name: str = Field(min_length=1)
    last_name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    phone: str = Field(min_length=5)
    city: str = Field(min_length=1)
    state: str = Field(min_length=1)
    country: str = Field(min_length=1)
    linkedin_url: HttpUrl | None = None
    github_url: HttpUrl | None = None
    portfolio_url: HttpUrl | None = None

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        if not _EMAIL_RE.match(value):
            raise ValueError(f"Invalid email address: {value!r}")
        return value


class EducationEntry(_StrictModel):
    institution: str = Field(min_length=1)
    degree: str = Field(min_length=1)
    major: str = Field(min_length=1)
    start_year: int = Field(ge=1950, le=2100)
    graduation_year: int = Field(ge=1950, le=2100)
    gpa: float | None = Field(default=None, ge=0.0)
    gpa_scale: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_dates_and_gpa(self) -> EducationEntry:
        if self.graduation_year < self.start_year:
            raise ValueError(
                f"graduation_year ({self.graduation_year}) cannot be before start_year ({self.start_year})"
            )
        if self.gpa is not None and self.gpa_scale is not None and self.gpa > self.gpa_scale:
            raise ValueError(f"gpa ({self.gpa}) cannot exceed gpa_scale ({self.gpa_scale})")
        return self


class ExperienceEntry(_StrictModel):
    company: str = Field(min_length=1)
    role: str = Field(min_length=1)
    start_date: str = Field(min_length=1)
    end_date: str = Field(min_length=1)
    highlights: list[str] = Field(default_factory=list)


class ProjectEntry(_StrictModel):
    name: str = Field(min_length=1)
    tech_stack: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    url: HttpUrl | None = None


class WorkAuthorization(_StrictModel):
    authorized_country: str = Field(min_length=1)
    requires_sponsorship: bool
    willing_to_relocate: bool
    availability: str = Field(min_length=1)


class CandidateFiles(_StrictModel):
    resume_pdf: Path

    @field_validator("resume_pdf")
    @classmethod
    def _validate_resume_pdf(cls, value: Path, info: ValidationInfo) -> Path:
        expanded = value.expanduser()
        if expanded.is_absolute():
            resolved = expanded.resolve()
        else:
            candidate = expanded.resolve()
            if not candidate.exists() and info.context and "base_dir" in info.context:
                base_dir = Path(info.context["base_dir"])
                alt = (base_dir / expanded).resolve()
                resolved = alt if alt.exists() else candidate
            else:
                resolved = candidate

        if not resolved.exists() or not resolved.is_file():
            raise ValueError(f"Resume PDF not found at resolved path: {resolved}")
        if resolved.suffix.lower() != ".pdf":
            raise ValueError(f"Resume file must be a .pdf file, got: {resolved.name}")
        return resolved


class CandidateProfile(_StrictModel):
    """Sole source of truth for candidate facts used during form filling."""

    personal: PersonalInfo
    education: list[EducationEntry] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    work_authorization: WorkAuthorization
    files: CandidateFiles
    custom_qa: dict[str, str] = Field(default_factory=dict)


class FieldActionLog(BaseModel):
    """Record of a form field filled by the agent."""

    field_name: str
    value_used: str


class FlaggedField(BaseModel):
    """Record of a form field intentionally skipped and flagged for human review."""

    field_name: str
    reason: str


InterventionCategory = Literal[
    "captcha",
    "login_or_2fa",
    "missing_required_field",
    "custom_widget",
    "other",
]


class HumanInterventionLog(BaseModel):
    """Record of an interactive escalation requested via the ask_human tool."""

    category: InterventionCategory
    field_name: str | None = None
    question: str
    human_response: str


class ApplicationReport(BaseModel):
    """Structured audit report returned by the browser-use Agent."""

    url: str
    status: Literal["ready_for_review", "blocked_auth_or_captcha", "failed"]
    filled_fields: list[FieldActionLog] = Field(default_factory=list)
    flagged_fields: list[FlaggedField] = Field(default_factory=list)
    resume_uploaded: bool
    stopped_before_submit: bool
    notes: str = ""
    pages_visited: int = 1
    current_stage: str = ""
    human_interventions: list[HumanInterventionLog] = Field(default_factory=list)


def merge_human_interventions(
    report: ApplicationReport,
    captured: list[HumanInterventionLog],
) -> ApplicationReport:
    """Merge runtime-captured ask_human logs into an ApplicationReport without losing or duplicating entries."""
    merged: list[HumanInterventionLog] = list(captured)
    seen = {
        (
            item.category,
            (item.field_name or "").strip().lower(),
            item.question.strip().lower(),
            item.human_response.strip().lower(),
        )
        for item in merged
    }
    for item in report.human_interventions:
        key = (
            item.category,
            (item.field_name or "").strip().lower(),
            item.question.strip().lower(),
            item.human_response.strip().lower(),
        )
        if key not in seen:
            merged.append(item)
            seen.add(key)
    return report.model_copy(update={"human_interventions": merged})


def load_profile(profile_path: Path) -> CandidateProfile:
    """Read and strictly validate a candidate profile JSON file."""
    resolved_path = profile_path.expanduser().resolve()
    if not resolved_path.exists() or not resolved_path.is_file():
        raise FileNotFoundError(
            f"Candidate profile JSON not found at: {resolved_path}. "
            "Copy data/profile.example.json to data/profile.json or pass --profile PATH."
        )

    try:
        raw_data = json.loads(resolved_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in profile file {resolved_path}: {exc}") from exc

    return CandidateProfile.model_validate(
        raw_data,
        context={"base_dir": resolved_path.parent},
    )
