"""Strict Pydantic v2 schemas for candidate profiles and application audit reports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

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
_RESUME_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _resolve_and_validate_pdf(value: Path, info: ValidationInfo) -> Path:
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


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PersonalInfo(_StrictModel):
    full_name: str = Field(min_length=1)
    first_name: str = Field(min_length=1)
    last_name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    phone: str = Field(min_length=5)
    address: str = ""
    gender: str = ""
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


class ResumeVariant(_StrictModel):
    """Named resume PDF variant used by multi-resume JD routing."""

    path: Path
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    default: bool = False

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: Path, info: ValidationInfo) -> Path:
        return _resolve_and_validate_pdf(value, info)


class CandidateFiles(_StrictModel):
    resume_pdf: Path
    resumes: dict[str, ResumeVariant] = Field(default_factory=dict)

    @field_validator("resume_pdf")
    @classmethod
    def _validate_resume_pdf(cls, value: Path, info: ValidationInfo) -> Path:
        return _resolve_and_validate_pdf(value, info)

    @field_validator("resumes")
    @classmethod
    def _validate_resumes(cls, value: dict[str, ResumeVariant]) -> dict[str, ResumeVariant]:
        normalized: dict[str, ResumeVariant] = {}
        defaults: list[str] = []
        for raw_label, variant in value.items():
            label = raw_label.strip()
            if not label or not _RESUME_LABEL_RE.fullmatch(label):
                raise ValueError(
                    f"Invalid resume variant label {raw_label!r}: "
                    "use non-empty letters, digits, underscores, or hyphens."
                )
            if variant.default:
                defaults.append(label)
            normalized[label] = variant
        if len(defaults) > 1:
            raise ValueError(
                f"At most one resume variant may set default=true; found: {', '.join(defaults)}"
            )
        return normalized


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


class JobContext(BaseModel):
    """Structured snapshot of the job posting extracted before leaving the JD page."""

    company: str = ""
    role_title: str = ""
    location: str = ""
    key_requirements: list[str] = Field(default_factory=list)
    summary: str = ""


class TailoredResponseLog(BaseModel):
    """Audit record for a JD-tailored, profile-grounded open-ended answer."""

    field_name: str
    question: str
    answer: str
    grounded_sources: list[str] = Field(default_factory=list)


QAScope = Literal["global", "company"]
QASource = Literal["human_intervention", "manual_cli"]


class QAEntry(BaseModel):
    """Persistent learned Q&A entry stored in data/qa_bank.json."""

    id: str = Field(min_length=1)
    field_key: str = Field(min_length=1)
    question_patterns: list[str] = Field(default_factory=list)
    answer: str = Field(min_length=1)
    scope: QAScope = "global"
    company: str | None = None
    source: QASource = "human_intervention"
    created_at: str
    updated_at: str

    @model_validator(mode="after")
    def _validate_scope_company(self) -> QAEntry:
        if self.scope == "company":
            if not self.company or not self.company.strip():
                raise ValueError("company is required when scope == 'company'")
            self.company = self.company.strip().lower()
        else:
            self.company = None
        return self


class ApplicationReport(BaseModel):
    """Structured audit report returned by the browser-use Agent."""

    url: str
    status: Literal["ready_for_review", "incomplete", "blocked_auth_or_captcha", "failed"]
    filled_fields: list[FieldActionLog] = Field(default_factory=list)
    flagged_fields: list[FlaggedField] = Field(default_factory=list)
    resume_uploaded: bool
    stopped_before_submit: bool
    notes: str = ""
    pages_visited: int = 1
    current_stage: str = ""
    human_interventions: list[HumanInterventionLog] = Field(default_factory=list)
    job_context: JobContext | None = None
    tailored_responses: list[TailoredResponseLog] = Field(default_factory=list)
    qa_memory_hits: list[str] = Field(default_factory=list)
    selected_resume_label: str = "default"
    selected_resume_path: str = ""
    screenshot_path: str = ""
    reached_final_review: bool = False
    remaining_stages: list[str] = Field(default_factory=list)
    stop_reason: str = ""


class RunExecutionMeta(BaseModel):
    """Structured telemetry for an agent run (kept separate from report.json)."""

    provider: str = ""
    model: str = ""
    steps: int | None = None
    duration_seconds: float | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    requests: int | None = None
    run_dir: str = ""
    report_path: str = ""
    retry_count: int = 0
    rate_limit_wait_seconds: float = 0.0
    fallback_used: bool = False
    vision_fallback_used: bool = False


def merge_human_interventions(
    report: ApplicationReport,
    captured: list[HumanInterventionLog],
    *,
    authoritative: bool = True,
) -> ApplicationReport:
    """Attach runtime-captured ask_human logs to an ApplicationReport.

    When `authoritative=True` (default when tools.py recorder is active), the deterministic
    runtime list replaces any LLM-echoed entries so formatted tool replies never duplicate.
    """
    if authoritative:
        return report.model_copy(update={"human_interventions": list(captured)})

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


def apply_runtime_state(
    report: ApplicationReport,
    *,
    runtime_interventions: list[HumanInterventionLog] | None = None,
    runtime_job_context: JobContext | None = None,
    runtime_memory_hits: list[str] | None = None,
    runtime_selected_resume_label: str | None = None,
    runtime_selected_resume_path: str | None = None,
    runtime_screenshot_path: str | None = None,
) -> ApplicationReport:
    """Deterministically apply runtime tool state onto the final ApplicationReport."""
    updates: dict[str, object] = {}

    if runtime_interventions is not None:
        updates["human_interventions"] = list(runtime_interventions)

    if runtime_job_context is not None:
        updates["job_context"] = runtime_job_context

    if runtime_memory_hits is not None:
        merged_hits: list[str] = []
        seen_hits: set[str] = set()
        for key in [*runtime_memory_hits, *report.qa_memory_hits]:
            normalized = key.strip().lower()
            if normalized and normalized not in seen_hits:
                merged_hits.append(key.strip())
                seen_hits.add(normalized)
        updates["qa_memory_hits"] = merged_hits

    if runtime_selected_resume_label is not None:
        updates["selected_resume_label"] = runtime_selected_resume_label
    if runtime_selected_resume_path is not None:
        updates["selected_resume_path"] = runtime_selected_resume_path
    if runtime_screenshot_path is not None:
        updates["screenshot_path"] = runtime_screenshot_path

    return report.model_copy(update=updates) if updates else report


def validate_http_url(url: str) -> str:
    """Ensure a URL uses http/https with a non-empty host before launching a browser."""
    cleaned = url.strip()
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid URL {url!r}: expected an http:// or https:// URL with a non-empty host ({exc})."
        ) from exc
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid URL {url!r}: expected an http:// or https:// URL with a non-empty host."
        )
    return cleaned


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
