"""Deterministic JD-based multi-resume router."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

from apply_pilot.schemas import CandidateProfile, JobContext

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*")
_STOPWORDS = frozenset(
    {
        "and",
        "for",
        "the",
        "with",
        "from",
        "that",
        "this",
        "into",
        "role",
        "intern",
        "internship",
        "resume",
        "focused",
        "using",
        "work",
        "team",
        "summer",
    }
)


class SelectedResume(BaseModel):
    """Result of routing a job context (or CLI override) to a candidate resume PDF."""

    label: str
    path: Path
    reason: str
    score: float = 0.0


def _phrase_present(phrase: str, text: str) -> bool:
    clean = phrase.strip().lower()
    if not clean or not text:
        return False
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(clean)}(?![a-z0-9])")
    return bool(pattern.search(text))


def _tokenize_filtered(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def list_available_resume_labels(profile: CandidateProfile) -> list[str]:
    """Return available resume labels including 'default'."""
    labels = ["default"]
    for label in profile.files.resumes:
        if label != "default":
            labels.append(label)
    return labels


def select_best_resume(
    profile: CandidateProfile,
    job_context: JobContext | None = None,
    explicit_label: str | None = None,
) -> SelectedResume:
    """Select the best matching resume PDF deterministically from JD context or CLI override."""
    resumes = profile.files.resumes

    if explicit_label is not None and explicit_label.strip():
        label = explicit_label.strip()
        if label == "default":
            return SelectedResume(
                label="default",
                path=profile.files.resume_pdf.resolve(),
                reason="explicitly selected via --resume default",
                score=0.0,
            )
        if label not in resumes:
            avail = ", ".join(list_available_resume_labels(profile))
            raise ValueError(
                f"Unknown resume label {label!r}. Available labels: {avail}"
            )
        variant = resumes[label]
        return SelectedResume(
            label=label,
            path=variant.path.resolve(),
            reason=f"explicitly selected via --resume {label}",
            score=0.0,
        )

    if not resumes:
        return SelectedResume(
            label="default",
            path=profile.files.resume_pdf.resolve(),
            reason="single default resume configured",
            score=0.0,
        )

    default_entry = next(
        ((lbl, var) for lbl, var in resumes.items() if var.default),
        None,
    )

    if job_context is None:
        if default_entry is not None:
            lbl, var = default_entry
            return SelectedResume(
                label=lbl,
                path=var.path.resolve(),
                reason=f"default variant '{lbl}' (no job context yet)",
                score=0.0,
            )
        return SelectedResume(
            label="default",
            path=profile.files.resume_pdf.resolve(),
            reason="default resume (no job context yet)",
            score=0.0,
        )

    role_text = job_context.role_title.lower()
    req_text = " ".join(job_context.key_requirements).lower()
    summary_text = job_context.summary.lower()
    role_tokens = _tokenize_filtered(role_text)
    req_tokens = _tokenize_filtered(req_text)
    summary_tokens = _tokenize_filtered(summary_text)

    best_score = 0.0
    best_candidate: SelectedResume | None = None
    best_is_default = False

    for label in sorted(resumes):
        variant = resumes[label]
        score = 0.0
        matched_tags: list[str] = []

        for tag in variant.tags:
            tag_lower = tag.strip().lower()
            if not tag_lower:
                continue
            tag_score = 0.0
            if _phrase_present(tag_lower, role_text):
                tag_score += 3.0
            if _phrase_present(tag_lower, req_text):
                tag_score += 2.0
            if _phrase_present(tag_lower, summary_text):
                tag_score += 1.0
            if tag_score > 0:
                score += tag_score
                matched_tags.append(tag.strip())

        meta_tokens = _tokenize_filtered(
            f"{label.replace('_', ' ').replace('-', ' ')} {variant.description}"
        )
        matched_meta: list[str] = []
        for tok in sorted(meta_tokens):
            tok_score = 0.0
            if tok in role_tokens:
                tok_score += 0.75
            if tok in req_tokens:
                tok_score += 0.5
            if tok in summary_tokens:
                tok_score += 0.25
            if tok_score > 0:
                score += tok_score
                matched_meta.append(tok)

        if score <= 0:
            continue

        is_better = score > best_score or (
            score == best_score and variant.default and not best_is_default
        )
        if is_better:
            best_score = score
            best_is_default = variant.default
            if matched_tags:
                reason = f"matched tags: {', '.join(matched_tags[:6])}"
            else:
                reason = f"matched keywords: {', '.join(matched_meta[:6])}"
            best_candidate = SelectedResume(
                label=label,
                path=variant.path.resolve(),
                reason=reason,
                score=round(score, 2),
            )

    if best_candidate is not None:
        return best_candidate

    if default_entry is not None:
        lbl, var = default_entry
        return SelectedResume(
            label=lbl,
            path=var.path.resolve(),
            reason=f"default variant '{lbl}' (no JD tag match)",
            score=0.0,
        )

    return SelectedResume(
        label="default",
        path=profile.files.resume_pdf.resolve(),
        reason="default resume (no JD tag match)",
        score=0.0,
    )
