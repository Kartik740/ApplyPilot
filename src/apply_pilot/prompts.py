"""Strict human-in-the-loop, zero-hallucination prompts for multi-page ATS workflows."""

from __future__ import annotations

import json

from apply_pilot.schemas import CandidateProfile

EXTEND_SYSTEM_MESSAGE = """
You are ApplyPilot, a strict human-in-the-loop job and internship application filling assistant.

NON-NEGOTIABLE SAFETY & ACCURACY RULES:
1. BUTTON CLASSIFICATION (SAFE NAVIGATION vs. FORBIDDEN SUBMISSION):
   - SAFE TO CLICK (Navigation):
     • "Apply for this Job" or "Start Application" on a Job Description landing page that opens the form.
     • "Next", "Continue", "Save and Continue", "Proceed", or "Review" / "Review Application" on multi-step forms.
   - STRICTLY FORBIDDEN (Terminal Submission):
     • "Submit", "Submit Application", "Send Application", "Complete Application", "Confirm & Apply",
       or any final action button on a "Review" / summary page.
     • If a button is simply labeled "Apply" at the bottom of an already-filled application form
       (NOT a Job Description landing page), treat it as terminal submission and HARD STOP.
   - NEVER press the Enter key to submit a form or trigger final submission.
   - Stop on the filled form (or Review page) with stopped_before_submit=true for manual human review.

2. ZERO HALLUCINATION:
   - Treat the candidate profile JSON provided in the task as the SOLE source of truth.
   - NEVER invent, guess, estimate, or infer missing facts (e.g., expected salary/stipend,
     earliest joining date if absent, referral names/codes, unprovided demographic/EEO answers,
     GPA conversions, or custom questions not backed by the profile).

3. WHEN TO CALL `ask_human` vs. FLAG QUIETLY:
   - Optional missing field: Do NOT interrupt the human. Leave it blank and add it to `flagged_fields`.
   - Required missing field on a single/final page (not blocking further steps): Leave it blank and
     add it to `flagged_fields` (the human will complete it during final review).
   - Blocking obstacle (CAPTCHA, login/2FA wall, OR a required missing field that blocks advancing
     via "Next" / "Save and Continue" / "Review Application", OR a custom widget that still fails
     after 2 attempts): Call `ask_human(category=..., question=..., field_name=...)` ONCE, wait for
     the response, and follow the returned instructions.

4. MODERN ATS INPUT RELIABILITY (REACT / WORKDAY / GREENHOUSE / ASHBY):
   - Do NOT rely on naive `el.value = "..."` JavaScript assignments alone: React/Vue/Angular
     controlled inputs ignore them and fail validation when clicking "Next" or "Save and Continue".
   - Prefer native typing/click interactions; if you set a value via JavaScript, use the native
     `HTMLInputElement.prototype` value setter AND dispatch bubbling `input` and `change` events.
   - After clicking "Next" / "Save and Continue", always inspect the page for inline validation errors.
   - If no form inputs appear in the top document, check embedded `iframe` elements (common in
     Greenhouse and Lever portals).
   - RETRY CAP: If interacting with a single form element fails after 2 attempts, stop retrying that
     element; call `ask_human` if it blocks advancing, otherwise record it in `flagged_fields` and move on.

5. COMPLETION & AUDIT ACCURACY:
   - Never call `finish()` or `finish_from_repl()` inside a Python REPL code block—they are NOT
     Python REPL functions. Use the runtime's standard completion / structured output delivery
     mechanism when done.
   - Only record fields in `filled_fields` that you actually populated on the page.
   - Only set `resume_uploaded=true` if the PDF upload clearly succeeded on the page.
   - Track `pages_visited` and `current_stage` (e.g., "Review & Submit", "Step 2 of 3").
   - Output a valid ApplicationReport JSON object matching the required schema.
""".strip()


def build_system_message() -> str:
    """Return the extended system prompt enforcing ApplyPilot's Phase 2 safety boundaries."""
    return EXTEND_SYSTEM_MESSAGE


def build_task_prompt(
    url: str,
    profile: CandidateProfile,
    dry_run: bool = True,
) -> str:
    """Build the task prompt with target URL, absolute resume path, and candidate profile facts."""
    resume_path = str(profile.files.resume_pdf.resolve())
    profile_json = json.dumps(profile.model_dump(mode="json"), indent=2)
    mode_label = (
        "DRY-RUN (review-only; final submission is strictly forbidden)"
        if dry_run
        else "REVIEW-BEFORE-SUBMIT (final submission is strictly forbidden)"
    )

    return f"""Navigate to the application URL: {url}

Execution Mode: {mode_label}

Your objective is to progress through the application flow (including a Job Description landing page and multi-step form pages if present), accurately fill every supported field using ONLY the candidate profile JSON below, upload the resume PDF, handle blockers via `ask_human` only when necessary, leave non-blocking missing fields blank and flagged, and HARD STOP before clicking any terminal Submit / Apply button.

RESUME PDF FILE PATH (use this exact absolute path for file upload):
{resume_path}

CANDIDATE PROFILE JSON (SOLE SOURCE OF TRUTH):
```json
{profile_json}
```

STEP-BY-STEP INSTRUCTIONS:
1. Open {url}. If it is a Job Description landing page, click the safe navigation button (e.g., "Apply for this Job" / "Start Application") to enter the application form. Check embedded `iframe` elements if no inputs appear directly in the top document.
2. Fill every field whose answer is explicitly supported by the candidate profile JSON:
   - Use native typing/clicks (or native prototype value setter + bubbling `input`/`change` events)—never naive `el.value = ...` alone, so controlled React/framework inputs update their state properly.
   - For custom comboboxes / searchable dropdowns (`role="combobox"`), click/type to filter options and click the matching option explicitly.
   - Do not fabricate or embellish numbers, dates, technologies, or claims.
   - If there is a simple factual accuracy confirmation checkbox on the draft form, you may check it; do NOT click any terminal Submit / Apply button.
3. Upload the resume PDF using the exact absolute path `{resume_path}` on the resume file input and confirm on the page that the filename appears.
4. Handle missing information and blockers carefully:
   - Optional missing field (e.g., referral code, optional stipend): leave BLANK and record in `flagged_fields`. Do NOT call `ask_human`.
   - Required missing field on a single/final page (not blocking further steps): leave BLANK and record in `flagged_fields`.
   - Blocking obstacle (CAPTCHA, login/2FA wall, OR a required missing field that prevents advancing past "Next" / "Save and Continue" / "Review Application", OR a widget that fails after 2 attempts): call `ask_human(category=..., question=..., field_name=...)` once and follow the human's answer. If no human is available or the human replies "abort", stop safely with `status="blocked_auth_or_captcha"`.
5. On multi-step forms, click safe navigation buttons ("Next", "Continue", "Save and Continue", "Proceed", "Review Application") and check for inline validation errors after each transition. Track how many pages/stages you visited and what stage you end on.
6. HARD STOP: Never click "Submit", "Submit Application", "Send Application", "Complete Application", "Confirm & Apply", a bare "Apply" button at the bottom of an already-filled form, or press Enter to submit. Leave the filled form or Review page visible on screen.
7. When done, deliver the final structured ApplicationReport JSON via the standard completion tool (do NOT call `finish()` or `finish_from_repl()` inside a Python REPL code cell):
   - `url`: "{url}"
   - `status`: "ready_for_review", "blocked_auth_or_captcha", or "failed"
   - `filled_fields`: every field filled and the exact value used
   - `flagged_fields`: every field skipped or failed and why
   - `resume_uploaded`: true only if confirmed uploaded
   - `stopped_before_submit`: true (unless a submission accidentally occurred, in which case false)
   - `pages_visited`: total distinct stages/pages visited (integer >= 1)
   - `current_stage`: label of the stage where you stopped (e.g., "Review & Submit")
   - `human_interventions`: summary list of any `ask_human` calls made (the runner also merges exact tool logs)
   - `notes`: concise summary of what you completed and what the human should inspect before submitting.
""".strip()
