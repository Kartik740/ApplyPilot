"""Agent tools registered with browser-use 1.0 Tools (ask_human, save_job_context, lookup_qa_memory)."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any

# Ensure browser-use telemetry is disabled before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import ActionResult, Tools
from rich.console import Console
from rich.panel import Panel

from apply_pilot.qa_memory import QAMemoryStore, normalize_company
from apply_pilot.resume_router import SelectedResume, select_best_resume
from apply_pilot.schemas import (
    CandidateProfile,
    HumanInterventionLog,
    InterventionCategory,
    JobContext,
)

console = Console()


@dataclass
class AgentRunState:
    """Mutable per-run state captured deterministically by custom agent tools."""

    interventions: list[HumanInterventionLog] = field(default_factory=list)
    job_context: JobContext | None = None
    memory_hits: list[str] = field(default_factory=list)
    selected_resume: SelectedResume | None = None

    def record_memory_hit(self, field_key: str) -> None:
        cleaned = field_key.strip()
        if cleaned and cleaned not in self.memory_hits:
            self.memory_hits.append(cleaned)


def build_agent_tools(
    state: AgentRunState,
    *,
    qa_store: QAMemoryStore | None = None,
    profile: CandidateProfile | None = None,
    explicit_resume_label: str | None = None,
    interactive: bool = True,
    headless: bool = False,
) -> Tools:
    """Create a browser-use 1.0 Tools instance exposing ApplyPilot's custom actions."""
    tools = Tools()
    allow_prompt = interactive and not headless

    @tools.action(
        "Escalate a blocking obstacle to the human operator (CAPTCHA, login/2FA wall, "
        "missing required field that blocks advancing to the next page, or an intractable "
        "custom widget). Always check the injected Q&A Memory Bank and call lookup_qa_memory "
        "first before asking about a missing field. Do NOT call this for optional missing "
        "fields or non-blocking missing fields on a final review page—flag those quietly in "
        "flagged_fields instead."
    )
    async def ask_human(
        category: InterventionCategory,
        question: str,
        field_name: str | None = None,
    ) -> ActionResult:
        if not allow_prompt:
            state.interventions.append(
                HumanInterventionLog(
                    category=category,
                    field_name=field_name,
                    question=question,
                    human_response="[unavailable: non-interactive/headless mode]",
                )
            )
            return ActionResult(
                extracted_content=(
                    "No human operator is available because ApplyPilot is running in "
                    "non-interactive or headless mode. Do NOT retry this blocker. Leave any "
                    "affected field blank, record it in flagged_fields, and if it blocks "
                    "advancing stop gracefully with status='blocked_auth_or_captcha' and "
                    "stopped_before_submit=true."
                )
            )

        lines = [f"[bold]Category:[/bold] {category}"]
        if field_name:
            lines.append(f"[bold]Field:[/bold] {field_name}")
        lines.append(f"[bold]Question:[/bold] {question}")
        lines.append("")
        lines.append(
            "[dim]Reply options:\n"
            "  • Type the exact value to fill into the field\n"
            "  • Press Enter or type 'done' after resolving it directly in Chrome\n"
            "  • Type 'skip' to leave it blank and flag for later review\n"
            "  • Type 'abort' to stop this run immediately[/dim]"
        )

        # Subtle terminal alert so the operator notices if tabbed away.
        print("\a", end="", flush=True)
        console.print()
        console.print(
            Panel(
                "\n".join(lines),
                title="Human Intervention Needed",
                border_style="bold yellow",
            )
        )

        try:
            raw_reply: str = await asyncio.to_thread(
                input,
                "Your response (value / done / skip / abort): ",
            )
        except (EOFError, KeyboardInterrupt):
            state.interventions.append(
                HumanInterventionLog(
                    category=category,
                    field_name=field_name,
                    question=question,
                    human_response="abort",
                )
            )
            return ActionResult(
                extracted_content=(
                    "Human input was interrupted (EOF/KeyboardInterrupt). Stop immediately, "
                    "do NOT click any submit button, and deliver ApplicationReport with "
                    "status='blocked_auth_or_captcha' and stopped_before_submit=true."
                )
            )

        cleaned = raw_reply.strip()
        normalized = cleaned.lower()

        if normalized == "" or normalized == "done":
            logged = "done"
            guidance = (
                "The human operator indicated they resolved the blocker directly in Chrome "
                "(or completed the action). Re-inspect the current page state and continue "
                "filling out the application. Still NEVER click any final Submit button."
            )
        elif normalized == "skip":
            logged = "skip"
            guidance = (
                "The human operator chose to SKIP this field. Leave it blank, record it in "
                "flagged_fields with reason 'Skipped by human operator', and continue to the "
                "remaining fields if possible."
            )
        elif normalized == "abort":
            logged = "abort"
            guidance = (
                "The human operator chose to ABORT this run. Stop immediately without clicking "
                "any Submit/Apply button and deliver ApplicationReport with "
                "status='blocked_auth_or_captcha' and stopped_before_submit=true."
            )
        else:
            logged = cleaned
            guidance = (
                f"The human operator provided this exact value: {cleaned!r}. "
                "Fill it into the requested field using proper input/change events (never "
                "naive el.value assignment alone), confirm it appears on screen, and continue. "
                "Record it in filled_fields. Remember: NEVER click any final Submit button."
            )

        state.interventions.append(
            HumanInterventionLog(
                category=category,
                field_name=field_name,
                question=question,
                human_response=logged,
            )
        )
        return ActionResult(extracted_content=guidance)

    @tools.action(
        "Save the extracted Job Description context (company, role_title, location, "
        "key_requirements, summary) once while the JD is visible, before navigating away. "
        "Also returns any company-specific Q&A memory entries found for that company."
    )
    async def save_job_context(
        company: str,
        role_title: str,
        location: str = "",
        key_requirements: list[str] | None = None,
        summary: str = "",
    ) -> ActionResult:
        reqs = [item.strip() for item in (key_requirements or []) if item and item.strip()]
        ctx = JobContext(
            company=company.strip(),
            role_title=role_title.strip(),
            location=location.strip(),
            key_requirements=reqs,
            summary=summary.strip(),
        )
        state.job_context = ctx

        message = f"Saved JobContext for {ctx.role_title or 'role'} at {ctx.company or 'company'}."

        if profile is not None:
            if explicit_resume_label is None:
                selected = select_best_resume(profile, ctx)
                state.selected_resume = selected
                message += (
                    f"\nSelected resume: '{selected.label}' -> {selected.path} ({selected.reason}). "
                    "Upload THIS exact file path when reaching the resume upload field."
                )
            elif state.selected_resume is not None:
                locked = state.selected_resume
                message += (
                    f"\nLocked CLI resume: '{locked.label}' -> {locked.path} ({locked.reason}). "
                    "Upload THIS exact file path when reaching the resume upload field."
                )

        if qa_store is not None and ctx.company:
            norm_co = normalize_company(ctx.company)
            company_entries = [
                e for e in qa_store.load() if e.scope == "company" and e.company == norm_co
            ]
            if company_entries:
                payload = [
                    {
                        "field_key": e.field_key,
                        "question_patterns": e.question_patterns,
                        "answer": e.answer,
                    }
                    for e in company_entries
                ]
                message += (
                    f" Company-specific Q&A memory entries available for {ctx.company}: "
                    + json.dumps(payload, ensure_ascii=False)
                )
        return ActionResult(extracted_content=message)

    @tools.action(
        "Search the local Q&A Memory Bank for previously saved answers matching a form field "
        "label or question. Always check this before escalating a missing field via ask_human."
    )
    async def lookup_qa_memory(
        query: str,
        company: str | None = None,
    ) -> ActionResult:
        if qa_store is None:
            return ActionResult(
                extracted_content="Q&A memory bank is disabled for this run."
            )

        effective_company = (
            company.strip()
            if company and company.strip()
            else (
                state.job_context.company
                if state.job_context and state.job_context.company
                else None
            )
        )
        matches = qa_store.search(query, company=effective_company, limit=8)
        if not matches:
            return ActionResult(
                extracted_content=(
                    f"No saved Q&A memory entries matched {query!r}"
                    + (f" (company={effective_company!r})." if effective_company else ".")
                )
            )

        for entry in matches:
            state.record_memory_hit(entry.field_key)

        payload = [
            {
                "field_key": entry.field_key,
                "scope": entry.scope,
                "company": entry.company,
                "question_patterns": entry.question_patterns,
                "answer": entry.answer,
            }
            for entry in matches
        ]
        return ActionResult(
            extracted_content=(
                "Matched Q&A memory entries (company-scoped entries take priority over global): "
                + json.dumps(payload, ensure_ascii=False)
            )
        )

    return tools


def build_human_tools(
    interventions: list[HumanInterventionLog],
    *,
    interactive: bool = True,
    headless: bool = False,
) -> Tools:
    """Backward-compatible wrapper registering tools against a standalone interventions list."""
    state = AgentRunState(interventions=interventions)
    return build_agent_tools(
        state,
        qa_store=None,
        interactive=interactive,
        headless=headless,
    )


def get_registered_tool(tools: Tools, name: str) -> Any:
    """Return the underlying callable registered under `name` on a Tools instance."""
    for fn in tools.functions:
        if fn.name == name:
            return fn.function
    raise KeyError(f"Tool {name!r} is not registered")
