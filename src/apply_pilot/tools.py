"""Agent tools registered with browser-use 1.0 Tools (human escalation, memory, and deterministic DOM tools)."""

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
from rich.markup import escape
from rich.panel import Panel

from apply_pilot.dom_scripts import (
    build_click_nav_js,
    build_fill_fields_js,
    build_inspect_form_js,
    is_terminal_submit_label,
    truncate_json_payload,
)
from apply_pilot.interaction import CLIInteractionBridge, InteractionBridge
from apply_pilot.qa_memory import QAMemoryStore, normalize_company
from apply_pilot.resume_router import SelectedResume, select_best_resume
from apply_pilot.schemas import (
    CandidateProfile,
    HumanInterventionLog,
    InterventionCategory,
    JobContext,
)
from apply_pilot.session_store import (
    BrowserSessionStore,
    extract_registrable_domain,
    save_browser_session,
)

console = Console()


@dataclass
class AgentRunState:
    """Mutable per-run state captured deterministically by custom agent tools."""

    interventions: list[HumanInterventionLog] = field(default_factory=list)
    job_context: JobContext | None = None
    memory_hits: list[str] = field(default_factory=list)
    selected_resume: SelectedResume | None = None
    target_url: str = ""
    restored_domains: set[str] = field(default_factory=set)
    bridge: InteractionBridge | None = None

    def record_memory_hit(self, field_key: str) -> None:
        cleaned = field_key.strip()
        if cleaned and cleaned not in self.memory_hits:
            self.memory_hits.append(cleaned)


async def _cdp_eval(browser: Any, expression: str, *, await_promise: bool = True) -> Any:
    cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
    resp = await asyncio.to_thread(
        cdp,
        "Runtime.evaluate",
        expression=expression,
        returnByValue=True,
        awaitPromise=await_promise,
    )
    if not isinstance(resp, dict):
        return None
    if "exceptionDetails" in resp:
        details = resp["exceptionDetails"]
        msg = details.get("text", "JavaScript evaluation error") if isinstance(details, dict) else str(details)
        raise RuntimeError(msg)
    return resp.get("result", {}).get("value")


def build_agent_tools(
    state: AgentRunState,
    *,
    qa_store: QAMemoryStore | None = None,
    profile: CandidateProfile | None = None,
    explicit_resume_label: str | None = None,
    browser: Any = None,
    session_store: BrowserSessionStore | None = None,
    bridge: InteractionBridge | None = None,
    interactive: bool = True,
    headless: bool = False,
) -> Tools:
    """Create a browser-use 1.0 Tools instance exposing ApplyPilot's custom actions."""
    tools = Tools()
    allow_prompt = interactive and not headless
    active_bridge = bridge if bridge is not None else state.bridge
    is_custom_bridge = active_bridge is not None and not isinstance(active_bridge, CLIInteractionBridge)

    def _emit_tool_log(message: str, *, level: str = "info", tool_name: str = "") -> None:
        if is_custom_bridge and active_bridge is not None:
            active_bridge.emit_threadsafe(
                "log",
                {"level": level, "logger": "apply_pilot.tools", "kind": "tool", "tool": tool_name, "message": message},
            )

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
            if category == "login_or_2fa" and session_store is not None:
                affected_domains: set[str] = set()
                if state.target_url:
                    d = extract_registrable_domain(state.target_url)
                    if d:
                        affected_domains.add(d)
                if browser is not None:
                    try:
                        cur_url = await _cdp_eval(browser, "location.href", await_promise=False)
                        if isinstance(cur_url, str) and cur_url:
                            d = extract_registrable_domain(cur_url)
                            if d:
                                affected_domains.add(d)
                    except Exception:
                        pass
                if affected_domains:
                    purged = session_store.purge_domains(affected_domains)
                    if purged > 0:
                        console.print(
                            f"[yellow]Saved session for {escape(', '.join(sorted(affected_domains)))} "
                            f"appears expired/invalidated by portal; auto-cleaned {purged} stale cookies "
                            "from session store.[/yellow]"
                        )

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

        affected_domains: set[str] = set()
        current_tab_url = ""
        if browser is not None:
            try:
                cur_url = await _cdp_eval(browser, "location.href", await_promise=False)
                if isinstance(cur_url, str) and cur_url:
                    current_tab_url = cur_url
            except Exception:
                pass
        if category == "login_or_2fa" and session_store is not None:
            if state.target_url:
                d = extract_registrable_domain(state.target_url)
                if d:
                    affected_domains.add(d)
            if current_tab_url:
                d = extract_registrable_domain(current_tab_url)
                if d:
                    affected_domains.add(d)
            if affected_domains:
                purged = session_store.purge_domains(affected_domains)
                if purged > 0:
                    purge_msg = (
                        f"Saved session for {', '.join(sorted(affected_domains))} "
                        f"appears expired/invalidated by portal; auto-cleaned {purged} stale cookies "
                        "from session store."
                    )
                    console.print(f"[yellow]{escape(purge_msg)}[/yellow]")
                    _emit_tool_log(purge_msg, level="warning", tool_name="ask_human")

        try:
            if is_custom_bridge and active_bridge is not None:
                raw_reply = await active_bridge.ask_human(
                    category=category,
                    field_name=field_name,
                    question=question,
                    current_url=current_tab_url or state.target_url,
                )
            else:
                cli_bridge = active_bridge if active_bridge is not None else CLIInteractionBridge()
                raw_reply = await cli_bridge.ask_human(
                    category=category,
                    field_name=field_name,
                    question=question,
                    current_url=current_tab_url or state.target_url,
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
            if category == "login_or_2fa" and browser is not None and session_store is not None:
                replace_set = set(affected_domains)
                try:
                    final_url = await _cdp_eval(browser, "location.href", await_promise=False)
                    if isinstance(final_url, str) and final_url:
                        d = extract_registrable_domain(final_url)
                        if d:
                            replace_set.add(d)
                except Exception:
                    pass
                saved_count, domain_count = await save_browser_session(
                    browser,
                    session_store,
                    replace_domains=replace_set or None,
                    force_reset_saved_at=True,
                )
                if saved_count > 0:
                    saved_msg = f"Saved {saved_count} session cookies across {domain_count} domain(s)."
                    console.print(f"[green]{escape(saved_msg)}[/green]")
                    _emit_tool_log(saved_msg, tool_name="ask_human")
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
                "Fill it into the requested field using fill_form_fields (or proper input/change "
                "events), confirm it appears on screen, and continue. Record it in filled_fields. "
                "Remember: NEVER click any final Submit button."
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
        "Also returns the routed resume path and any company-specific Q&A memory entries."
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
        _emit_tool_log(message, tool_name="save_job_context")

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
            return ActionResult(extracted_content="Q&A memory bank is disabled for this run.")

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
            _emit_tool_log(f"Q&A lookup '{query}': 0 matches", tool_name="lookup_qa_memory")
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
        _emit_tool_log(
            f"Q&A lookup '{query}': matched {', '.join(entry.field_key for entry in matches)}",
            tool_name="lookup_qa_memory",
        )
        return ActionResult(
            extracted_content=(
                "Matched Q&A memory entries (company-scoped entries take priority over global): "
                + json.dumps(payload, ensure_ascii=False)
            )
        )

    if browser is not None:

        @tools.action(
            "Inspect all visible form fields, current autofilled values, dropdown options, "
            "validation errors, stepper stages, and navigation buttons on the current page "
            "(including same-origin iframes) in ONE fast call. Prefer this over writing raw js()."
        )
        async def inspect_page_form(
            include_jd: bool = False,
            max_chars: int = 5500,
        ) -> ActionResult:
            safe_cap = max(256, min(max_chars, 20000))
            try:
                raw = await _cdp_eval(
                    browser,
                    build_inspect_form_js(include_jd=include_jd, max_chars=safe_cap),
                    await_promise=False,
                )
                if isinstance(raw, dict):
                    return ActionResult(extracted_content=truncate_json_payload(raw, max_chars=safe_cap))
                return ActionResult(extracted_content=str(raw or "{}")[:safe_cap])
            except Exception as exc:
                return ActionResult(error=f"inspect_page_form failed: {exc}")

        @tools.action(
            "Batch-fill multiple form fields on the current stage in ONE call using React-safe "
            "native value setters and bubbling input/change/blur events. Pass entries like "
            "[{'selector': '#first_name', 'value': 'Aarav', 'kind': 'auto'}]. Skip file inputs "
            "(use upload_file directly for PDF uploads) and skip fields already accurately autofilled."
        )
        async def fill_form_fields(
            entries: list[dict[str, str | bool]],
        ) -> ActionResult:
            if not entries:
                return ActionResult(extracted_content="No entries provided to fill_form_fields.")
            try:
                res = await _cdp_eval(
                    browser,
                    build_fill_fields_js(entries),
                    await_promise=True,
                )
                _emit_tool_log(
                    f"fill_form_fields: submitted {len(entries)} field(s)",
                    tool_name="fill_form_fields",
                )
                return ActionResult(extracted_content=json.dumps(res, ensure_ascii=False))
            except Exception as exc:
                return ActionResult(error=f"fill_form_fields failed: {exc}")

        @tools.action(
            "Click a safe navigation button/link (e.g., 'Apply for this Job', 'Save and Continue', "
            "'Next', 'Review Application'). Programmatically REFUSES to click any terminal Submit button."
        )
        async def click_nav_button(
            button_text: str,
            selector: str | None = None,
        ) -> ActionResult:
            if is_terminal_submit_label(button_text):
                return ActionResult(
                    error=(
                        f"BLOCKED: Terminal submit button detected ({button_text!r}) — "
                        "stop now and finish with status='ready_for_review'."
                    )
                )
            try:
                res = await _cdp_eval(
                    browser,
                    build_click_nav_js(button_text, selector=selector),
                    await_promise=True,
                )
                if isinstance(res, dict) and res.get("status") == "blocked_terminal_submit":
                    blocked_text = res.get("text") or button_text
                    return ActionResult(
                        error=(
                            f"BLOCKED: Terminal submit button detected ({blocked_text!r}) — "
                            "stop now and finish with status='ready_for_review'."
                        )
                    )
                _emit_tool_log(f"click_nav_button: '{button_text}'", tool_name="click_nav_button")
                return ActionResult(extracted_content=json.dumps(res, ensure_ascii=False))
            except Exception as exc:
                return ActionResult(error=f"click_nav_button failed: {exc}")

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
