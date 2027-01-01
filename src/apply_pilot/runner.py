"""Local browser-use 1.0 runner with resilience, multi-resume routing, DOM completion audit, and tracking."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Mandatory: disable anonymized telemetry BEFORE importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import Agent, Browser
from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from apply_pilot.config import BrowserMode, Settings
from apply_pilot.interaction import (
    BridgeLogHandler,
    CLIInteractionBridge,
    InteractionBridge,
    WebInteractionBridge,
)
from apply_pilot.llm_factory import create_resilient_llm
from apply_pilot.llm_resilience import ResilientLLMTelemetry
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.qa_memory import QAMemoryStore, extract_learnable_interventions
from apply_pilot.resume_router import select_best_resume
from apply_pilot.schemas import (
    ApplicationReport,
    HumanInterventionLog,
    QAEntry,
    RunExecutionMeta,
    apply_runtime_state,
    load_profile,
    validate_http_url,
)
from apply_pilot.session_store import (
    BrowserSessionStore,
    collect_registrable_domains,
    count_distinct_domains,
    extract_registrable_domain,
    restore_cookies_to_browser,
    save_browser_session,
)
from apply_pilot.tools import AgentRunState, _cdp_eval, build_agent_tools
from apply_pilot.tracker import ApplicationRecord, ApplicationStatus, ApplicationTracker

console = Console()

_COMPLETION_AUDIT_JS = r"""
(() => {
  const isVisible = (el) => {
    if (!el || el.disabled) return false;
    if ((el.getAttribute && el.getAttribute("aria-disabled")) === "true") return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") === 0) {
      return false;
    }
    return el.getClientRects().length > 0;
  };
  const labelOf = (el) => (
    el.innerText || el.textContent || el.value || el.getAttribute("aria-label") || ""
  ).replace(/\s+/g, " ").trim();

  const submitExact = /^(submit|submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)$/i;
  const submitPhrase = /(submit application|send application|complete application|confirm\s*&\s*apply|finish\s*&\s*apply)/i;
  const navExact = /^(next|continue|save and continue|save\s*&\s*continue|proceed|review|review application|review\s*&\s*submit)$/i;
  const navPhrase = /(save and continue|save\s*&\s*continue|review application|review\s*&\s*submit)/i;

  const docs = [document];
  for (const frame of Array.from(document.querySelectorAll("iframe"))) {
    try {
      if (frame.contentDocument) docs.push(frame.contentDocument);
    } catch (_) {}
  }

  let hasTerminalSubmit = false;
  let hasForwardNav = false;
  let validationErrors = 0;
  let remainingLabels = [];

  for (const doc of docs) {
    const controls = Array.from(doc.querySelectorAll('button, input[type="submit"], input[type="button"], a[role="button"], [role="button"]'));
    for (const el of controls) {
      if (!isVisible(el)) continue;
      const txt = labelOf(el);
      if (!txt) continue;
      if (submitExact.test(txt) || submitPhrase.test(txt)) {
        hasTerminalSubmit = true;
      } else if (navExact.test(txt) || navPhrase.test(txt)) {
        hasForwardNav = true;
      }
    }

    const alerts = Array.from(doc.querySelectorAll('[role="alert"], .error, .field-error, .error-banner, [aria-invalid="true"]'));
    for (const el of alerts) {
      if (!isVisible(el)) continue;
      if (el.getAttribute("aria-invalid") === "true" || labelOf(el).length > 0) {
        validationErrors += 1;
      }
    }

    const activeStep = doc.querySelector('[aria-current="step"], .step-pill.active, [class*="step"][class*="active"]');
    if (activeStep && activeStep.parentElement) {
      const siblings = Array.from(activeStep.parentElement.children);
      const activeIdx = siblings.indexOf(activeStep);
      if (activeIdx >= 0) {
        for (let i = activeIdx + 1; i < siblings.length; i++) {
          const sib = siblings[i];
          if (!isVisible(sib)) continue;
          const cls = (sib.className || "").toString().toLowerCase();
          if (cls.includes("done") || cls.includes("complete")) continue;
          const t = labelOf(sib);
          if (t && t.length <= 60) remainingLabels.push(t);
        }
      }
    }
  }

  remainingLabels = Array.from(new Set(remainingLabels));
  return {
    has_terminal_submit: hasTerminalSubmit,
    has_forward_nav: hasForwardNav,
    stepper_has_remaining: remainingLabels.length > 0,
    remaining_stepper_labels: remainingLabels,
    visible_validation_errors: validationErrors
  };
})()
""".strip()


class DOMCompletionAudit(BaseModel):
    """Read-only CDP DOM audit snapshot of the page when the agent stopped."""

    has_terminal_submit: bool = False
    has_forward_nav: bool = False
    stepper_has_remaining: bool = False
    remaining_stepper_labels: list[str] = Field(default_factory=list)
    visible_validation_errors: int = 0


class DuplicateApplicationError(RuntimeError):
    """Raised when a target URL is already tracked and the run is declined or blocked."""


@dataclass
class RunOutcome:
    """Complete result returned by `run_application` / `run_application_async`."""

    report: ApplicationReport
    report_path: Path
    meta: RunExecutionMeta
    application_id: int | None = None
    final_status: str = ""


def _create_run_dir(base_dir: Path = Path("data/runs")) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (base_dir / timestamp).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _build_browser(
    browser_mode: BrowserMode,
    *,
    browser_profile_dir: Path,
    headless: bool,
) -> Browser:
    """Instantiate a local browser-use 1.0 Browser respecting Chrome 136+ rules."""
    if browser_mode == "chrome":
        return Browser("chrome", keep_alive=True)

    resolved_dir = browser_profile_dir.expanduser().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    return Browser(
        "chromium",
        user_data_dir=resolved_dir,
        headless=headless,
        keep_alive=True,
    )


def _format_chrome_attach_error(exc: Exception) -> str:
    return (
        f"Failed to attach to your local Chrome browser: {exc}\n"
        "How to fix:\n"
        "  1. Ensure Google Chrome is open and click 'Allow' on its remote debugging prompt "
        "(or enable remote debugging in chrome://inspect/#remote-debugging on Chrome 136+).\n"
        "  2. Or switch back to the isolated persistent browser with `--browser-mode chromium` "
        "(you can log into portals first using `apply-pilot login --url <URL>`)."
    )


def _safe_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _build_execution_meta(
    settings: Settings,
    result: Any,
    run_dir: Path,
    report_path: Path,
    llm_telemetry: ResilientLLMTelemetry | None = None,
) -> RunExecutionMeta:
    """Extract provider/model/steps/duration/cost/usage/resilience into RunExecutionMeta."""
    raw_usage = getattr(result, "usage", None)
    usage_dict: dict[str, Any] = dict(raw_usage) if raw_usage else {}

    duration_val = getattr(result, "duration_s", None)
    cost_val = getattr(result, "cost_usd", None)

    active_provider = (
        llm_telemetry.active_provider
        if llm_telemetry and llm_telemetry.active_provider
        else settings.llm_provider
    )
    active_model = (
        llm_telemetry.active_model
        if llm_telemetry and llm_telemetry.active_model
        else settings.llm_model
    )

    return RunExecutionMeta(
        provider=active_provider,
        model=active_model,
        steps=_safe_int(getattr(result, "steps", None)),
        duration_seconds=float(duration_val) if isinstance(duration_val, (int, float)) else None,
        cost_usd=float(cost_val) if isinstance(cost_val, (int, float)) else None,
        input_tokens=_safe_int(usage_dict.get("input")),
        output_tokens=_safe_int(usage_dict.get("output")),
        cache_read_tokens=_safe_int(usage_dict.get("cache_read")),
        cache_write_tokens=_safe_int(usage_dict.get("cache_write")),
        requests=_safe_int(usage_dict.get("requests")),
        run_dir=str(run_dir),
        report_path=str(report_path),
        retry_count=llm_telemetry.retry_count if llm_telemetry else 0,
        rate_limit_wait_seconds=round(llm_telemetry.rate_limit_wait_seconds, 2) if llm_telemetry else 0.0,
        fallback_used=llm_telemetry.fallback_triggered if llm_telemetry else False,
        vision_fallback_used=llm_telemetry.vision_fallback_triggered if llm_telemetry else False,
    )


async def _run_dom_completion_audit(browser: Browser) -> DOMCompletionAudit:
    """Run a compact read-only CDP DOM check without crashing if the browser disconnected."""
    try:
        cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
        resp = await asyncio.to_thread(
            cdp,
            "Runtime.evaluate",
            expression=_COMPLETION_AUDIT_JS,
            returnByValue=True,
        )
        value = resp.get("result", {}).get("value") if isinstance(resp, dict) else None
        if isinstance(value, dict):
            return DOMCompletionAudit.model_validate(value)
    except Exception as exc:
        console.print(f"[dim]Note: DOM completion audit skipped ({escape(str(exc))}).[/dim]")
    return DOMCompletionAudit()


def _audit_completion_state(
    dom_audit: DOMCompletionAudit,
    report: ApplicationReport,
    steps: int | None,
    max_steps: int,
) -> ApplicationReport:
    """Deterministically downgrade premature `ready_for_review` reports and capture remaining stages."""
    if report.status == "incomplete":
        merged_remaining = list(report.remaining_stages)
        seen = {s.strip().lower() for s in merged_remaining}
        for label in dom_audit.remaining_stepper_labels:
            clean = label.strip()
            if clean and clean.lower() not in seen:
                merged_remaining.append(clean)
                seen.add(clean.lower())
        return report.model_copy(
            update={
                "reached_final_review": False,
                "remaining_stages": merged_remaining,
                "stop_reason": report.stop_reason or "incomplete_navigation",
            }
        )

    if report.status != "ready_for_review":
        return report

    downgrade_reason: str | None = None
    detail: str = ""

    if isinstance(steps, int) and steps >= max_steps and not dom_audit.has_terminal_submit:
        downgrade_reason = "max_steps_reached"
        detail = f"step budget exhausted ({steps}/{max_steps} steps) with no terminal Submit button visible"
    elif dom_audit.has_forward_nav and not dom_audit.has_terminal_submit:
        downgrade_reason = "incomplete_navigation"
        detail = "forward navigation button (Next/Continue/Review) is visible and no terminal Submit button is present"
    elif report.remaining_stages or (dom_audit.stepper_has_remaining and not dom_audit.has_terminal_submit):
        downgrade_reason = "incomplete_navigation"
        detail = "portal stepper still has unvisited stages and no terminal Submit button is visible"
    elif not report.reached_final_review and not dom_audit.has_terminal_submit:
        downgrade_reason = "incomplete_navigation"
        detail = "reached_final_review is false and no terminal Submit button is visible on page"

    if downgrade_reason is None:
        return report.model_copy(
            update={
                "reached_final_review": True if dom_audit.has_terminal_submit else report.reached_final_review,
                "stop_reason": report.stop_reason or "reached_final_review",
            }
        )

    merged_remaining = list(report.remaining_stages)
    seen = {s.strip().lower() for s in merged_remaining}
    for label in dom_audit.remaining_stepper_labels:
        clean = label.strip()
        if clean and clean.lower() not in seen:
            merged_remaining.append(clean)
            seen.add(clean.lower())

    stage_label = report.current_stage or "unknown"
    step_str = f"{steps}/{max_steps} steps" if isinstance(steps, int) else "unknown steps"
    guard_note = (
        f"[Verification Guard] Downgraded from ready_for_review to incomplete: "
        f"stopped at stage '{stage_label}' ({step_str}); {detail}."
    )
    notes = f"{report.notes}\n{guard_note}".strip() if report.notes else guard_note

    return report.model_copy(
        update={
            "status": "incomplete",
            "reached_final_review": False,
            "remaining_stages": merged_remaining,
            "stop_reason": downgrade_reason,
            "notes": notes,
        }
    )


async def _capture_final_screenshot(browser: Browser, run_dir: Path) -> str:
    """Capture deterministic PNG screenshot of the pre-submit page via CDP."""
    try:
        cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
        resp = await asyncio.to_thread(
            cdp,
            "Page.captureScreenshot",
            format="png",
            fromSurface=True,
        )
        encoded = resp.get("data") if isinstance(resp, dict) else None
        if not encoded:
            return ""
        dest = run_dir / "final_review.png"
        dest.write_bytes(base64.b64decode(encoded))
        return str(dest)
    except Exception as exc:
        console.print(f"[yellow]Warning: could not capture final review screenshot: {escape(str(exc))}[/yellow]")
        return ""


def _extract_report(
    url: str,
    result: Any,
    *,
    max_steps: int | None = None,
) -> ApplicationReport:
    """Extract a validated ApplicationReport from AgentHistoryList with safe fallback."""
    structured = getattr(result, "structured_output", None)
    if isinstance(structured, ApplicationReport):
        return structured
    if isinstance(structured, dict):
        return ApplicationReport.model_validate(structured)

    final_text = result.final_result() if callable(getattr(result, "final_result", None)) else None
    if isinstance(final_text, str) and final_text.strip():
        try:
            parsed = json.loads(final_text)
            if isinstance(parsed, dict):
                return ApplicationReport.model_validate(parsed)
        except Exception:
            pass

    status_attr = getattr(result, "status", "error")
    error_attr = getattr(result, "error", None)
    partial_attr = getattr(result, "partial", None)
    steps_attr = _safe_int(getattr(result, "steps", None))
    error_lower = str(error_attr).lower() if error_attr else ""

    notes_parts = [f"Agent ended with status='{status_attr}' without a valid ApplicationReport."]
    if error_attr:
        notes_parts.append(f"Error: {error_attr}")
    if partial_attr:
        notes_parts.append(f"Partial checkpoint: {partial_attr}")
    elif final_text:
        notes_parts.append(f"Raw output: {final_text[:1000]}")

    is_auth_or_not_found = any(
        tok in error_lower
        for tok in (
            "401",
            "403",
            "404",
            "invalid api key",
            "api_key_invalid",
            "authentication",
            "permission_denied",
            "model not found",
            "unauthenticated",
        )
    )
    is_max_steps = (
        status_attr == "max_steps"
        or "usagelimitexceeded" in error_lower
        or "request_limit" in error_lower
        or (
            not is_auth_or_not_found
            and max_steps is not None
            and steps_attr is not None
            and steps_attr >= max_steps
        )
    )

    if is_max_steps:
        return ApplicationReport(
            url=url,
            status="incomplete",
            filled_fields=[],
            flagged_fields=[],
            resume_uploaded=False,
            stopped_before_submit=True,
            notes=" ".join(notes_parts),
            reached_final_review=False,
            stop_reason="max_steps_reached",
        )

    return ApplicationReport(
        url=url,
        status="failed",
        filled_fields=[],
        flagged_fields=[],
        resume_uploaded=False,
        stopped_before_submit=True,
        notes=" ".join(notes_parts),
        stop_reason="failed",
    )


def _print_duplicate_warning(existing: list[ApplicationRecord]) -> None:
    table = Table(title="Duplicate URL Already Tracked", show_lines=True, border_style="yellow")
    table.add_column("ID", style="cyan")
    table.add_column("Status", style="yellow")
    table.add_column("Company", style="white")
    table.add_column("Role", style="white")
    table.add_column("Created", style="dim")
    for rec in existing:
        table.add_row(
            str(rec.id),
            escape(rec.status),
            escape(rec.company or "-"),
            escape(rec.role_title or "-"),
            escape(rec.created_at),
        )
    console.print(table)


def _print_summary(
    report: ApplicationReport,
    meta: RunExecutionMeta,
    report_path: Path,
) -> None:
    """Render a clean terminal summary of the application fill run."""
    status_style = {
        "ready_for_review": "bold green",
        "incomplete": "bold yellow",
        "blocked_auth_or_captcha": "bold yellow",
        "failed": "bold red",
    }.get(report.status, "bold")

    submit_text = (
        "[green]YES[/green]"
        if report.stopped_before_submit
        else "[bold red]NO — VERIFY IMMEDIATELY[/bold red]"
    )
    resume_text = "[green]YES[/green]" if report.resume_uploaded else "[yellow]NO[/yellow]"
    stage_text = escape(report.current_stage) if report.current_stage else "-"

    header_lines = [
        f"URL: {escape(report.url)}",
        f"Status: [{status_style}]{report.status}[/{status_style}]"
        + (f" ({escape(report.stop_reason)})" if report.stop_reason else ""),
        f"Resume Uploaded: {resume_text}    Stopped Before Submit: {submit_text}",
        f"Selected Resume: {escape(report.selected_resume_label)}"
        + (f" ({escape(report.selected_resume_path)})" if report.selected_resume_path else ""),
        f"Pages Visited: {report.pages_visited}    Current Stage: {stage_text}",
        f"Report Saved: {escape(str(report_path))}",
    ]
    if report.screenshot_path:
        header_lines.append(f"Screenshot Saved: {escape(report.screenshot_path)}")
    if report.qa_memory_hits:
        header_lines.append("Q&A Memory Hits: " + escape(", ".join(report.qa_memory_hits)))

    metrics: list[str] = []
    if meta.provider or meta.model:
        metrics.append(f"Model: {escape(meta.provider)}/{escape(meta.model)}")
    if meta.steps is not None:
        metrics.append(f"Steps: {meta.steps}")
    if meta.duration_seconds is not None:
        metrics.append(f"Duration: {meta.duration_seconds:.1f}s")
    if meta.cost_usd is not None:
        metrics.append(f"Cost: ${meta.cost_usd:.5f}")
    elif meta.input_tokens is not None or meta.output_tokens is not None:
        metrics.append("Cost: n/a")

    token_parts: list[str] = []
    if meta.input_tokens is not None:
        token_parts.append(f"in={meta.input_tokens}")
    if meta.output_tokens is not None:
        token_parts.append(f"out={meta.output_tokens}")
    if meta.cache_read_tokens is not None:
        token_parts.append(f"cache_read={meta.cache_read_tokens}")
    if meta.requests is not None:
        token_parts.append(f"req={meta.requests}")
    if token_parts:
        metrics.append("Tokens: " + ", ".join(token_parts))

    if meta.retry_count > 0 or meta.fallback_used:
        res_bits = [f"Retries: {meta.retry_count}"]
        if meta.rate_limit_wait_seconds > 0:
            res_bits.append(f"waited {meta.rate_limit_wait_seconds:.1f}s")
        if meta.fallback_used:
            res_bits.append(f"Fallback: {escape(meta.provider)}/{escape(meta.model)}")
        metrics.append(" | ".join(res_bits))

    if meta.vision_fallback_used:
        metrics.append("Vision fallback: text-only")

    if metrics:
        header_lines.append(" | ".join(metrics))

    console.print()
    if report.status == "incomplete":
        rem_text = ", ".join(report.remaining_stages) if report.remaining_stages else "unknown"
        console.print(
            Panel(
                f"[bold yellow]INCOMPLETE APPLICATION — Form NOT finished![/bold yellow]\n"
                f"Stopped at stage: {stage_text}\n"
                f"Remaining stages: {escape(rem_text)}\n"
                "Review and finish remaining steps manually in Chrome before closing.",
                title="Action Required",
                border_style="bold yellow",
            )
        )

    console.print(Panel("\n".join(header_lines), title="ApplyPilot Run Summary", border_style="cyan"))

    ctx = report.job_context
    if ctx and any([ctx.company, ctx.role_title, ctx.location, ctx.key_requirements, ctx.summary]):
        ctx_lines = [
            f"[bold]Company:[/bold] {escape(ctx.company or '-')}",
            f"[bold]Role:[/bold] {escape(ctx.role_title or '-')}",
            f"[bold]Location:[/bold] {escape(ctx.location or '-')}",
        ]
        if ctx.key_requirements:
            ctx_lines.append(
                "[bold]Key Requirements:[/bold] " + escape(", ".join(ctx.key_requirements))
            )
        if ctx.summary:
            ctx_lines.append(f"[bold]Summary:[/bold] {escape(ctx.summary)}")
        console.print(Panel("\n".join(ctx_lines), title="Job Context", border_style="blue"))

    filled_table = Table(title=f"Filled Fields ({len(report.filled_fields)})", show_lines=True)
    filled_table.add_column("Field Name", style="cyan")
    filled_table.add_column("Value Used", style="white")
    if report.filled_fields:
        for entry in report.filled_fields:
            filled_table.add_row(escape(entry.field_name), escape(entry.value_used))
    else:
        filled_table.add_row("(none)", "-")
    console.print(filled_table)

    if report.tailored_responses:
        tailored_table = Table(
            title=f"Tailored Responses ({len(report.tailored_responses)})",
            show_lines=True,
        )
        tailored_table.add_column("Field", style="cyan")
        tailored_table.add_column("Question", style="dim")
        tailored_table.add_column("Drafted Answer", style="white")
        tailored_table.add_column("Grounded Sources", style="green")
        for item in report.tailored_responses:
            tailored_table.add_row(
                escape(item.field_name),
                escape(item.question),
                escape(item.answer),
                escape(", ".join(item.grounded_sources) or "-"),
            )
        console.print(tailored_table)

    flagged_table = Table(
        title=f"Flagged Fields — Human Review Required ({len(report.flagged_fields)})",
        show_lines=True,
    )
    flagged_table.add_column("Field Name", style="yellow")
    flagged_table.add_column("Reason", style="white")
    if report.flagged_fields:
        for entry in report.flagged_fields:
            flagged_table.add_row(escape(entry.field_name), escape(entry.reason))
    else:
        flagged_table.add_row("(none)", "-")
    console.print(flagged_table)

    if report.human_interventions:
        interventions_table = Table(
            title=f"Human Interventions ({len(report.human_interventions)})",
            show_lines=True,
        )
        interventions_table.add_column("Category", style="magenta")
        interventions_table.add_column("Field", style="cyan")
        interventions_table.add_column("Question", style="white")
        interventions_table.add_column("Human Response", style="green")
        for item in report.human_interventions:
            interventions_table.add_row(
                escape(item.category),
                escape(item.field_name or "-"),
                escape(item.question),
                escape(item.human_response),
            )
        console.print(interventions_table)

    if report.notes:
        console.print(Panel(escape(report.notes), title="Agent Notes", border_style="dim"))


def _should_pause_for_review(settings: Settings, wait_for_human: bool, result: Any) -> bool:
    """Skip review pause when headless, disabled, or failed before taking any browser steps."""
    if settings.headless or not wait_for_human:
        return False
    steps = getattr(result, "steps", None)
    if steps == 0:
        console.print(
            "[yellow]Agent stopped at step 0 before interacting with the browser; "
            "skipping review pause and closing browser.[/yellow]"
        )
        return False
    return True


async def _prompt_learn_interventions(
    interventions: list[HumanInterventionLog],
    qa_store: QAMemoryStore,
    *,
    company: str | None = None,
) -> list[QAEntry]:
    """Offer opt-in saving of concrete `missing_required_field` answers to the Q&A bank."""
    learnable = extract_learnable_interventions(interventions)
    if not learnable:
        return []

    saved: list[QAEntry] = []
    console.print()
    console.print(
        Panel(
            f"Found {len(learnable)} concrete answer(s) provided during this run.\n"
            f"Q&A Bank Path: {escape(str(qa_store.path))}",
            title="Save Answers to Q&A Memory? (Opt-In)",
            border_style="green",
        )
    )

    for item in learnable:
        label = item.field_name or item.question
        console.print(f"\n[bold cyan]Field:[/bold cyan] {escape(label)}")
        console.print(f"[dim]Question:[/dim] {escape(item.question)}")
        console.print(f"[bold green]Answer:[/bold green] {escape(item.human_response)}")
        try:
            choice = await asyncio.to_thread(
                input,
                "Save to Q&A memory? [g=global / c=company-only / n=no] (default: n): ",
            )
        except (EOFError, KeyboardInterrupt):
            console.print("[dim]Skipped remaining learning prompts.[/dim]")
            break

        norm = choice.strip().lower()
        if norm in ("g", "global"):
            entry = qa_store.upsert(
                field_key=label,
                question=item.question,
                answer=item.human_response,
                scope="global",
                source="human_intervention",
            )
            saved.append(entry)
            console.print(
                f"[green]Saved globally as[/green] {escape(entry.field_key)} ({escape(entry.id)})"
            )
        elif norm in ("c", "company"):
            target_company = company.strip() if company and company.strip() else ""
            if not target_company:
                try:
                    raw_co = await asyncio.to_thread(input, "Company name for scoping: ")
                    target_company = raw_co.strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("[dim]Skipped remaining learning prompts.[/dim]")
                    break
            if not target_company:
                console.print("[yellow]No company name given; skipped saving this entry.[/yellow]")
                continue
            entry = qa_store.upsert(
                field_key=label,
                question=item.question,
                answer=item.human_response,
                scope="company",
                company=target_company,
                source="human_intervention",
            )
            saved.append(entry)
            console.print(
                f"[green]Saved for {escape(entry.company or target_company)} as[/green] "
                f"{escape(entry.field_key)} ({escape(entry.id)})"
            )
        else:
            console.print("[dim]Skipped.[/dim]")

    return saved


async def _graceful_stop_browser(
    browser: Browser,
    *,
    browser_mode: BrowserMode,
    session_store: BrowserSessionStore | None = None,
    save_session: bool = False,
    replace_domains: set[str] | None = None,
    force_reset_saved_at: bool = False,
    purge_domains: set[str] | None = None,
) -> None:
    """Optionally purge or persist cookies, gracefully close managed Chromium to flush WAL files, then stop."""
    if purge_domains and session_store is not None:
        try:
            purged = session_store.purge_domains(purge_domains)
            if purged > 0:
                console.print(
                    f"[yellow]Saved session for {escape(', '.join(sorted(purge_domains)))} "
                    f"hit auth block; auto-cleaned {purged} stale cookie(s).[/yellow]"
                )
        except Exception as exc:
            console.print(f"[yellow]Warning while cleaning invalidated session: {escape(str(exc))}[/yellow]")
    elif save_session and session_store is not None:
        try:
            saved_count, domain_count = await save_browser_session(
                browser,
                session_store,
                replace_domains=replace_domains,
                force_reset_saved_at=force_reset_saved_at,
            )
            if saved_count > 0:
                console.print(
                    f"[dim]Saved {saved_count} session cookies across {domain_count} domain(s).[/dim]"
                )
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            console.print(f"[yellow]Warning while saving session cookies: {escape(str(exc))}[/yellow]")

    if browser_mode == "chromium":
        try:
            cdp = browser._cdp()  # noqa: SLF001 - verified allowed by browser_harness daemon
            await asyncio.to_thread(cdp, "Browser.close")
            await asyncio.sleep(0.6)
        except Exception:
            pass

    try:
        await browser.stop()
    except Exception as exc:
        console.print(f"[yellow]Warning while closing browser: {escape(str(exc))}[/yellow]")


async def _prompt_status_confirmation(
    tracker: ApplicationTracker,
    app_id: int,
    report_status: str,
) -> str:
    """Prompt the user to update the tracked application status after manual review."""
    if report_status == "incomplete":
        default_code = "i"
        default_status: ApplicationStatus = "incomplete"
    elif report_status in ("failed", "blocked_auth_or_captcha"):
        default_code = "f"
        default_status = "failed"
    else:
        default_code = "r"
        default_status = "ready_for_review"
    try:
        raw = await asyncio.to_thread(
            input,
            f"Mark application #{app_id} status? "
            f"[s=submitted / r=ready_for_review / i=incomplete / k=skipped / f=failed] (default: {default_code}): ",
        )
    except (EOFError, KeyboardInterrupt):
        return report_status

    choice = raw.strip().lower()
    mapping: dict[str, ApplicationStatus] = {
        "s": "submitted",
        "submitted": "submitted",
        "r": "ready_for_review",
        "ready_for_review": "ready_for_review",
        "i": "incomplete",
        "incomplete": "incomplete",
        "k": "skipped",
        "skipped": "skipped",
        "f": "failed",
        "failed": "failed",
    }
    if not choice:
        chosen: ApplicationStatus = default_status
    elif choice in mapping:
        chosen = mapping[choice]
    else:
        console.print(
            f"[yellow]Unrecognized choice {escape(choice)!r}; keeping '{escape(report_status)}'.[/yellow]"
        )
        return report_status

    tracker.update_status(app_id, chosen)
    console.print(f"[green]Updated application #{app_id} status ->[/green] {chosen}")
    return chosen


async def run_application_async(
    url: str,
    profile_path: Path,
    settings: Settings,
    *,
    dry_run: bool = True,
    runs_dir: Path = Path("data/runs"),
    wait_for_human: bool = True,
    interactive: bool = True,
    learn: bool = True,
    qa_bank_path: Path | None = None,
    isolate_qa_bank: bool = False,
    session_state_path: Path | None = None,
    persist_session: bool = True,
    isolate_session: bool = False,
    tracker_db_path: Path | None = None,
    force: bool = False,
    confirm_status: bool = True,
    resume_label: str | None = None,
    bridge: InteractionBridge | None = None,
) -> RunOutcome:
    """Validate inputs, route resume, dedup-check SQLite, launch browser, run agent, audit, screenshot & track."""
    os.environ["ANONYMIZED_TELEMETRY"] = "true" if settings.anonymized_telemetry else "false"

    active_bridge: InteractionBridge = bridge if bridge is not None else CLIInteractionBridge()
    is_web_bridge = not isinstance(active_bridge, CLIInteractionBridge)
    if isinstance(active_bridge, WebInteractionBridge):
        active_bridge.bind_loop()

    def _emit_sync(event_type: str, payload: dict[str, Any]) -> None:
        if is_web_bridge:
            active_bridge.emit_threadsafe(event_type, payload)  # type: ignore[arg-type]

    validated_url = validate_http_url(url)
    profile = load_profile(profile_path)
    initial_resume = select_best_resume(profile, job_context=None, explicit_label=resume_label)
    if is_web_bridge:
        llm, llm_telemetry = create_resilient_llm(settings, event_callback=_emit_sync)
    else:
        llm, llm_telemetry = create_resilient_llm(settings)

    tracker = ApplicationTracker(tracker_db_path) if tracker_db_path is not None else None
    if tracker is not None and not force:
        existing = tracker.find_existing_by_url(validated_url)
        if existing:
            if not interactive or settings.headless:
                _print_duplicate_warning(existing)
                raise DuplicateApplicationError(
                    f"URL already tracked as application #{existing[0].id} "
                    f"({existing[0].status}). Pass --force to run anyway."
                )
            proceed = await active_bridge.confirm_duplicate(existing)
            if not proceed:
                if is_web_bridge:
                    raise DuplicateApplicationError(
                        f"URL already tracked as application #{existing[0].id} "
                        f"({existing[0].status}). Enable 'Force duplicate' to run anyway."
                    )
                raise DuplicateApplicationError("Aborted by user (duplicate URL already tracked).")

    if isolate_qa_bank:
        qa_store: QAMemoryStore | None = None
        qa_entries: list[QAEntry] = []
        effective_learn = False
        console.print("[dim]QA Bank: isolated (pass --qa-bank PATH to persist test learning)[/dim]")
    else:
        qa_store = QAMemoryStore(qa_bank_path if qa_bank_path is not None else settings.qa_bank_path)
        qa_entries = qa_store.get_prompt_entries(max_entries=25)
        effective_learn = learn

    session_store: BrowserSessionStore | None = None
    if isolate_session:
        console.print("[dim]Session Store: isolated (pass --session-file PATH to persist test cookies)[/dim]")
    elif persist_session and settings.browser_mode == "chromium":
        session_store = BrowserSessionStore(
            session_state_path if session_state_path is not None else settings.session_state_path,
            session_ttl_hours=settings.session_cookie_ttl_hours,
            idle_prune_days=settings.session_idle_prune_days,
        )

    run_dir = _create_run_dir(runs_dir)
    browser = _build_browser(
        settings.browser_mode,
        browser_profile_dir=settings.browser_profile_dir,
        headless=settings.headless,
    )

    state = AgentRunState(
        selected_resume=initial_resume,
        target_url=validated_url,
        bridge=active_bridge,
    )
    tools = build_agent_tools(
        state,
        qa_store=qa_store,
        profile=profile,
        explicit_resume_label=resume_label,
        browser=browser,
        session_store=session_store,
        bridge=active_bridge,
        interactive=interactive,
        headless=settings.headless,
    )

    max_ctx = settings.agent_max_context_chars if settings.agent_max_context_chars > 0 else None
    agent = Agent(
        task=build_task_prompt(
            url=validated_url,
            profile=profile,
            dry_run=dry_run,
            qa_entries=qa_entries,
            selected_resume=initial_resume,
            explicit_resume_locked=bool(resume_label),
        ),
        llm=llm,
        browser=browser,
        tools=tools,
        output_model_schema=ApplicationReport,
        extend_system_message=build_system_message(),
        workspace=run_dir,
        max_context_chars=max_ctx,
        judge=settings.enable_judge,
    )

    result: Any = None
    browser_active = False
    run_report_status = ""
    run_outcome_emitted = False
    log_handler: BridgeLogHandler | None = None
    attached_loggers: list[logging.Logger] = []
    if isinstance(active_bridge, WebInteractionBridge):
        log_handler = BridgeLogHandler(active_bridge, level=logging.INFO)
        for logger_name in ("browser_use", "apply_pilot"):
            lgr = logging.getLogger(logger_name)
            lgr.addHandler(log_handler)
            attached_loggers.append(lgr)

    try:
        if is_web_bridge:
            await active_bridge.emit(
                "run_started",
                {
                    "url": validated_url,
                    "provider": settings.llm_provider,
                    "model": settings.llm_model,
                    "resume_label": initial_resume.label,
                    "max_steps": settings.max_steps,
                    "browser_mode": settings.browser_mode,
                    "run_dir": str(run_dir),
                },
            )

        if session_store is not None:
            saved_cookies = session_store.load_cookies()
            if saved_cookies:
                await browser.start()
                browser_active = True
                restored, skipped = await restore_cookies_to_browser(browser, saved_cookies)
                state.restored_domains = collect_registrable_domains(saved_cookies)
                dom_count = count_distinct_domains(saved_cookies)
                extra = f" ({skipped} skipped)" if skipped > 0 else ""
                restore_msg = f"Restored {restored} saved session cookies across {dom_count} domain(s){extra}."
                console.print(f"[dim]{escape(restore_msg)}[/dim]")
                _emit_sync("log", {"level": "info", "logger": "apply_pilot.session", "message": restore_msg})

        console.print(f"[cyan]Starting ApplyPilot run[/cyan] -> {escape(validated_url)}")
        console.print(
            f"[dim]Provider: {escape(settings.llm_provider)} ({escape(settings.llm_model)}) | "
            f"Browser: {settings.browser_mode} | Interactive: {interactive and not settings.headless} | "
            f"QA Bank Entries: {len(qa_entries)} | Resume: {escape(initial_resume.label)} | "
            f"Max steps: {settings.max_steps} | Headless: {settings.headless} | "
            f"Run dir: {escape(str(run_dir))}[/dim]"
        )
        _emit_sync(
            "log",
            {
                "level": "info",
                "logger": "apply_pilot.runner",
                "message": (
                    f"Starting run -> {validated_url} | {settings.llm_provider}/{settings.llm_model} "
                    f"| resume={initial_resume.label} | max_steps={settings.max_steps}"
                ),
            },
        )
        try:
            browser_active = True
            result = await agent.run(max_steps=settings.max_steps)
        except RuntimeError as exc:
            if settings.browser_mode == "chrome" and "chrome" in str(exc).lower():
                raise RuntimeError(_format_chrome_attach_error(exc)) from exc
            raise

        steps = getattr(result, "steps", None)
        if is_web_bridge and isinstance(steps, int) and steps > 0:
            await active_bridge.emit("step", {"step": steps, "message": f"Agent completed {steps} step(s)."})
        report = _extract_report(url=validated_url, result=result, max_steps=settings.max_steps)

        dom_audit = DOMCompletionAudit()
        screenshot_path = ""
        if isinstance(steps, int) and steps > 0:
            dom_audit = await _run_dom_completion_audit(browser)
            report = _audit_completion_state(dom_audit, report, steps, settings.max_steps)
            screenshot_path = await _capture_final_screenshot(browser, run_dir)

        final_resume = state.selected_resume or initial_resume
        report = apply_runtime_state(
            report,
            runtime_interventions=state.interventions,
            runtime_job_context=state.job_context,
            runtime_memory_hits=state.memory_hits,
            runtime_selected_resume_label=final_resume.label,
            runtime_selected_resume_path=str(final_resume.path),
            runtime_screenshot_path=screenshot_path,
        )

        report_path = run_dir / "report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        meta = _build_execution_meta(
            settings,
            result,
            run_dir,
            report_path,
            llm_telemetry=llm_telemetry,
        )

        app_id: int | None = None
        final_status = report.status
        run_report_status = report.status
        if tracker is not None:
            app_id = tracker.record_run(
                report=report,
                meta=meta,
                resume_path=final_resume.path,
                resume_label=final_resume.label,
            )

        _print_summary(report=report, meta=meta, report_path=report_path)

        if tracker is not None and app_id is not None:
            console.print(
                f"[dim]Tracked in SQLite as application #{app_id} ({escape(str(tracker.db_path))})[/dim]"
            )
            _emit_sync(
                "log",
                {
                    "level": "info",
                    "logger": "apply_pilot.runner",
                    "message": f"Tracked as application #{app_id} ({report.status})",
                },
            )
            if report.job_context and report.job_context.company and report.job_context.role_title:
                similar = tracker.find_similar_company_role(
                    report.job_context.company,
                    report.job_context.role_title,
                    exclude_id=app_id,
                )
                if similar:
                    ids_str = ", ".join(f"#{rec.id} ({rec.status})" for rec in similar[:5])
                    sim_msg = f"Note: Similar company + role already exists under a different URL: {ids_str}"
                    console.print(
                        "[yellow]Note: Similar company + role already exists under a different URL:[/yellow] "
                        f"{escape(ids_str)}"
                    )
                    _emit_sync("log", {"level": "warning", "logger": "apply_pilot.runner", "message": sim_msg})

        if effective_learn and qa_store is not None and interactive and not settings.headless and steps != 0:
            detected_company = report.job_context.company if report.job_context else None
            if is_web_bridge:
                learnable = extract_learnable_interventions(state.interventions)
                if learnable:
                    candidates_payload = [
                        {
                            "field_key": item.field_name or item.question,
                            "field_name": item.field_name or "",
                            "question": item.question,
                            "answer": item.human_response,
                        }
                        for item in learnable
                    ]
                    decisions = await active_bridge.prompt_qa_learning(
                        candidates_payload,
                        detected_company=detected_company,
                        qa_bank_path=str(qa_store.path),
                    )
                    for decision in decisions:
                        scope = str(decision.get("scope", "skip")).strip().lower()
                        if scope not in ("global", "company"):
                            continue
                        field_key = str(decision.get("field_key", "")).strip()
                        question = str(decision.get("question", "")).strip()
                        answer = str(decision.get("answer", "")).strip()
                        company_val = str(decision.get("company", detected_company or "")).strip()
                        if not field_key or not answer:
                            continue
                        if scope == "company" and not company_val:
                            continue
                        saved_entry = qa_store.upsert(
                            field_key=field_key,
                            question=question,
                            answer=answer,
                            scope=scope,  # type: ignore[arg-type]
                            company=company_val if scope == "company" else None,
                            source="human_intervention",
                        )
                        _emit_sync(
                            "log",
                            {
                                "level": "info",
                                "logger": "apply_pilot.qa",
                                "message": f"Saved Q&A memory '{saved_entry.field_key}' ({saved_entry.scope})",
                            },
                        )
            else:
                await _prompt_learn_interventions(
                    state.interventions,
                    qa_store,
                    company=detected_company,
                )

        if is_web_bridge:
            should_wait_web = (
                not settings.headless
                and steps != 0
                and (wait_for_human or (tracker is not None and app_id is not None and confirm_status))
            )
            if should_wait_web:
                chosen_status = await active_bridge.wait_for_review_and_status(
                    app_id,
                    report,
                    report.status,
                )
                review_notes = active_bridge.pop_review_notes()
                if (
                    chosen_status is not None
                    and tracker is not None
                    and app_id is not None
                ):
                    try:
                        updated = tracker.update_status(
                            app_id,
                            chosen_status,  # type: ignore[arg-type]
                            notes=review_notes,
                        )
                        final_status = updated.status
                    except (ValueError, LookupError) as exc:
                        _emit_sync(
                            "log",
                            {"level": "warning", "logger": "apply_pilot.runner", "message": str(exc)},
                        )
        else:
            if _should_pause_for_review(settings, wait_for_human, result):
                console.print()
                try:
                    await asyncio.to_thread(
                        input,
                        "Review the filled form in Chrome. Press Enter here to close the browser...",
                    )
                except (EOFError, KeyboardInterrupt):
                    pass

            if (
                tracker is not None
                and app_id is not None
                and confirm_status
                and interactive
                and not settings.headless
                and steps != 0
            ):
                final_status = await _prompt_status_confirmation(tracker, app_id, report.status)

        outcome = RunOutcome(
            report=report,
            report_path=report_path,
            meta=meta,
            application_id=app_id,
            final_status=final_status,
        )
        if is_web_bridge:
            run_outcome_emitted = True
            await active_bridge.emit(
                "run_finished",
                {
                    "application_id": app_id,
                    "status": final_status,
                    "report_status": report.status,
                    "url": report.url,
                    "stop_reason": report.stop_reason,
                    "meta": meta.model_dump(mode="json"),
                    "has_screenshot": bool(report.screenshot_path),
                },
            )
        return outcome
    except BaseException as exc:
        if is_web_bridge and not run_outcome_emitted:
            run_outcome_emitted = True
            is_cancel = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
            err_msg = "Run aborted by user." if is_cancel else str(exc)
            active_bridge.emit_threadsafe(
                "error" if not is_cancel else "log",
                {"level": "error" if not is_cancel else "warning", "message": err_msg},
            )
            active_bridge.emit_threadsafe(
                "run_finished",
                {
                    "application_id": None,
                    "status": "aborted" if is_cancel else "failed",
                    "report_status": "failed",
                    "url": validated_url,
                    "stop_reason": "aborted" if is_cancel else err_msg[:300],
                },
            )
        raise
    finally:
        if log_handler is not None:
            for lgr in attached_loggers:
                try:
                    lgr.removeHandler(log_handler)
                except Exception:
                    pass
            log_handler.close()

        purge_set: set[str] | None = None
        if run_report_status == "blocked_auth_or_captcha" and session_store is not None:
            dom = extract_registrable_domain(validated_url)
            if dom:
                purge_set = {dom}
        await _graceful_stop_browser(
            browser,
            browser_mode=settings.browser_mode,
            session_store=session_store,
            save_session=browser_active and session_store is not None and purge_set is None,
            purge_domains=purge_set,
        )


def run_application(
    url: str,
    profile_path: Path,
    settings: Settings,
    *,
    dry_run: bool = True,
    runs_dir: Path = Path("data/runs"),
    wait_for_human: bool = True,
    interactive: bool = True,
    learn: bool = True,
    qa_bank_path: Path | None = None,
    isolate_qa_bank: bool = False,
    session_state_path: Path | None = None,
    persist_session: bool = True,
    isolate_session: bool = False,
    tracker_db_path: Path | None = None,
    force: bool = False,
    confirm_status: bool = True,
    resume_label: str | None = None,
    bridge: InteractionBridge | None = None,
) -> RunOutcome:
    """Synchronous entry point for running an application fill job."""
    return asyncio.run(
        run_application_async(
            url=url,
            profile_path=profile_path,
            settings=settings,
            dry_run=dry_run,
            runs_dir=runs_dir,
            wait_for_human=wait_for_human,
            interactive=interactive,
            learn=learn,
            qa_bank_path=qa_bank_path,
            isolate_qa_bank=isolate_qa_bank,
            session_state_path=session_state_path,
            persist_session=persist_session,
            isolate_session=isolate_session,
            tracker_db_path=tracker_db_path,
            force=force,
            confirm_status=confirm_status,
            resume_label=resume_label,
            bridge=bridge,
        )
    )


async def run_login_session_async(
    url: str,
    browser_profile_dir: Path,
    *,
    session_state_path: Path | None = None,
    persist_session: bool = True,
    session_ttl_hours: float = 24.0,
    idle_prune_days: int = 30,
) -> None:
    """Open a persistent Chromium session to `<url>` for manual portal login (zero LLM cost)."""
    os.environ["ANONYMIZED_TELEMETRY"] = "false"
    validated_url = validate_http_url(url)

    browser = _build_browser(
        "chromium",
        browser_profile_dir=browser_profile_dir,
        headless=False,
    )
    resolved_dir = browser_profile_dir.expanduser().resolve()
    session_store = (
        BrowserSessionStore(
            session_state_path,
            session_ttl_hours=session_ttl_hours,
            idle_prune_days=idle_prune_days,
        )
        if persist_session and session_state_path is not None
        else None
    )
    browser_active = False

    try:
        console.print(f"[cyan]Opening persistent browser profile:[/cyan] {escape(str(resolved_dir))}")
        await browser.start()
        browser_active = True

        if session_store is not None:
            saved_cookies = session_store.load_cookies()
            if saved_cookies:
                restored, skipped = await restore_cookies_to_browser(browser, saved_cookies)
                dom_count = count_distinct_domains(saved_cookies)
                extra = f" ({skipped} skipped)" if skipped > 0 else ""
                console.print(
                    f"[dim]Restored {restored} saved session cookies across {dom_count} domain(s){extra}.[/dim]"
                )

        console.print(f"[cyan]Navigating to:[/cyan] {escape(validated_url)}")
        cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
        await asyncio.to_thread(cdp, "Page.navigate", url=validated_url)
        try:
            await asyncio.to_thread(cdp, "Page.bringToFront")
        except Exception:
            pass

        console.print()
        try:
            await asyncio.to_thread(
                input,
                "Finish logging into the portal in Chrome, then press Enter here to save session cookies and close...",
            )
        except (EOFError, KeyboardInterrupt):
            pass
    finally:
        replace_domains: set[str] | None = None
        if browser_active and session_store is not None:
            replace_domains = set()
            target_dom = extract_registrable_domain(validated_url)
            if target_dom:
                replace_domains.add(target_dom)
            try:
                final_url = await _cdp_eval(browser, "location.href", await_promise=False)
                if isinstance(final_url, str) and final_url:
                    final_dom = extract_registrable_domain(final_url)
                    if final_dom:
                        replace_domains.add(final_dom)
            except Exception:
                pass
        await _graceful_stop_browser(
            browser,
            browser_mode="chromium",
            session_store=session_store,
            save_session=browser_active and session_store is not None,
            replace_domains=replace_domains or None,
            force_reset_saved_at=True,
        )


def run_login_session(
    url: str,
    browser_profile_dir: Path,
    *,
    session_state_path: Path | None = None,
    persist_session: bool = True,
    session_ttl_hours: float = 24.0,
    idle_prune_days: int = 30,
) -> None:
    """Synchronous entry point for zero-token persistent portal login."""
    asyncio.run(
        run_login_session_async(
            url=url,
            browser_profile_dir=browser_profile_dir,
            session_state_path=session_state_path,
            persist_session=persist_session,
            session_ttl_hours=session_ttl_hours,
            idle_prune_days=idle_prune_days,
        )
    )
