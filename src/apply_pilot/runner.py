"""Local browser-use 1.0 runner with portal login, ask_human escalation, and audit reporting."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

# Mandatory: disable anonymized telemetry BEFORE importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import Agent, Browser
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from apply_pilot.config import BrowserMode, Settings
from apply_pilot.llm_factory import create_llm
from apply_pilot.prompts import build_system_message, build_task_prompt
from apply_pilot.schemas import (
    ApplicationReport,
    HumanInterventionLog,
    load_profile,
    merge_human_interventions,
)
from apply_pilot.tools import build_human_tools

console = Console()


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
        # Never pass user_data_dir or headless when attaching to the user's open Chrome.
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


def _extract_report(url: str, result: Any) -> ApplicationReport:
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
    notes_parts = [f"Agent ended with status='{status_attr}' without a valid ApplicationReport."]
    if error_attr:
        notes_parts.append(f"Error: {error_attr}")
    if partial_attr:
        notes_parts.append(f"Partial checkpoint: {partial_attr}")
    elif final_text:
        notes_parts.append(f"Raw output: {final_text[:1000]}")

    return ApplicationReport(
        url=url,
        status="failed",
        filled_fields=[],
        flagged_fields=[],
        resume_uploaded=False,
        stopped_before_submit=True,
        notes=" ".join(notes_parts),
    )


def _print_summary(
    report: ApplicationReport,
    report_path: Path,
    result: Any,
) -> None:
    """Render a clean terminal summary of the application fill run."""
    status_style = {
        "ready_for_review": "bold green",
        "blocked_auth_or_captcha": "bold yellow",
        "failed": "bold red",
    }.get(report.status, "bold")

    submit_text = (
        "[green]YES[/green]"
        if report.stopped_before_submit
        else "[bold red]NO — VERIFY IMMEDIATELY[/bold red]"
    )
    resume_text = "[green]YES[/green]" if report.resume_uploaded else "[yellow]NO[/yellow]"
    stage_text = report.current_stage or "-"

    header = (
        f"URL: {report.url}\n"
        f"Status: [{status_style}]{report.status}[/{status_style}]\n"
        f"Resume Uploaded: {resume_text}    "
        f"Stopped Before Submit: {submit_text}\n"
        f"Pages Visited: {report.pages_visited}    Current Stage: {stage_text}\n"
        f"Report Saved: {report_path}"
    )

    steps = getattr(result, "steps", None)
    duration_s = getattr(result, "duration_s", None)
    cost_usd = getattr(result, "cost_usd", None)
    usage = getattr(result, "usage", None)

    metrics: list[str] = []
    if steps is not None:
        metrics.append(f"Steps: {steps}")
    if isinstance(duration_s, (int, float)):
        metrics.append(f"Duration: {duration_s:.1f}s")
    if isinstance(cost_usd, (int, float)):
        metrics.append(f"Cost: ${cost_usd:.5f}")
    if usage:
        usage_dict = dict(usage)
        if usage_dict:
            metrics.append("Usage: " + ", ".join(f"{k}={v}" for k, v in usage_dict.items()))
    if metrics:
        header += "\n" + " | ".join(metrics)

    console.print()
    console.print(Panel(header, title="ApplyPilot Run Summary", border_style="cyan"))

    filled_table = Table(title=f"Filled Fields ({len(report.filled_fields)})", show_lines=True)
    filled_table.add_column("Field Name", style="cyan")
    filled_table.add_column("Value Used", style="white")
    if report.filled_fields:
        for entry in report.filled_fields:
            filled_table.add_row(entry.field_name, entry.value_used)
    else:
        filled_table.add_row("(none)", "-")
    console.print(filled_table)

    flagged_table = Table(
        title=f"Flagged Fields — Human Review Required ({len(report.flagged_fields)})",
        show_lines=True,
    )
    flagged_table.add_column("Field Name", style="yellow")
    flagged_table.add_column("Reason", style="white")
    if report.flagged_fields:
        for entry in report.flagged_fields:
            flagged_table.add_row(entry.field_name, entry.reason)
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
                item.category,
                item.field_name or "-",
                item.question,
                item.human_response,
            )
        console.print(interventions_table)

    if report.notes:
        console.print(Panel(report.notes, title="Agent Notes", border_style="dim"))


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


async def run_application_async(
    url: str,
    profile_path: Path,
    settings: Settings,
    *,
    dry_run: bool = True,
    runs_dir: Path = Path("data/runs"),
    wait_for_human: bool = True,
    interactive: bool = True,
) -> tuple[ApplicationReport, Path]:
    """Validate inputs, launch/attach browser via browser-use 1.0, run agent, and save report."""
    # Enforce telemetry opt-out before launching browser/agent.
    os.environ["ANONYMIZED_TELEMETRY"] = "true" if settings.anonymized_telemetry else "false"

    # Fail fast BEFORE launching browser if profile, resume PDF, or API key is invalid.
    profile = load_profile(profile_path)
    llm = create_llm(settings)

    run_dir = _create_run_dir(runs_dir)
    browser = _build_browser(
        settings.browser_mode,
        browser_profile_dir=settings.browser_profile_dir,
        headless=settings.headless,
    )

    interventions: list[HumanInterventionLog] = []
    tools = build_human_tools(
        interventions,
        interactive=interactive,
        headless=settings.headless,
    )

    agent = Agent(
        task=build_task_prompt(url=url, profile=profile, dry_run=dry_run),
        llm=llm,
        browser=browser,
        tools=tools,
        output_model_schema=ApplicationReport,
        extend_system_message=build_system_message(),
        workspace=run_dir,
        judge=settings.enable_judge,
    )

    result: Any = None
    try:
        console.print(f"[cyan]Starting ApplyPilot run[/cyan] -> {url}")
        console.print(
            f"[dim]Provider: {settings.llm_provider} ({settings.llm_model}) | "
            f"Browser: {settings.browser_mode} | Interactive: {interactive and not settings.headless} | "
            f"Max steps: {settings.max_steps} | Headless: {settings.headless} | "
            f"Run dir: {run_dir}[/dim]"
        )
        try:
            result = await agent.run(max_steps=settings.max_steps)
        except RuntimeError as exc:
            if settings.browser_mode == "chrome" and "chrome" in str(exc).lower():
                raise RuntimeError(_format_chrome_attach_error(exc)) from exc
            raise

        report = _extract_report(url=url, result=result)
        report = merge_human_interventions(report, interventions)

        report_path = run_dir / "report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        _print_summary(report=report, report_path=report_path, result=result)

        if _should_pause_for_review(settings, wait_for_human, result):
            console.print()
            try:
                await asyncio.to_thread(
                    input,
                    "Review the filled form in Chrome. Press Enter here to close the browser...",
                )
            except (EOFError, KeyboardInterrupt):
                pass

        return report, report_path
    finally:
        try:
            await browser.stop()
        except Exception as exc:
            console.print(f"[yellow]Warning while closing browser: {exc}[/yellow]")


def run_application(
    url: str,
    profile_path: Path,
    settings: Settings,
    *,
    dry_run: bool = True,
    runs_dir: Path = Path("data/runs"),
    wait_for_human: bool = True,
    interactive: bool = True,
) -> tuple[ApplicationReport, Path]:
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
        )
    )


async def run_login_session_async(url: str, browser_profile_dir: Path) -> None:
    """Open a persistent Chromium session to `<url>` for manual portal login (zero LLM cost)."""
    os.environ["ANONYMIZED_TELEMETRY"] = "false"

    browser = _build_browser(
        "chromium",
        browser_profile_dir=browser_profile_dir,
        headless=False,
    )
    resolved_dir = browser_profile_dir.expanduser().resolve()

    try:
        console.print(f"[cyan]Opening persistent browser profile:[/cyan] {resolved_dir}")
        console.print(f"[cyan]Navigating to:[/cyan] {url}")
        await browser.start()

        cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
        await asyncio.to_thread(cdp, "Page.navigate", url=url)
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
        try:
            await browser.stop()
        except Exception as exc:
            console.print(f"[yellow]Warning while closing browser: {exc}[/yellow]")


def run_login_session(url: str, browser_profile_dir: Path) -> None:
    """Synchronous entry point for zero-token persistent portal login."""
    asyncio.run(run_login_session_async(url=url, browser_profile_dir=browser_profile_dir))
