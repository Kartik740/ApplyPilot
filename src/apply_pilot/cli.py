"""Typer CLI for ApplyPilot."""

from __future__ import annotations

import ipaddress
import json
import shutil
import sqlite3
import threading
import webbrowser
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from apply_pilot.config import load_settings
from apply_pilot.qa_memory import QAMemoryStore, normalize_company
from apply_pilot.resume_router import select_best_resume
from apply_pilot.schemas import load_profile, validate_http_url
from apply_pilot.session_store import BrowserSessionStore
from apply_pilot.tracker import (
    VALID_APPLICATION_STATUSES,
    ApplicationTracker,
    EnqueueResult,
    QueueStatus,
)

app = typer.Typer(
    name="apply-pilot",
    help="Local-first human-in-the-loop AI job and internship application filling agent.",
    no_args_is_help=True,
    add_completion=False,
)

qa_app = typer.Typer(
    name="qa",
    help="Manage the local persistent Q&A memory bank (data/qa_bank.json).",
    no_args_is_help=True,
)
tracker_app = typer.Typer(
    name="tracker",
    help="Inspect, update, and export tracked applications (SQLite).",
    no_args_is_help=True,
)
queue_app = typer.Typer(
    name="queue",
    help="Manage and sequentially run the application URL queue.",
    no_args_is_help=True,
)
profile_app = typer.Typer(
    name="profile",
    help="Initialize and inspect candidate profile & resume variants.",
    no_args_is_help=True,
)
session_app = typer.Typer(
    name="session",
    help="Inspect or clear persisted browser login sessions (cookies).",
    no_args_is_help=True,
)

app.add_typer(qa_app, name="qa")
app.add_typer(tracker_app, name="tracker")
app.add_typer(queue_app, name="queue")
app.add_typer(profile_app, name="profile")
app.add_typer(session_app, name="session")

console = Console()
REPO_ROOT = Path(__file__).resolve().parents[2]


class BrowserModeOption(str, Enum):
    chromium = "chromium"
    chrome = "chrome"


class ScenarioOption(str, Enum):
    single = "single"
    multipage = "multipage"


class QAScopeOption(str, Enum):
    global_scope = "global"
    company = "company"


class LLMProviderOption(str, Enum):
    google = "google"
    openai = "openai"
    anthropic = "anthropic"
    browser_use = "browser_use"
    openrouter = "openrouter"
    groq = "groq"
    openai_compatible = "openai_compatible"


def _apply_llm_overrides(
    overrides: dict[str, object],
    *,
    provider: LLMProviderOption | None,
    model: str | None,
    fallback_provider: LLMProviderOption | None,
    fallback_model: str | None,
) -> None:
    if provider is not None:
        overrides["llm_provider"] = provider.value
    if model is not None:
        overrides["llm_model"] = model
    if fallback_provider is not None:
        overrides["llm_fallback_provider"] = fallback_provider.value
    if fallback_model is not None:
        overrides["llm_fallback_model"] = fallback_model


def _make_single_file_handler(html_bytes: bytes, route_name: str) -> type[BaseHTTPRequestHandler]:
    allowed_paths = ("/", f"/{route_name}")

    class MockATSHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in allowed_paths:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return MockATSHandler


def _start_mock_ats_server(html_path: Path) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    html_bytes = html_path.read_bytes()
    handler = _make_single_file_handler(html_bytes, html_path.name)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{port}/"


def _resolve_qa_bank_path(qa_bank: Path | None) -> Path:
    return qa_bank if qa_bank is not None else load_settings().qa_bank_path


def _resolve_tracker_db_path(db: Path | None) -> Path:
    return db if db is not None else load_settings().tracker_db_path


def _resolve_session_state_path(session_file: Path | None) -> Path:
    return session_file if session_file is not None else load_settings().session_state_path


# ---------------------------------------------------------------------------
# Session management commands
# ---------------------------------------------------------------------------


@session_app.command("status")
def session_status(
    session_file: Annotated[
        Path | None,
        typer.Option("--session-file", help="Cookie store JSON path (defaults to SESSION_STATE_PATH)."),
    ] = None,
) -> None:
    """Display saved portal domains and cookie counts (never displays cookie values)."""
    settings = load_settings()
    store = BrowserSessionStore(
        _resolve_session_state_path(session_file),
        session_ttl_hours=settings.session_cookie_ttl_hours,
        idle_prune_days=settings.session_idle_prune_days,
    )
    summary = store.get_summary()

    header = (
        f"Path: {escape(summary.path)}\n"
        f"Exists: {'yes' if summary.exists else 'no'}\n"
        f"Total Cookies: {summary.total_cookies} "
        f"(session={summary.session_cookies}, persistent={summary.persistent_cookies})\n"
        f"Distinct Domains: {summary.distinct_domains}\n"
        f"Last Updated: {escape(summary.updated_at or '-')}"
    )
    console.print(Panel(header, title="Saved Browser Sessions", border_style="cyan"))

    table = Table(title="Cookies by Domain", show_lines=False)
    table.add_column("Domain", style="cyan")
    table.add_column("Total", justify="right")
    table.add_column("Session (SSO)", justify="right", style="magenta")
    table.add_column("Persistent", justify="right", style="green")
    if summary.domains:
        for item in summary.domains:
            table.add_row(
                escape(item.domain),
                str(item.total),
                str(item.session),
                str(item.persistent),
            )
    else:
        table.add_row("(none)", "0", "0", "0")
    console.print(table)


@session_app.command("clear")
def session_clear(
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Clear only cookies matching this domain substring (e.g. amazon)."),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip confirmation prompt."),
    ] = False,
    clear_profile: Annotated[
        bool,
        typer.Option("--clear-profile", help="Also wipe the persistent browser profile directory."),
    ] = False,
    session_file: Annotated[
        Path | None,
        typer.Option("--session-file", help="Cookie store JSON path (defaults to SESSION_STATE_PATH)."),
    ] = None,
    browser_profile_dir: Annotated[
        Path | None,
        typer.Option("--browser-profile-dir", help="Profile dir to wipe when --clear-profile is set."),
    ] = None,
) -> None:
    """Clear all saved sessions or only cookies matching `--domain`."""
    if not yes:
        target_desc = f"cookies matching '{domain}'" if domain else "ALL saved browser session cookies"
        if clear_profile:
            target_desc += " AND the persistent Chromium profile directory"
        if not typer.confirm(f"Remove {target_desc}?", default=False):
            console.print("[dim]Cancelled.[/dim]")
            return

    store = BrowserSessionStore(_resolve_session_state_path(session_file))
    removed = store.clear(domain=domain)
    if domain:
        console.print(f"[green]Removed {removed} cookie(s) matching[/green] {escape(domain)}")
    else:
        console.print(f"[green]Cleared {removed} saved session cookie(s).[/green]")

    if clear_profile:
        prof_dir = (
            browser_profile_dir if browser_profile_dir is not None else load_settings().browser_profile_dir
        ).expanduser().resolve()
        if prof_dir.exists():
            shutil.rmtree(prof_dir, ignore_errors=False)
            console.print(f"[green]Removed browser profile directory:[/green] {escape(str(prof_dir))}")
        else:
            console.print(f"[dim]Browser profile directory does not exist: {escape(str(prof_dir))}[/dim]")


def _render_qa_table(entries: list, title: str) -> None:
    table = Table(title=title, show_lines=True)
    table.add_column("ID", style="dim")
    table.add_column("Field Key", style="cyan")
    table.add_column("Scope", style="magenta")
    table.add_column("Company", style="blue")
    table.add_column("Answer", style="white")
    table.add_column("Updated", style="dim")
    if entries:
        for entry in entries:
            table.add_row(
                escape(entry.id),
                escape(entry.field_key),
                escape(entry.scope),
                escape(entry.company or "-"),
                escape(entry.answer),
                escape(entry.updated_at),
            )
    else:
        table.add_row("-", "(none)", "-", "-", "-", "-")
    console.print(table)


def _render_enqueue_result(result: EnqueueResult) -> None:
    console.print(
        f"[green]Added:[/green] {len(result.added)}    "
        f"[yellow]Skipped:[/yellow] {len(result.skipped)}    "
        f"[red]Invalid:[/red] {len(result.invalid)}"
    )
    for item in result.added:
        console.print(f"  [green]+[/green] #{item.id} {escape(item.canonical_url)}")
    for item in result.skipped:
        console.print(f"  [yellow]-[/yellow] {escape(item.raw_url)} ({escape(item.reason)})")
    for item in result.invalid:
        console.print(f"  [red]x[/red] {escape(item.raw_url)} ({escape(item.reason)})")


def _format_updated_short(iso_ts: str) -> str:
    """Format ISO-8601 UTC timestamp compactly as 'YYYY-MM-DD'."""
    if len(iso_ts) >= 10:
        return iso_ts[:10]
    return iso_ts


# ---------------------------------------------------------------------------
# Profile onboarding commands
# ---------------------------------------------------------------------------


@profile_app.command("init")
def profile_init(
    out: Annotated[
        Path,
        typer.Option("--out", help="Destination path for your personal profile JSON."),
    ] = Path("data/profile.json"),
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing profile JSON file."),
    ] = False,
) -> None:
    """Copy data/profile.example.json to a local gitignored profile file and show setup checklist."""
    template = REPO_ROOT / "data" / "profile.example.json"
    if not template.exists():
        console.print(f"[bold red]Template not found:[/bold red] {escape(str(template))}")
        raise typer.Exit(code=1)

    target = out.expanduser()
    if target.exists() and not force:
        console.print(
            f"[bold red]Refusing to overwrite existing file:[/bold red] {escape(str(target))}\n"
            "Pass --force to overwrite it."
        )
        raise typer.Exit(code=1)

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(template, target)

    checklist = (
        f"Created {escape(str(target))} from template.\n\n"
        "Personalize these sections before applying:\n"
        "  • personal: name, email, phone, city/state/country, LinkedIn/GitHub/portfolio URLs\n"
        "  • education: institution, degree, major, start/graduation years, GPA & scale\n"
        "  • experience & projects: verified roles, dates, tech stacks, highlights, URLs\n"
        "  • skills & work_authorization: authorization, sponsorship, relocation, availability\n"
        "  • files.resume_pdf & files.resumes: point to your real PDFs (under data/resumes/)\n"
        "  • custom_qa: reusable standard answers\n\n"
        f"Next step: Run `apply-pilot validate --profile {escape(str(target))}`"
    )
    console.print(Panel(checklist, title="Profile Initialized", border_style="green"))


@profile_app.command("resumes")
def profile_resumes(
    profile: Annotated[
        Path | None,
        typer.Option("--profile", help="Profile JSON path (defaults to PROFILE_PATH)."),
    ] = None,
) -> None:
    """List the default resume and all configured multi-resume routing variants."""
    settings = load_settings()
    target_profile = profile if profile is not None else settings.profile_path
    try:
        candidate = load_profile(target_profile)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Profile validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Configured Resumes ({escape(str(target_profile))})", show_lines=True)
    table.add_column("Label", style="cyan", no_wrap=True)
    table.add_column("Default", style="magenta", no_wrap=True)
    table.add_column("Tags", style="white")
    table.add_column("Path", style="dim", overflow="fold")
    table.add_column("Exists", style="green", no_wrap=True)

    has_explicit_default = any(v.default for v in candidate.files.resumes.values())
    default_pdf = candidate.files.resume_pdf
    table.add_row(
        "default",
        "no" if has_explicit_default else "yes",
        "-",
        escape(str(default_pdf)),
        "yes" if default_pdf.exists() else "no",
    )
    for label, var in candidate.files.resumes.items():
        table.add_row(
            escape(label),
            "yes" if var.default else "no",
            escape(", ".join(var.tags) or "-"),
            escape(str(var.path)),
            "yes" if var.path.exists() else "no",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Q&A Memory Bank commands
# ---------------------------------------------------------------------------


@qa_app.command("list")
def qa_list(
    company: Annotated[
        str | None,
        typer.Option("--company", help="Filter to global + matching company-scoped entries."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
    ] = None,
) -> None:
    """Display saved entries in the local Q&A memory bank."""
    store = QAMemoryStore(_resolve_qa_bank_path(qa_bank))
    try:
        entries = store.load()
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Q&A bank error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    norm_co = normalize_company(company)
    if norm_co:
        entries = [
            e for e in entries if e.scope == "global" or (e.scope == "company" and e.company == norm_co)
        ]

    title = f"Q&A Memory Bank ({len(entries)} entries)" + (
        f" — {escape(norm_co)} + global" if norm_co else ""
    )
    _render_qa_table(entries, title)


@qa_app.command("add")
def qa_add(
    key: Annotated[str, typer.Option("--key", help="Field key (normalized to snake_case).")],
    question: Annotated[str, typer.Option("--question", help="Observed question or label text.")],
    answer: Annotated[str, typer.Option("--answer", help="Answer text to store.")],
    scope: Annotated[
        QAScopeOption,
        typer.Option("--scope", case_sensitive=False, help="Entry scope: global or company."),
    ] = QAScopeOption.global_scope,
    company: Annotated[
        str | None,
        typer.Option("--company", help="Company name (required when --scope company)."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
    ] = None,
) -> None:
    """Manually add or update a Q&A memory bank entry."""
    store = QAMemoryStore(_resolve_qa_bank_path(qa_bank))
    try:
        entry = store.upsert(
            field_key=key,
            question=question,
            answer=answer,
            scope=scope.value,  # type: ignore[arg-type]
            company=company,
            source="manual_cli",
        )
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Failed to save entry:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Saved[/green] {escape(entry.field_key)} "
        f"(id={escape(entry.id)}, scope={entry.scope}"
        + (f", company={escape(entry.company)}" if entry.company else "")
        + ")"
    )


@qa_app.command("search")
def qa_search(
    query: Annotated[str, typer.Argument(help="Search query (field label or question phrasing).")],
    company: Annotated[
        str | None,
        typer.Option("--company", help="Company name to include and prioritize company-scoped entries."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
    ] = None,
) -> None:
    """Search matching entries in the Q&A memory bank."""
    store = QAMemoryStore(_resolve_qa_bank_path(qa_bank))
    try:
        matches = store.search(query, company=company)
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Q&A bank error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    title = f"Q&A Search Matches for {escape(query)!r} ({len(matches)})"
    _render_qa_table(matches, title)


@qa_app.command("remove")
def qa_remove(
    id_or_key: Annotated[str, typer.Argument(help="Entry ID or field_key to remove.")],
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
    ] = None,
) -> None:
    """Remove an entry (by ID or normalized field_key) from the Q&A memory bank."""
    store = QAMemoryStore(_resolve_qa_bank_path(qa_bank))
    try:
        deleted = store.delete(id_or_key)
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Q&A bank error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if not deleted:
        console.print(f"[yellow]No entry found matching[/yellow] {escape(id_or_key)}")
        raise typer.Exit(code=1)

    console.print(f"[green]Removed entry matching[/green] {escape(id_or_key)}")


# ---------------------------------------------------------------------------
# SQLite Tracker commands
# ---------------------------------------------------------------------------


@tracker_app.command("list")
def tracker_list(
    status: Annotated[str | None, typer.Option("--status", help="Filter by application status.")] = None,
    company: Annotated[str | None, typer.Option("--company", help="Case-insensitive company substring filter.")] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=500, help="Maximum rows to display.")] = 50,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """List tracked applications."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    try:
        rows = tracker.list_applications(status=status, company=company, limit=limit)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Tracked Applications ({len(rows)})", show_lines=True, padding=(0, 0))
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Status", style="yellow", width=9, overflow="fold")
    table.add_column("Company", style="white", min_width=14)
    table.add_column("Role", style="white", min_width=18)
    table.add_column("Resume", style="magenta", max_width=8, overflow="ellipsis")
    table.add_column("Cost", justify="right", no_wrap=True)
    table.add_column("Updated", style="dim", width=10, no_wrap=True)
    if rows:
        for rec in rows:
            cost_str = f"${rec.cost_usd:.5f}" if rec.cost_usd is not None else "n/a"
            table.add_row(
                str(rec.id),
                escape(rec.status),
                escape(rec.company or "-"),
                escape(rec.role_title or "-"),
                escape(rec.resume_label or "default"),
                cost_str,
                escape(_format_updated_short(rec.updated_at)),
            )
    else:
        table.add_row("-", "(none)", "-", "-", "-", "-", "-")
    console.print(table)


@tracker_app.command("show")
def tracker_show(
    app_id: Annotated[int, typer.Argument(help="Application ID to inspect.")],
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Show full details for a tracked application."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    rec = tracker.get_application(app_id)
    if rec is None:
        console.print(f"[yellow]Application #{app_id} not found.[/yellow]")
        raise typer.Exit(code=1)

    cost_str = f"${rec.cost_usd:.5f}" if rec.cost_usd is not None else "n/a"
    lines = [
        f"[bold]ID:[/bold] #{rec.id}    [bold]Status:[/bold] {escape(rec.status)}",
        f"[bold]Company:[/bold] {escape(rec.company or '-')}",
        f"[bold]Role:[/bold] {escape(rec.role_title or '-')}",
        f"[bold]Location:[/bold] {escape(rec.location or '-')}",
        f"[bold]Canonical URL:[/bold] {escape(rec.canonical_url)}",
        f"[bold]Resume:[/bold] {escape(rec.resume_path)}"
        + (f" ({escape(rec.resume_label)})" if rec.resume_label else ""),
        f"[bold]Resume Label:[/bold] {escape(rec.resume_label or 'default')}",
        f"[bold]Provider / Model:[/bold] {escape(rec.provider or '-')} / {escape(rec.model or '-')}",
        f"[bold]Steps:[/bold] {rec.steps if rec.steps is not None else '-'}    "
        f"[bold]Duration:[/bold] {f'{rec.duration_seconds:.1f}s' if rec.duration_seconds is not None else '-'}    "
        f"[bold]Cost:[/bold] {cost_str}",
        f"[bold]Tokens:[/bold] in={rec.input_tokens if rec.input_tokens is not None else '-'}, "
        f"out={rec.output_tokens if rec.output_tokens is not None else '-'}, "
        f"cache_read={rec.cache_read_tokens if rec.cache_read_tokens is not None else '-'}, "
        f"req={rec.requests if rec.requests is not None else '-'}",
        f"[bold]Counts:[/bold] pages={rec.pages_visited or '-'}, filled={rec.filled_count}, "
        f"flagged={rec.flagged_count}, interventions={rec.intervention_count}",
        f"[bold]Report Path:[/bold] {escape(rec.report_path or '-')}",
        f"[bold]Screenshot Path:[/bold] {escape(rec.screenshot_path or '-')}",
        f"[bold]Created:[/bold] {escape(rec.created_at)}    [bold]Updated:[/bold] {escape(rec.updated_at)}",
    ]
    if rec.retry_count > 0 or rec.fallback_used:
        lines.append(
            f"[bold]Retries / Fallback:[/bold] retries={rec.retry_count}, "
            f"fallback_used={'yes' if rec.fallback_used else 'no'}"
        )
    if rec.job_summary:
        lines.append(f"[bold]Summary:[/bold] {escape(rec.job_summary)}")
    memory_hits = json.loads(rec.qa_memory_hits_json or "[]")
    if memory_hits:
        lines.append(f"[bold]Q&A Memory Hits:[/bold] {escape(', '.join(memory_hits))}")
    if rec.notes:
        lines.append(f"[bold]Notes:[/bold] {escape(rec.notes)}")

    console.print(Panel("\n".join(lines), title=f"Application #{rec.id}", border_style="cyan"))

    flagged = json.loads(rec.flagged_fields_json or "[]")
    if flagged:
        f_table = Table(title=f"Flagged Fields ({len(flagged)})", show_lines=True)
        f_table.add_column("Field", style="yellow")
        f_table.add_column("Reason", style="white")
        for item in flagged:
            f_table.add_row(escape(str(item.get("field_name", ""))), escape(str(item.get("reason", ""))))
        console.print(f_table)

    tailored = json.loads(rec.tailored_responses_json or "[]")
    if tailored:
        t_table = Table(title=f"Tailored Responses ({len(tailored)})", show_lines=True)
        t_table.add_column("Field", style="cyan")
        t_table.add_column("Question", style="dim")
        t_table.add_column("Answer", style="white")
        t_table.add_column("Sources", style="green")
        for item in tailored:
            sources = item.get("grounded_sources") or []
            t_table.add_row(
                escape(str(item.get("field_name", ""))),
                escape(str(item.get("question", ""))),
                escape(str(item.get("answer", ""))),
                escape(", ".join(str(s) for s in sources) or "-"),
            )
        console.print(t_table)


@tracker_app.command("mark")
def tracker_mark(
    app_id: Annotated[int, typer.Argument(help="Application ID to update.")],
    status: Annotated[
        str,
        typer.Argument(help=f"New status: {', '.join(sorted(VALID_APPLICATION_STATUSES))}"),
    ],
    notes: Annotated[str | None, typer.Option("--notes", help="Optional notes to store on the record.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Update the lifecycle status of a tracked application."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    try:
        updated = tracker.update_status(app_id, status.strip().lower(), notes=notes)  # type: ignore[arg-type]
    except (ValueError, LookupError) as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Updated application #{updated.id} ->[/green] {escape(updated.status)}")


@tracker_app.command("stats")
def tracker_stats(
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Show aggregate metrics and status counts across tracked applications."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    stats = tracker.get_stats()

    summary = (
        f"Total Applications: {stats.total_applications}\n"
        f"Total Steps: {stats.total_steps}\n"
        f"Total Tokens: in={stats.total_input_tokens}, out={stats.total_output_tokens}\n"
        f"Total Known Cost: ${stats.total_cost_usd:.5f} "
        f"(runs missing cost: {stats.runs_missing_cost})"
    )
    console.print(Panel(summary, title="Tracker Statistics", border_style="cyan"))

    table = Table(title="Status Breakdown", show_lines=False)
    table.add_column("Status", style="yellow")
    table.add_column("Count", justify="right", style="white")
    if stats.status_counts:
        for st, count in stats.status_counts.items():
            table.add_row(escape(st), str(count))
    else:
        table.add_row("(none)", "0")
    console.print(table)


@tracker_app.command("export")
def tracker_export(
    out: Annotated[Path, typer.Option("--out", help="Destination CSV file path.")],
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Export all tracked applications to a flat CSV file."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    count = tracker.export_csv(out)
    console.print(f"[green]Exported {count} application(s) to[/green] {escape(str(out))}")


# ---------------------------------------------------------------------------
# Batch Queue commands
# ---------------------------------------------------------------------------


@queue_app.command("add")
def queue_add(
    urls: Annotated[list[str], typer.Argument(help="One or more job/internship URLs to enqueue.")],
    note: Annotated[str, typer.Option("--note", help="Optional note attached to enqueued items.")] = "",
    force: Annotated[bool, typer.Option("--force", help="Enqueue even if already tracked or finished in queue.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Validate, canonicalize, deduplicate, and enqueue one or more application URLs."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    result = tracker.enqueue_urls(urls, note=note, force=force)
    _render_enqueue_result(result)


@queue_app.command("import")
def queue_import(
    file_path: Annotated[Path, typer.Argument(help="Text file containing 1 URL per line (# comments allowed).")],
    note: Annotated[str, typer.Option("--note", help="Optional note attached to imported items.")] = "",
    force: Annotated[bool, typer.Option("--force", help="Enqueue even if already tracked or finished in queue.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Import URLs from a text file (1 URL per line, ignoring blank lines and # comments)."""
    resolved = file_path.expanduser()
    if not resolved.exists() or not resolved.is_file():
        console.print(f"[bold red]File not found:[/bold red] {escape(str(resolved))}")
        raise typer.Exit(code=1)

    lines = resolved.read_text(encoding="utf-8").splitlines()
    urls = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]

    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    result = tracker.enqueue_urls(urls, note=note, force=force)
    _render_enqueue_result(result)


@queue_app.command("list")
def queue_list(
    status: Annotated[str | None, typer.Option("--status", help="Filter by queue status.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Display queued application URLs."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    try:
        items = tracker.list_queue(status=status)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Application Queue ({len(items)})", show_lines=True)
    table.add_column("ID", style="cyan")
    table.add_column("Status", style="yellow")
    table.add_column("Canonical URL", style="white", overflow="fold", min_width=24)
    table.add_column("App ID", justify="right")
    table.add_column("Note", style="dim")
    table.add_column("Updated", style="dim")
    if items:
        for item in items:
            table.add_row(
                str(item.id),
                escape(item.status),
                escape(item.canonical_url),
                f"#{item.application_id}" if item.application_id is not None else "-",
                escape(item.note or "-"),
                escape(item.updated_at),
            )
    else:
        table.add_row("-", "(empty)", "-", "-", "-", "-")
    console.print(table)


@queue_app.command("remove")
def queue_remove(
    queue_id: Annotated[int, typer.Argument(help="Queue item ID to remove.")],
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Remove an item from the application queue."""
    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    if not tracker.remove_queue_item(queue_id):
        console.print(f"[yellow]Queue item #{queue_id} not found.[/yellow]")
        raise typer.Exit(code=1)
    console.print(f"[green]Removed queue item #{queue_id}[/green]")


@queue_app.command("clear")
def queue_clear(
    all_items: Annotated[bool, typer.Option("--all", help="Also remove pending items (asks confirmation unless --yes).")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation prompt for --all.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
) -> None:
    """Clear completed/skipped/failed items from the queue (or all items with --all)."""
    if all_items and not yes:
        confirmed = typer.confirm("Remove ALL queue items including pending ones?", default=False)
        if not confirmed:
            console.print("[dim]Cancelled.[/dim]")
            return

    tracker = ApplicationTracker(_resolve_tracker_db_path(db))
    removed = tracker.clear_queue(only_done=not all_items)
    scope_label = "all" if all_items else "completed/skipped/failed"
    console.print(f"[green]Cleared {removed} {scope_label} queue item(s).[/green]")


@queue_app.command("run")
def queue_run(
    profile: Annotated[Path | None, typer.Option("--profile", help="Candidate profile JSON path.")] = None,
    qa_bank: Annotated[Path | None, typer.Option("--qa-bank", help="Q&A bank JSON path.")] = None,
    session_file: Annotated[Path | None, typer.Option("--session-file", help="Cookie store JSON path (defaults to SESSION_STATE_PATH).")] = None,
    no_persist_session: Annotated[bool, typer.Option("--no-persist-session", help="Disable cookie restore/save for this run.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH).")] = None,
    resume: Annotated[str | None, typer.Option("--resume", help="Explicit resume variant label override.")] = None,
    provider: Annotated[LLMProviderOption | None, typer.Option("--provider", case_sensitive=False, help="Override LLM_PROVIDER.")] = None,
    model: Annotated[str | None, typer.Option("--model", help="Override LLM_MODEL.")] = None,
    fallback_provider: Annotated[LLMProviderOption | None, typer.Option("--fallback-provider", case_sensitive=False, help="Override LLM_FALLBACK_PROVIDER.")] = None,
    fallback_model: Annotated[str | None, typer.Option("--fallback-model", help="Override LLM_FALLBACK_MODEL.")] = None,
    max_steps: Annotated[int | None, typer.Option("--max-steps", min=1, max=200, help="Override MAX_STEPS per job.")] = None,
    browser_mode: Annotated[BrowserModeOption | None, typer.Option("--browser-mode", case_sensitive=False, help="chromium or chrome.")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Process at most N pending queue items.")] = None,
    no_learn: Annotated[bool, typer.Option("--no-learn", help="Disable post-run Q&A learning prompts.")] = False,
    no_interactive: Annotated[bool, typer.Option("--no-interactive", help="Disable terminal prompts (ask_human, review pause, pacing).")] = False,
    no_confirm_status: Annotated[bool, typer.Option("--no-confirm-status", help="Skip post-review application status prompt.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Ignore pre-run duplicate warnings for tracked URLs.")] = False,
) -> None:
    """Process pending queue items strictly sequentially with human review pauses between jobs."""
    overrides: dict[str, object] = {}
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if browser_mode is not None:
        overrides["browser_mode"] = browser_mode.value
    _apply_llm_overrides(
        overrides,
        provider=provider,
        model=model,
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
    )
    settings = load_settings(**overrides)

    target_profile = profile if profile is not None else settings.profile_path
    try:
        candidate = load_profile(target_profile)
        if resume is not None:
            select_best_resume(candidate, explicit_label=resume)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    db_path = db if db is not None else settings.tracker_db_path
    tracker = ApplicationTracker(db_path)

    from apply_pilot.runner import DuplicateApplicationError, run_application

    interactive = (not no_interactive) and (not settings.headless)
    learn = (not no_learn) and interactive
    confirm_status = (not no_confirm_status) and interactive

    processed = 0
    while True:
        if limit is not None and processed >= limit:
            console.print(f"[dim]Reached --limit {limit}. Remaining pending items untouched.[/dim]")
            break

        item = tracker.next_pending_queue_item()
        if item is None:
            console.print("[green]No pending queue items remaining.[/green]")
            break

        console.print(
            f"\n[bold cyan]Queue item #{item.id}:[/bold cyan] {escape(item.raw_url)}"
        )
        tracker.update_queue_item(item.id, "processing")

        stop_queue = False
        try:
            outcome = run_application(
                url=item.raw_url,
                profile_path=target_profile,
                settings=settings,
                dry_run=True,
                wait_for_human=interactive,
                interactive=interactive,
                learn=learn,
                qa_bank_path=qa_bank,
                session_state_path=session_file,
                persist_session=not no_persist_session,
                tracker_db_path=db_path,
                force=force,
                confirm_status=confirm_status,
                resume_label=resume,
            )
        except KeyboardInterrupt:
            tracker.update_queue_item(item.id, "pending", note="Interrupted; reset to pending")
            console.print(
                f"\n[yellow]Interrupted on queue item #{item.id}; reset back to pending.[/yellow]"
            )
            raise typer.Exit(code=130) from None
        except DuplicateApplicationError as exc:
            tracker.update_queue_item(item.id, "skipped", note=str(exc))
            console.print(f"[yellow]Skipped queue item #{item.id}:[/yellow] {escape(str(exc))}")
        except Exception as exc:
            tracker.update_queue_item(item.id, "failed", note=str(exc)[:500])
            console.print(f"[bold red]Queue item #{item.id} failed:[/bold red] {escape(str(exc))}")
        else:
            status_val = outcome.final_status or outcome.report.status
            q_status: QueueStatus
            note_update: str | None = None
            if status_val == "skipped":
                q_status = "skipped"
            elif status_val == "failed":
                q_status = "failed"
            elif status_val == "incomplete":
                q_status = "failed"
                note_update = "incomplete"
            elif status_val == "blocked_auth_or_captcha":
                q_status = "failed"
                note_update = "blocked_auth_or_captcha"
                if not interactive:
                    stop_queue = True
            else:
                q_status = "completed"
            tracker.update_queue_item(
                item.id,
                q_status,
                application_id=outcome.application_id,
                note=note_update,
            )
            console.print(
                f"[dim]Queue item #{item.id} -> {q_status}"
                + (f" (app #{outcome.application_id})" if outcome.application_id is not None else "")
                + "[/dim]"
            )

        processed += 1

        if stop_queue:
            console.print(
                "[yellow]Stopped non-interactive queue after blocked_auth_or_captcha. "
                "Remaining pending items untouched.[/yellow]"
            )
            break

        next_item = tracker.next_pending_queue_item()
        if next_item is not None and (limit is None or processed < limit) and interactive:
            try:
                proceed = input("Proceed to next queued URL? [Y/n]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Paused queue. Remaining pending items untouched.[/dim]")
                break
            if proceed in ("n", "no"):
                console.print("[dim]Paused queue. Remaining pending items untouched.[/dim]")
                break


# ---------------------------------------------------------------------------
# Core commands
# ---------------------------------------------------------------------------


@app.command()
def validate(
    profile: Annotated[
        Path | None,
        typer.Option("--profile", help="Path to candidate profile JSON file."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
    ] = None,
    session_file: Annotated[
        Path | None,
        typer.Option("--session-file", help="Cookie store JSON path (defaults to SESSION_STATE_PATH)."),
    ] = None,
    no_persist_session: Annotated[
        bool,
        typer.Option("--no-persist-session", help="Disable restoring/saving SSO cookies JSON for this run."),
    ] = False,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Explicit resume variant label override."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH)."),
    ] = None,
) -> None:
    """Validate candidate profile, resume PDF, Q&A bank, tracker DB, and .env config without launching Chrome."""
    try:
        settings = load_settings()
    except ValidationError as exc:
        console.print(f"[bold red]Configuration validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    target_profile = profile if profile is not None else settings.profile_path
    try:
        candidate = load_profile(target_profile)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Profile validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    target_qa_bank = qa_bank if qa_bank is not None else settings.qa_bank_path
    qa_store = QAMemoryStore(target_qa_bank)
    try:
        qa_entries = qa_store.load()
        qa_status = (
            f"[green]OK[/green] ({escape(str(target_qa_bank))} — {len(qa_entries)} entries)"
            if qa_store.path.exists()
            else f"[green]OK[/green] ({escape(str(target_qa_bank))} — not created yet, 0 entries)"
        )
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Q&A bank validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    target_db = db if db is not None else settings.tracker_db_path
    if target_db.expanduser().exists():
        try:
            row_count = ApplicationTracker(target_db).count_applications()
            db_status = f"[green]OK[/green] ({escape(str(target_db))} — {row_count} rows)"
        except sqlite3.Error as exc:
            console.print(f"[bold red]Tracker DB validation failed:[/bold red]\n{escape(str(exc))}")
            raise typer.Exit(code=1) from exc
    else:
        db_status = f"[green]OK[/green] ({escape(str(target_db))} — not created yet, 0 rows)"

    env_exists = Path(".env").exists()
    api_key_set = settings.get_api_key() is not None
    key_env = settings.api_key_env_var()

    table = Table(title="ApplyPilot Validation Report", show_lines=False)
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="white")

    table.add_row("Profile JSON", f"[green]OK[/green] ({escape(str(target_profile.resolve()))})")
    table.add_row(
        "Candidate",
        escape(f"{candidate.personal.full_name} <{candidate.personal.email}>"),
    )
    table.add_row(
        "Profile Sections",
        f"edu={len(candidate.education)}, exp={len(candidate.experience)}, "
        f"projects={len(candidate.projects)}, skills={len(candidate.skills)}, "
        f"custom_qa={len(candidate.custom_qa)}",
    )
    table.add_row("Resume PDF", f"[green]OK[/green] ({escape(str(candidate.files.resume_pdf))})")
    if candidate.files.resumes:
        variants_desc = ", ".join(
            f"{lbl}{'*' if var.default else ''}" for lbl, var in candidate.files.resumes.items()
        )
        table.add_row("Resume Variants", escape(f"{len(candidate.files.resumes)} ({variants_desc})"))
    else:
        table.add_row("Resume Variants", "single default resume")
    table.add_row("QA Bank", qa_status)
    table.add_row("Tracker DB", db_status)
    table.add_row(
        ".env File",
        "[green]Found[/green]" if env_exists else "[yellow]Not found (using defaults)[/yellow]",
    )
    table.add_row("LLM Provider / Model", f"{settings.llm_provider} / {settings.llm_model}")
    active_base_url = settings.get_base_url(settings.llm_provider)
    if active_base_url or settings.llm_provider == "openai_compatible":
        table.add_row(
            "LLM Base URL",
            escape(active_base_url)
            if active_base_url
            else "[red]Missing (set LLM_BASE_URL)[/red]",
        )
    fb_provider = settings.effective_fallback_provider()
    try:
        chain = settings.parse_fallback_chain()
    except ValueError as exc:
        console.print(f"[bold red]Fallback chain error:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if settings.llm_fallback_chain:
        chain_parts = []
        for p, m in chain:
            key_ok = settings.get_api_key(p) is not None
            suffix = "" if key_ok else f" [yellow](missing {settings.api_key_env_var(p)})[/yellow]"
            chain_parts.append(f"{escape(p)}|{escape(m)}{suffix}")
        table.add_row("LLM Fallback Chain", ", ".join(chain_parts) if chain_parts else "none")
    elif fb_provider and settings.llm_fallback_model:
        fb_key_env = settings.api_key_env_var(fb_provider)
        fb_key_ok = settings.get_api_key(fb_provider) is not None
        fb_status = f"{fb_provider} / {settings.llm_fallback_model}"
        if fb_key_ok:
            fb_status += f" [green]({fb_key_env} configured)[/green]"
        else:
            fb_status += f" [yellow](WARNING: {fb_key_env} not set!)[/yellow]"
        table.add_row("Fallback Provider / Model", fb_status)
    else:
        table.add_row("LLM Fallback Chain", "none")

    effective_pace = settings.get_min_request_interval(settings.llm_provider)
    pace_mode = (
        f"manual ({effective_pace}s)"
        if settings.llm_min_request_interval_sec > 0
        else (f"auto ({effective_pace}s)" if settings.llm_auto_pace else "off")
    )
    table.add_row(
        "LLM Resilience",
        escape(
            f"retries={settings.llm_max_retries}, base={settings.llm_retry_base_delay_sec}s, "
            f"max_wait={settings.llm_max_retry_wait_sec}s, fast_failover={settings.llm_fast_failover_wait_sec}s, "
            f"pacing={pace_mode}"
        ),
    )
    table.add_row(
        "Max Context Chars",
        str(settings.agent_max_context_chars) if settings.agent_max_context_chars > 0 else "disabled",
    )
    table.add_row(
        f"API Key ({key_env})",
        "[green]Configured[/green]"
        if api_key_set
        else "[yellow]Not set (required for test-local / apply)[/yellow]",
    )
    table.add_row(
        "Telemetry Disabled",
        "[green]Yes[/green]" if not settings.anonymized_telemetry else "[yellow]No[/yellow]",
    )
    table.add_row("Browser Mode", settings.browser_mode)
    table.add_row(
        "Runtime Flags",
        f"max_steps={settings.max_steps}, headless={settings.headless}, enable_judge={settings.enable_judge}",
    )
    table.add_row("Browser Profile Dir", escape(str(settings.browser_profile_dir.expanduser().resolve())))
    session_summary = BrowserSessionStore(
        settings.session_state_path,
        session_ttl_hours=settings.session_cookie_ttl_hours,
        idle_prune_days=settings.session_idle_prune_days,
    ).get_summary()
    ttl_note = f"ttl={settings.session_cookie_ttl_hours:g}h, idle_prune={settings.session_idle_prune_days}d"
    if session_summary.exists:
        table.add_row(
            "Session Store",
            escape(
                f"OK ({settings.session_state_path} — {session_summary.total_cookies} cookies across "
                f"{session_summary.distinct_domains} domains; {ttl_note})"
            ),
        )
    else:
        table.add_row(
            "Session Store",
            escape(f"OK ({settings.session_state_path} — not created yet, 0 cookies; {ttl_note})"),
        )

    console.print(table)
    console.print("[bold green]Validation passed.[/bold green]")
    if not api_key_set:
        console.print(
            f"[dim]Next step: Copy .env.example to .env and set {key_env} before running `apply-pilot test-local`.[/dim]"
        )


@app.command()
def login(
    url: Annotated[
        str,
        typer.Option("--url", help="Portal login URL to open in persistent Chromium (no LLM cost)."),
    ],
    browser_profile_dir: Annotated[
        Path | None,
        typer.Option(
            "--browser-profile-dir",
            help="Persistent Chromium profile directory (defaults to BROWSER_PROFILE_DIR).",
        ),
    ] = None,
    session_file: Annotated[
        Path | None,
        typer.Option("--session-file", help="Cookie store JSON path (defaults to SESSION_STATE_PATH)."),
    ] = None,
    no_persist_session: Annotated[
        bool,
        typer.Option("--no-persist-session", help="Skip restoring/saving SSO cookies JSON."),
    ] = False,
) -> None:
    """Open a persistent local Chromium session for manual portal login (OAuth, 2FA, CAPTCHA) with zero LLM cost."""
    try:
        validated_url = validate_http_url(url)
    except ValueError as exc:
        console.print(f"[bold red]Invalid URL:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    try:
        settings = load_settings()
    except ValidationError as exc:
        console.print(f"[bold red]Configuration validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    target_dir = browser_profile_dir if browser_profile_dir is not None else settings.browser_profile_dir
    target_session = session_file if session_file is not None else settings.session_state_path

    from apply_pilot.runner import run_login_session

    try:
        run_login_session(
            url=validated_url,
            browser_profile_dir=target_dir,
            session_state_path=target_session,
            persist_session=not no_persist_session,
            session_ttl_hours=settings.session_cookie_ttl_hours,
            idle_prune_days=settings.session_idle_prune_days,
        )
    except Exception as exc:
        console.print(f"[bold red]Login session failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


@app.command("test-local")
def test_local(
    scenario: Annotated[
        ScenarioOption,
        typer.Option(
            "--scenario",
            case_sensitive=False,
            help="Local Mock ATS scenario to test (single or multipage).",
        ),
    ] = ScenarioOption.single,
    profile: Annotated[
        Path | None,
        typer.Option("--profile", help="Profile JSON path (defaults to data/profile.example.json)."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Optional Q&A bank JSON path (omitted = isolated, never touches data/qa_bank.json)."),
    ] = None,
    session_file: Annotated[
        Path | None,
        typer.Option("--session-file", help="Optional cookie store JSON path (omitted = isolated, never touches real cookies)."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Optional SQLite DB path to record this local test run (default: disabled)."),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Explicit resume variant label override."),
    ] = None,
    provider: Annotated[
        LLMProviderOption | None,
        typer.Option("--provider", case_sensitive=False, help="Override LLM_PROVIDER."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override LLM_MODEL."),
    ] = None,
    fallback_provider: Annotated[
        LLMProviderOption | None,
        typer.Option("--fallback-provider", case_sensitive=False, help="Override LLM_FALLBACK_PROVIDER."),
    ] = None,
    fallback_model: Annotated[
        str | None,
        typer.Option("--fallback-model", help="Override LLM_FALLBACK_MODEL."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", min=1, max=200, help="Override MAX_STEPS for this run."),
    ] = None,
    no_interactive: Annotated[
        bool,
        typer.Option(
            "--no-interactive",
            help="Disable interactive ask_human terminal prompts (flag blockers and exit safely instead).",
        ),
    ] = False,
    no_learn: Annotated[
        bool,
        typer.Option(
            "--no-learn",
            help="Disable post-run prompts to save new answers into the Q&A memory bank.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Ignore pre-run duplicate URL warning if --db is specified."),
    ] = False,
    no_confirm_status: Annotated[
        bool,
        typer.Option("--no-confirm-status", help="Skip post-review application status confirmation prompt."),
    ] = False,
) -> None:
    """Serve a local Mock ATS form and run a safe dry-run test with the sample profile and resume."""
    overrides: dict[str, object] = {}
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    _apply_llm_overrides(
        overrides,
        provider=provider,
        model=model,
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
    )
    settings = load_settings(**overrides)

    filename = (
        "mock_multipage_ats.html"
        if scenario == ScenarioOption.multipage
        else "mock_ats_form.html"
    )
    html_path = REPO_ROOT / "tests" / filename
    if not html_path.exists():
        console.print(f"[bold red]Mock ATS form not found:[/bold red] {escape(str(html_path))}")
        raise typer.Exit(code=1)

    target_profile = profile if profile is not None else (REPO_ROOT / "data" / "profile.example.json")

    try:
        candidate = load_profile(target_profile)
        if resume is not None:
            select_best_resume(candidate, explicit_label=resume)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    from apply_pilot.runner import DuplicateApplicationError, run_application

    interactive = (not no_interactive) and (not settings.headless)
    isolate_qa = qa_bank is None
    isolate_sess = session_file is None
    learn = (not no_learn) and interactive and (not isolate_qa)
    confirm_status = (not no_confirm_status) and interactive
    server, thread, url = _start_mock_ats_server(html_path)
    console.print(f"[green]Serving Mock ATS ({scenario.value}) at[/green] {escape(url)}")
    try:
        run_application(
            url=url,
            profile_path=target_profile,
            settings=settings,
            dry_run=True,
            interactive=interactive,
            learn=learn,
            qa_bank_path=qa_bank,
            isolate_qa_bank=isolate_qa,
            session_state_path=session_file,
            persist_session=not isolate_sess,
            isolate_session=isolate_sess,
            tracker_db_path=db,
            force=force,
            confirm_status=confirm_status,
            resume_label=resume,
        )
    except DuplicateApplicationError as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        raise typer.Exit(code=1) from exc
    except (ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        console.print("[dim]Local Mock ATS server stopped.[/dim]")


@app.command()
def apply(
    url: Annotated[
        str,
        typer.Option("--url", help="Target job/internship application URL."),
    ],
    profile: Annotated[
        Path | None,
        typer.Option("--profile", help="Path to candidate profile JSON (defaults to PROFILE_PATH)."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
    ] = None,
    session_file: Annotated[
        Path | None,
        typer.Option("--session-file", help="Cookie store JSON path (defaults to SESSION_STATE_PATH)."),
    ] = None,
    no_persist_session: Annotated[
        bool,
        typer.Option("--no-persist-session", help="Disable restoring/saving SSO cookies JSON for this run."),
    ] = False,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Explicit resume variant label override."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH)."),
    ] = None,
    no_track: Annotated[
        bool,
        typer.Option("--no-track", help="Do not check duplicates or record this run in SQLite."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Proceed even if this URL is already tracked in SQLite."),
    ] = False,
    provider: Annotated[
        LLMProviderOption | None,
        typer.Option("--provider", case_sensitive=False, help="Override LLM_PROVIDER."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override LLM_MODEL."),
    ] = None,
    fallback_provider: Annotated[
        LLMProviderOption | None,
        typer.Option("--fallback-provider", case_sensitive=False, help="Override LLM_FALLBACK_PROVIDER."),
    ] = None,
    fallback_model: Annotated[
        str | None,
        typer.Option("--fallback-model", help="Override LLM_FALLBACK_MODEL."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", min=1, max=200, help="Override MAX_STEPS for this run."),
    ] = None,
    browser_mode: Annotated[
        BrowserModeOption | None,
        typer.Option(
            "--browser-mode",
            case_sensitive=False,
            help="Browser mode: chromium (isolated persistent profile) or chrome (attach to open local Chrome).",
        ),
    ] = None,
    no_interactive: Annotated[
        bool,
        typer.Option(
            "--no-interactive",
            help="Disable interactive ask_human terminal prompts (flag blockers and exit safely instead).",
        ),
    ] = False,
    no_learn: Annotated[
        bool,
        typer.Option(
            "--no-learn",
            help="Disable post-run prompts to save new answers into the Q&A memory bank.",
        ),
    ] = False,
    no_confirm_status: Annotated[
        bool,
        typer.Option(
            "--no-confirm-status",
            help="Skip post-review application status confirmation prompt.",
        ),
    ] = False,
) -> None:
    """Fill a target application URL using profile facts and stop before final submission."""
    try:
        validated_url = validate_http_url(url)
    except ValueError as exc:
        console.print(f"[bold red]Invalid URL:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    overrides: dict[str, object] = {}
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if browser_mode is not None:
        overrides["browser_mode"] = browser_mode.value
    _apply_llm_overrides(
        overrides,
        provider=provider,
        model=model,
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
    )
    settings = load_settings(**overrides)

    target_profile = profile if profile is not None else settings.profile_path

    try:
        candidate = load_profile(target_profile)
        if resume is not None:
            select_best_resume(candidate, explicit_label=resume)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    from apply_pilot.runner import DuplicateApplicationError, run_application

    interactive = (not no_interactive) and (not settings.headless)
    learn = (not no_learn) and interactive
    confirm_status = (not no_confirm_status) and interactive
    tracker_db = None if no_track else (db if db is not None else settings.tracker_db_path)

    try:
        run_application(
            url=validated_url,
            profile_path=target_profile,
            settings=settings,
            dry_run=True,
            interactive=interactive,
            learn=learn,
            qa_bank_path=qa_bank,
            session_state_path=session_file,
            persist_session=not no_persist_session,
            tracker_db_path=tracker_db,
            force=force,
            confirm_status=confirm_status,
            resume_label=resume,
        )
    except DuplicateApplicationError as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        raise typer.Exit(code=1) from exc
    except (ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower()
    if cleaned in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


@app.command()
def ui(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host (strictly loopback unless --allow-remote is passed)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Local HTTP port for the Web UI."),
    ] = 8765,
    no_open: Annotated[
        bool,
        typer.Option("--no-open", help="Do not automatically open the Web UI in your browser."),
    ] = False,
    allow_remote: Annotated[
        bool,
        typer.Option("--allow-remote", help="Allow binding to non-loopback addresses (unsafe on untrusted networks)."),
    ] = False,
    profile: Annotated[
        Path | None,
        typer.Option("--profile", help="Candidate profile JSON path (defaults to PROFILE_PATH)."),
    ] = None,
    qa_bank: Annotated[
        Path | None,
        typer.Option("--qa-bank", help="Q&A memory bank JSON path (defaults to QA_BANK_PATH)."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Tracker SQLite path (defaults to TRACKER_DB_PATH)."),
    ] = None,
) -> None:
    """Launch the local ApplyPilot Web UI dashboard (FastAPI + Uvicorn + SSE)."""
    if not _is_loopback_host(host):
        if not allow_remote:
            console.print(
                f"[bold red]Refusing to bind Web UI to non-loopback host '{escape(host)}'.[/bold red]\n"
                "ApplyPilot's Web UI exposes your local profile, tracker, and browser controls with no auth.\n"
                "Use `--host 127.0.0.1` (default), or pass `--allow-remote` only on a trusted private network."
            )
            raise typer.Exit(code=1)
        console.print(
            Panel(
                f"[bold yellow]SECURITY WARNING:[/bold yellow] Binding ApplyPilot Web UI to "
                f"non-loopback host [bold]{escape(host)}:{port}[/bold] without authentication.",
                title="Remote Bind Enabled",
                border_style="bold yellow",
            )
        )

    import uvicorn

    from apply_pilot.web.server import create_app

    web_app = create_app(
        profile_path=profile,
        qa_bank_path=qa_bank,
        tracker_db_path=db,
    )
    open_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{open_host}:{port}/"
    console.print(f"[green]ApplyPilot Web UI listening at[/green] {escape(url)}")
    console.print("[dim]Press Ctrl+C to stop the local server.[/dim]")

    if not no_open:
        timer = threading.Timer(0.6, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()

    uvicorn.run(web_app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
