"""Typer CLI for ApplyPilot."""

from __future__ import annotations

import threading
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from apply_pilot.config import load_settings
from apply_pilot.qa_memory import QAMemoryStore, normalize_company
from apply_pilot.schemas import load_profile, validate_http_url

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
app.add_typer(qa_app, name="qa")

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
    if qa_bank is not None:
        return qa_bank
    return load_settings().qa_bank_path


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
) -> None:
    """Validate candidate profile JSON, resume PDF path, Q&A bank, and .env config without launching a browser."""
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
            f"[green]OK[/green] ({target_qa_bank} — {len(qa_entries)} entries)"
            if qa_store.path.exists()
            else f"[green]OK[/green] ({target_qa_bank} — not created yet, 0 entries)"
        )
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Q&A bank validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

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
    table.add_row("QA Bank", qa_status)
    table.add_row(
        ".env File",
        "[green]Found[/green]" if env_exists else "[yellow]Not found (using defaults)[/yellow]",
    )
    table.add_row("LLM Provider / Model", f"{settings.llm_provider} / {settings.llm_model}")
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
    table.add_row("Browser Profile Dir", escape(str(settings.browser_profile_dir)))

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

    from apply_pilot.runner import run_login_session

    try:
        run_login_session(url=validated_url, browser_profile_dir=target_dir)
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
        typer.Option("--qa-bank", help="Path to Q&A bank JSON (defaults to QA_BANK_PATH)."),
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
) -> None:
    """Serve a local Mock ATS form and run a safe dry-run test with the sample profile and resume."""
    overrides: dict[str, object] = {}
    if max_steps is not None:
        overrides["max_steps"] = max_steps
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
        load_profile(target_profile)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Profile validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    from apply_pilot.runner import run_application

    interactive = (not no_interactive) and (not settings.headless)
    learn = (not no_learn) and interactive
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
        )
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
    settings = load_settings(**overrides)

    target_profile = profile if profile is not None else settings.profile_path

    try:
        load_profile(target_profile)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Profile validation failed:[/bold red]\n{escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    from apply_pilot.runner import run_application

    interactive = (not no_interactive) and (not settings.headless)
    learn = (not no_learn) and interactive
    try:
        run_application(
            url=validated_url,
            profile_path=target_profile,
            settings=settings,
            dry_run=True,
            interactive=interactive,
            learn=learn,
            qa_bank_path=qa_bank,
        )
    except (ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
