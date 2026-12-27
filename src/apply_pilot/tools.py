"""Interactive human-in-the-loop tools registered with browser-use 1.0 Tools."""

from __future__ import annotations

import asyncio
import os
from typing import Any

# Ensure browser-use telemetry is disabled before importing browser_use.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from browser_use import ActionResult, Tools
from rich.console import Console
from rich.panel import Panel

from apply_pilot.schemas import HumanInterventionLog, InterventionCategory

console = Console()


def build_human_tools(
    interventions: list[HumanInterventionLog],
    *,
    interactive: bool = True,
    headless: bool = False,
) -> Tools:
    """Create a browser-use 1.0 Tools instance exposing the async `ask_human` escalation tool."""
    tools = Tools()
    allow_prompt = interactive and not headless

    @tools.action(
        "Escalate a blocking obstacle to the human operator (CAPTCHA, login/2FA wall, "
        "missing required field that blocks advancing to the next page, or an intractable "
        "custom widget). Do NOT call this for optional missing fields or non-blocking missing "
        "fields on a final review page—flag those quietly in flagged_fields instead."
    )
    async def ask_human(
        category: InterventionCategory,
        question: str,
        field_name: str | None = None,
    ) -> ActionResult:
        if not allow_prompt:
            interventions.append(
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

        lines = [
            f"[bold]Category:[/bold] {category}",
        ]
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
            interventions.append(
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

        interventions.append(
            HumanInterventionLog(
                category=category,
                field_name=field_name,
                question=question,
                human_response=logged,
            )
        )
        return ActionResult(extracted_content=guidance)

    return tools


def get_registered_tool(tools: Tools, name: str) -> Any:
    """Return the underlying callable registered under `name` on a Tools instance."""
    for fn in tools.functions:
        if fn.name == name:
            return fn.function
    raise KeyError(f"Tool {name!r} is not registered")
