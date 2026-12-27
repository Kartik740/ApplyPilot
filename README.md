# ApplyPilot

Local-first Python CLI agent powered by `browser-use==1.0.12` that fills job and internship application forms while keeping a strict **human-in-the-loop** boundary.

## Core Principles

1. **Never Auto-Submit:** Fills forms, uploads your resume, and stops before clicking any final Submit / Apply button, leaving the browser open for manual inspection.
2. **Zero Hallucination:** Treats your local `profile.json` as the sole source of truth. Missing fields (e.g., expected stipend, referral codes, unprovided demographics) are left blank and reported in `flagged_fields`.
3. **Privacy & Local-First:** `profile.json`, resumes, browser cookies/profile, and run artifacts stay local and are gitignored. `browser-use` anonymized telemetry is disabled (`ANONYMIZED_TELEMETRY=false`).

## Setup (Phase 1)

Requires **Python 3.11+**.

```powershell
# Using pip + venv (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Or with uv
uv venv
uv pip install -e ".[dev]"
```

`browser-use==1.0.12` automatically discovers your locally installed Google Chrome, Chromium, or Microsoft Edge and launches it with a dedicated profile directory (`./data/browser_profile`). No Playwright installation is required.

Configure environment variables:

```powershell
Copy-Item .env.example .env
# Edit .env and add the API key matching LLM_PROVIDER (default: GOOGLE_API_KEY)
```

Copy and customize your real candidate profile (gitignored):

```powershell
Copy-Item data\profile.example.json data\profile.json
# Edit data/profile.json with your details and resume PDF path
```

## CLI Commands

### 1. Validate profile, resume PDF, and config (no browser launched)

```powershell
apply-pilot validate --profile data/profile.example.json
```

### 2. Run safe end-to-end test against the local Mock ATS form

Requires an API key configured in `.env` matching `LLM_PROVIDER`:

```powershell
apply-pilot test-local
```

This starts a temporary HTTP server on `127.0.0.1` serving `tests/mock_ats_form.html`, launches a local Chromium browser with `keep_alive=True`, runs the agent with `data/profile.example.json` and `data/sample_resume.pdf`, saves the audit report to `data/runs/<timestamp>/report.json`, and keeps the browser open until you press Enter.

### 3. Apply (dry-run form fill) on a target URL

```powershell
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --profile data/profile.json --max-steps 25
```

## Running Unit Tests

```powershell
pytest tests/test_schemas.py
```

## Project Layout

```text
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── profile.example.json
│   └── sample_resume.pdf
├── src/apply_pilot/
│   ├── __init__.py
│   ├── config.py        # Pydantic Settings loading .env
│   ├── schemas.py       # CandidateProfile + ApplicationReport models
│   ├── llm_factory.py   # ChatGoogle / ChatOpenAI / ChatAnthropic / ChatBrowserUse
│   ├── prompts.py       # Strict no-submit, zero-hallucination prompts
│   ├── runner.py        # Local Browser('chromium', keep_alive=True) + Agent runner
│   └── cli.py           # Typer CLI: validate, test-local, apply
└── tests/
    ├── mock_ats_form.html
    └── test_schemas.py
```

## Roadmap

- **Phase 1 (Current):** Core repo, strict Pydantic schemas, LLM factory, local browser wrapper, dry-run CLI, structured audit report, Mock ATS test harness.
- **Phase 2:** Persistent portal login flow, `Browser('chrome')` attachment, interactive `ask_human` tool, multi-page ATS navigation.
- **Phase 3:** Job description extraction, tailored drafting, persistent Q&A memory bank.
- **Phase 4:** SQLite tracker, deduplication, sequential batch queue.
- **Phase 5:** Multi-resume routing, rate-limit resilience, artifact archiving.
