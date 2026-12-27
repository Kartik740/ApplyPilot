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
# Edit .env and add the API key matching LLM_PROVIDER (default: GOOGLE_API_KEY, model: gemini-3.5-flash-lite)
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

### 2. Run safe end-to-end test against the local Mock ATS forms

Requires an API key configured in `.env` matching `LLM_PROVIDER`:

```powershell
# Single-page mock form (default)
apply-pilot test-local

# 4-stage multi-page mock ATS (controlled inputs, searchable combobox, blocking ask_human trap, review page)
apply-pilot test-local --scenario multipage

# Non-interactive run (never blocks on ask_human input)
apply-pilot test-local --scenario multipage --no-interactive
```

This starts a temporary HTTP server on `127.0.0.1`, launches a local Chromium browser with `keep_alive=True`, runs the agent with `data/profile.example.json` and `data/sample_resume.pdf`, saves the audit report to `data/runs/<timestamp>/report.json`, and keeps the browser open until you press Enter (unless the run failed at step 0 before touching the browser).

### 3. Log into a job portal manually (zero LLM cost)

```powershell
apply-pilot login --url "https://internshala.com/login"
```

Opens your isolated persistent Chromium profile (`BROWSER_PROFILE_DIR`) directly to the URL so you can handle OAuth, 2FA, or CAPTCHAs once and press Enter to save session cookies.

### 4. Manage the local Q&A memory bank (`data/qa_bank.json`)

```powershell
apply-pilot qa list
apply-pilot qa add --key earliest_joining_date --question "Earliest joining date?" --answer "2027-05-15"
apply-pilot qa search "joining date" --company "CloudScale Systems"
apply-pilot qa remove earliest_joining_date
```

All `qa`, `test-local`, and `apply` commands accept `--qa-bank PATH` to target an isolated Q&A bank file. During interactive runs, concrete answers given via `ask_human` (`missing_required_field`) are offered for opt-in saving (`g`=global, `c`=company-only, `n`=no); pass `--no-learn` to skip post-run learning prompts.

### 5. Apply (dry-run form fill) on a target URL

```powershell
# Using isolated persistent Chromium profile (default)
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --profile data/profile.json --max-steps 40

# Attaching to your open local Chrome browser (Chrome 136+ remote debugging approval required)
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --browser-mode chrome

# Non-interactive mode
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --no-interactive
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
│   ├── prompts.py       # Multi-page, React-safe, JD-tailoring & Q&A prompts
│   ├── qa_memory.py     # Atomic persistent Q&A memory bank (data/qa_bank.json)
│   ├── tools.py         # browser-use 1.0 Tools: ask_human, save_job_context, lookup_qa_memory
│   ├── runner.py        # Local chromium/chrome runner, login, opt-in learning, report
│   └── cli.py           # Typer CLI: validate, login, test-local, apply, qa
└── tests/
    ├── mock_ats_form.html
    ├── mock_multipage_ats.html
    ├── test_schemas.py
    ├── test_phase2.py
    └── test_phase3.py
```

## Roadmap

- **Phase 1 (Complete):** Core repo, strict Pydantic schemas, LLM factory, local browser wrapper, dry-run CLI, structured audit report, single-page Mock ATS test harness.
- **Phase 2 (Complete):** Persistent portal login flow (`login`), `Browser('chrome')` attachment, interactive `ask_human` escalation tool, multi-page ATS navigation, 4-stage Mock ATS harness.
- **Phase 3 (Current):** Job description context capture (`save_job_context`), grounded open-ended tailoring, persistent Q&A memory bank (`data/qa_bank.json`) with opt-in learning and `apply-pilot qa` CLI.
- **Phase 3:** Job description extraction, tailored drafting, persistent Q&A memory bank.
- **Phase 4:** SQLite tracker, deduplication, sequential batch queue.
- **Phase 5:** Multi-resume routing, rate-limit resilience, artifact archiving.
