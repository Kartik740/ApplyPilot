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

### 5. Track applications & run sequential batch queues (SQLite)

`apply-pilot apply` automatically deduplicates against `TRACKER_DB_PATH` (`./data/applications.db`), records runs with token/step/cost telemetry, and offers a post-review status prompt (`s`=submitted, `r`=ready_for_review, `k`=skipped, `f`=failed). `test-local` does not write to the default DB unless `--db PATH` is explicitly passed.

```powershell
# Queue URLs directly or import from a text file (1 URL per line, # comments allowed)
apply-pilot queue add "https://boards.greenhouse.io/example/jobs/12345"
apply-pilot queue import .\data\urls.txt
apply-pilot queue list

# Process pending URLs strictly sequentially with review pauses between jobs
apply-pilot queue run --profile data/profile.json --limit 5

# Inspect, update, summarize, and export tracked applications
apply-pilot tracker list
apply-pilot tracker show 1
apply-pilot tracker mark 1 submitted --notes "Confirmed email received"
apply-pilot tracker stats
apply-pilot tracker export --out .\data\applications_export.csv
```

### 6. Onboard your personal profile & multi-resume routing

```powershell
# Create gitignored data/profile.json from the template
apply-pilot profile init

# Inspect default resume and configured JD-routed resume variants
apply-pilot profile resumes --profile data/profile.example.json
```

Configure optional resume variants under `files.resumes` in `data/profile.json` (each with `path`, `tags`, `description`, and at most one `default: true`). ApplyPilot routes automatically after `save_job_context(...)`, or lock one manually with `--resume <LABEL>`.

### 7. Apply (dry-run form fill) on a target URL

```powershell
# Using isolated persistent Chromium profile (default)
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --profile data/profile.json --max-steps 40

# Override resume variant or browser mode
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --resume ml_ai --browser-mode chrome

# Non-interactive or bypass dedup / tracking
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --no-interactive
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --no-track
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --force --no-confirm-status
```

Rate-limit resilience settings in `.env`: `LLM_MAX_RETRIES`, `LLM_RETRY_BASE_DELAY_SEC`, `LLM_MAX_RETRY_WAIT_SEC`, `LLM_MIN_REQUEST_INTERVAL_SEC`, and optional `LLM_FALLBACK_MODEL`. Every run that takes at least 1 browser step also archives a deterministic `final_review.png` screenshot inside `data/runs/<timestamp>/`.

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
│   ├── llm_resilience.py # Pacing, retry/backoff, retryDelay parsing, fallback model
│   ├── llm_factory.py    # Resilience-wrapped ChatGoogle/OpenAI/Anthropic/BrowserUse
│   ├── resume_router.py  # Deterministic JD-based multi-resume selector
│   ├── prompts.py        # Multi-page, React-safe, JD-tailoring, IIFE & Q&A prompts
│   ├── qa_memory.py      # Atomic persistent Q&A memory bank (data/qa_bank.json)
│   ├── url_utils.py      # Canonical URL normalization & soft-dup helpers
│   ├── tracker.py        # Stdlib SQLite WAL tracker, migrations & batch queue
│   ├── tools.py          # browser-use 1.0 Tools: ask_human, save_job_context, lookup_qa_memory
│   ├── runner.py         # Local chromium/chrome runner, screenshots, dedup, learning
│   └── cli.py            # Typer CLI: validate, login, profile, test-local, apply, qa, tracker, queue
└── tests/
    ├── mock_ats_form.html
    ├── mock_multipage_ats.html
    ├── test_schemas.py
    ├── test_phase2.py
    ├── test_phase3.py
    ├── test_phase4.py
    └── test_phase5.py
```

## Roadmap

- **Phase 1 (Complete):** Core repo, strict Pydantic schemas, LLM factory, local browser wrapper, dry-run CLI, structured audit report, single-page Mock ATS test harness.
- **Phase 2 (Complete):** Persistent portal login flow (`login`), `Browser('chrome')` attachment, interactive `ask_human` escalation tool, multi-page ATS navigation, 4-stage Mock ATS harness.
- **Phase 3 (Complete):** Job description context capture (`save_job_context`), grounded open-ended tailoring, persistent Q&A memory bank (`data/qa_bank.json`) with opt-in learning and `apply-pilot qa` CLI.
- **Phase 4 (Complete):** SQLite application tracker (`data/applications.db`), canonical URL deduplication, resumable sequential batch queue (`apply-pilot queue`), CSV export, structured run telemetry (`RunExecutionMeta`).
- **Phase 5 (Complete):** Multi-resume routing (`resume_router.py`), rate-limit resilience & fallback model (`llm_resilience.py`), deterministic pre-submit screenshot archiving (`final_review.png`), idempotent SQLite migration, and `apply-pilot profile` onboarding.
- **Phase 3:** Job description extraction, tailored drafting, persistent Q&A memory bank.
- **Phase 4:** SQLite tracker, deduplication, sequential batch queue.
- **Phase 5:** Multi-resume routing, rate-limit resilience, artifact archiving.
