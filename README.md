# ApplyPilot

**Local-first, human-in-the-loop AI job and internship application co-pilot.**

ApplyPilot uses [`browser-use==1.0.12`](https://github.com/browser-use/browser-use) to navigate modern ATS portals (Greenhouse, Lever, Workday, Ashby, Internshala, etc.), extract job descriptions, pick the best resume variant, fill forms with React-safe deterministic tools, tailor open-ended answers strictly from your real profile, and **stop before clicking any final Submit / Apply button** so you stay in full control.

Use it either from the **Typer CLI** or the built-in **local Web UI** (`apply-pilot ui`) powered by FastAPI, Uvicorn, Server-Sent Events (SSE), and a zero-build vanilla HTML/CSS/JS frontend.

---

## Non-Negotiable Core Principles

| Principle | Guarantee |
| :--- | :--- |
| **Never Auto-Submit** | Fills forms, uploads resumes, and stops before terminal Submit/Apply buttons. A code-level guard in `click_nav_button` programmatically refuses terminal submission clicks, and a CDP DOM completion audit prevents premature `ready_for_review` reporting. |
| **Zero Hallucination** | Treats your local `data/profile.json` and `data/qa_bank.json` as the sole sources of truth. Never invents exact dates, salaries, referral codes, or unverified skills—missing fields are flagged or escalated via `ask_human`. |
| **Local-First Privacy** | Your profile, resumes, Q&A memory, SQLite tracker, browser cookies/profile, screenshots, and run logs stay strictly on your machine and are gitignored. `browser-use` anonymized telemetry is disabled (`ANONYMIZED_TELEMETRY=false`). |

---

## Architecture Overview

```mermaid
flowchart LR
    CLI["Typer CLI<br/>(apply-pilot)"] --> Runner["Runner & Audit<br/>(runner.py)"]
    WebUI["Local Web UI<br/>(FastAPI + SSE)"] --> RunMgr["RunManager<br/>(Single-run lock)"]
    RunMgr --> Bridge["WebInteractionBridge<br/>(SSE + Futures)"]
    Bridge --> Runner
    CLI --> CLIBridge["CLIInteractionBridge<br/>(Rich + stdin)"]
    CLIBridge --> Runner

    Runner --> LLM["ResilientModel Pool<br/>(429/413 Failover + Vision 400)"]
    Runner --> Tools["Agent Tools<br/>(DOM Form Tools, ask_human,<br/>save_job_context, lookup_qa_memory)"]
    Runner --> Session["BrowserSessionStore<br/>(CDP Cookies + Auto-Pruning)"]
    Runner --> Router["Resume Router<br/>(JD Tag Scoring)"]
    Runner --> Tracker["SQLite Tracker & Queue<br/>(WAL Mode + CSV Export)"]
    Runner --> QA["Q&A Memory Bank<br/>(data/qa_bank.json)"]
    Tools --> Browser["Local Chromium / Chrome<br/>(keep_alive=True)"]
```

---

## Features

- **Deterministic Form Tools (`dom_scripts.py`, `tools.py`):**
  - `inspect_page_form`: Reads visible inputs, labels, current autofilled values, options, inline errors, stepper stages, and navigation buttons (including same-origin iframes) in one compact call.
  - `fill_form_fields`: Batch-fills controlled React/Vue/Angular inputs using native prototype setters and bubbling `input`/`change`/`blur` events, plus `<select>`, radio, checkbox, and custom `[role="combobox"]` handling.
  - `click_nav_button`: Safely advances multi-page forms (`Next`, `Save and Continue`, `Review`) while hard-blocking terminal submit labels (`Submit`, `Submit Application`, `Send Application`, `Complete Application`, `Confirm & Apply`, `Finish & Apply`).
- **Honest Completion Verification (`runner.py`):** Runs a read-only CDP DOM audit after every run. Downgrades premature `ready_for_review` claims to `incomplete` (recording `current_stage`, `remaining_stages`, and `stop_reason`) whenever forward navigation buttons remain or step budgets run out without a terminal Submit button visible.
- **Human-in-the-Loop Escalation (`interaction.py`, `tools.py`):** Pauses cleanly on CAPTCHAs, login/2FA walls, or blocking missing required fields via `ask_human` (works identically in terminal prompts and the Web UI's docked Action-Needed banner). Non-blocking/optional missing fields are logged quietly in `flagged_fields`.
- **JD-Aware Grounded Tailoring (`prompts.py`, `schemas.py`):** Calls `save_job_context` while the job description is visible, then tailors open-ended answers citing only verified `grounded_sources` from your profile and Q&A memory bank.
- **Persistent Q&A Memory Bank (`qa_memory.py`):** Atomic JSON store (`data/qa_bank.json`) with company-scoped priority over global entries, token-overlap search (`lookup_qa_memory`), opt-in post-run learning from `missing_required_field` interventions, and full CLI/Web CRUD.
- **Multi-Resume JD Routing (`resume_router.py`):** Define named variants under `files.resumes` with `tags`, `description`, and an optional `default: true`. ApplyPilot scores each variant deterministically against `role_title`, `key_requirements`, and `summary`—or override manually with `--resume <label>`.
- **Multi-Provider LLM Pool & Resilience (`llm_factory.py`, `llm_resilience.py`):**
  - Built-in support for `google`, `openrouter`, `groq`, `openai`, `anthropic`, `browser_use`, and custom `openai_compatible` servers (Ollama, vLLM, LM Studio, etc.).
  - Cooldown-aware `LLM_FALLBACK_CHAIN` (`provider|model,...`) with HTTP `413` payload failover, fast rotation when `429` retry delays exceed `LLM_FAST_FAILOVER_WAIT_SEC`, server `retry-after`/`retryDelay` parsing, and per-provider automatic free-tier pacing (`LLM_AUTO_PACE`).
  - Automatic **Vision → Text-Only fallback on HTTP `400`** when an active model rejects screenshot input (latched per `(provider, model)` so switching to a vision-capable fallback restores screenshots).
- **Persistent & Auto-Cleaning Browser Sessions (`session_store.py`):**
  - Uses an isolated Chromium profile (`./data/browser_profile`) **plus** atomic CDP cookie persistence (`./data/browser_sessions/cookies.json`) so session-only SSO cookies survive restarts, retries, and failures.
  - Three save checkpoints: `apply-pilot login`, immediately after `ask_human(category="login_or_2fa")` succeeds, and during teardown on every run.
  - Automatic hygiene: expires persistent cookies, prunes session-only cookies past `SESSION_COOKIE_TTL_HOURS` (without self-renewing unchanged values), prunes idle domains past `SESSION_IDLE_PRUNE_DAYS`, and reactively purges dead portal cookies on disk when a portal triggers `login_or_2fa` or `blocked_auth_or_captcha`—while keeping all other portals' logins intact.
  - Public-suffix-safe registrable domain handling (e.g., `jobs.acme.co.in` → `acme.co.in`).
- **SQLite Application Tracker & Sequential Batch Queue (`tracker.py`, `url_utils.py`):**
  - Stdlib `sqlite3` in WAL mode (`data/applications.db`) with idempotent schema migrations.
  - Canonicalizes URLs (strips tracking params like `utm_*`, `fbclid`, `gclid`, `gh_src`, preserves job IDs like `gh_jid`, `jobId`, `jk`, `reqId`, `id`).
  - Hard duplicate guard on canonical URLs + soft warning for matching `(company, role_title)`.
  - Stores steps, duration, token counts, cost, retry/fallback flags, tailored responses, flagged fields, Q&A memory hits, and `final_review.png` path.
  - Sequential queue (`add`, `import`, `list`, `run`, `remove`, `clear`) and flat UTF-8 CSV export.
- **Deterministic Artifact Archiving:** Saves `report.json` and a CDP PNG screenshot (`final_review.png`) in `data/runs/<timestamp>/` for every run that takes at least one browser step.
- **Local Web UI (`web/`):** High-contrast Dark (default) and Light workstation UI with zero npm/Node build step, live SSE log streaming, interactive prompts, Q&A opt-in toggles, post-run review sign-off, slide-over application drawer, batch queue management, Q&A editor, and redacted system/session inspector.

---

## Requirements

- **Python 3.11+** (tested on Python 3.13)
- **Google Chrome, Chromium, or Microsoft Edge** installed locally (`browser-use==1.0.12` auto-discovers it; no Playwright download required)
- **At least one LLM API key** (e.g., Google AI Studio `GOOGLE_API_KEY`, Groq `GROQ_API_KEY`, OpenRouter `OPENROUTER_API_KEY`, OpenAI, Anthropic, or a local OpenAI-compatible server)
- Optional: [`uv`](https://docs.astral.sh/uv/) for faster virtualenv creation and installs
- **No Node.js required** to run the Web UI

---

## Quick Start (Run on Your Device)

### 1. Clone the repository

```bash
git clone https://github.com/Kartik740/ApplyPilot.git
cd apply-pilot
```

### 2. Create a virtual environment and install

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Or with `uv`:**

```bash
uv venv
# Activate .venv (Windows: .venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate)
uv pip install -e ".[dev]"
```

### 3. Create and configure `.env`

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Open `.env` and set your active provider, model, and API key. Example (default Google Gemini setup):

```env
ANONYMIZED_TELEMETRY=false
LLM_PROVIDER=google
LLM_MODEL=gemini-3.5-flash-lite
GOOGLE_API_KEY=your-api-key-here
```

*(See [Configuration Reference](#configuration-reference-env) below for OpenRouter, Groq, Ollama/vLLM, and fallback chain examples.)*

### 4. Create your personal candidate profile (`data/profile.json`)

```powershell
apply-pilot profile init
```

This copies `data/profile.example.json` to the gitignored `data/profile.json` and prints a checklist of fields to personalize:

- `personal`: name, email, phone, address/city/state/country, gender (optional), LinkedIn/GitHub/portfolio URLs
- `education`: institution, degree, major, start/graduation years, GPA & scale
- `experience` & `projects`: verified companies, roles, dates, tech stacks, highlights, URLs
- `skills`: exact technologies you want cited
- `work_authorization`: authorized country, sponsorship requirement, relocation willingness, availability
- `files.resume_pdf` & optional `files.resumes`: point to your real `.pdf` files (store them under the gitignored `data/resumes/` folder)
- `custom_qa`: reusable standard answers (e.g., work mode preference, referral source)

> **Tip:** You can define multiple resume variants under `files.resumes` (see `data/profile.example.json` for `backend_infra` and `ml_ai`). At most one variant may set `"default": true`.

### 5. Validate setup (no browser launched, zero tokens)

```powershell
apply-pilot validate --profile data/profile.json
```

*(Or test against the committed template first with `--profile data/profile.example.json`.)*

### 6. Run a safe local dry-run test

```powershell
# Single-page Mock ATS form
apply-pilot test-local

# 4-stage multi-page Mock ATS (controlled inputs, combobox, blocking ask_human trap, review page)
apply-pilot test-local --scenario multipage
```

`test-local` serves a temporary form on `127.0.0.1`, uses `data/profile.example.json` and `data/sample_resume.pdf`, and **isolates** your real `data/qa_bank.json`, `data/applications.db`, and `data/browser_sessions/cookies.json` unless you explicitly pass `--qa-bank`, `--db`, or `--session-file`.

### 7. Launch the Web UI or apply to a real URL

```powershell
# Launch local dashboard at http://127.0.0.1:8765/
apply-pilot ui

# Or log into a portal once (zero LLM cost) and run directly via CLI
apply-pilot login --url "https://internshala.com/login"
apply-pilot apply --url "https://boards.greenhouse.io/company/jobs/12345" --profile data/profile.json
```

---

## Local Web UI (`apply-pilot ui`)

ApplyPilot ships with a local-only dashboard designed as a quiet developer workstation (Dark default + Light theme, zero gradients/blur/emojis, `Geist` / `Geist Mono` with offline system fallbacks, `tabular-nums` numeric columns).

### Launching & Configuring the Server

```powershell
# Default: binds strictly to http://127.0.0.1:8765/ and opens your browser
apply-pilot ui

# Custom port without auto-opening browser
apply-pilot ui --port 8800 --no-open

# Point the UI at custom local data files
apply-pilot ui --profile data/profile.json --qa-bank data/qa_bank.json --db data/applications.db
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind address. Non-loopback hosts (e.g. `0.0.0.0`, LAN IPs) are **refused** unless `--allow-remote` is explicitly passed. |
| `--port` | `8765` | Local HTTP port (`1`–`65535`). |
| `--no-open` | `false` | Do not automatically launch the default web browser. |
| `--allow-remote` | `false` | Allow binding to non-loopback addresses (prints a security warning; use only on trusted private networks because the UI has no auth layer). |
| `--profile` | `PROFILE_PATH` | Override candidate profile JSON path. |
| `--qa-bank` | `QA_BANK_PATH` | Override Q&A memory bank JSON path. |
| `--db` | `TRACKER_DB_PATH` | Override SQLite tracker database path. |

> **Note:** On Windows, run `apply-pilot ui` directly in PowerShell/terminal so your browser can reach `http://127.0.0.1:8765/`. Only **one active browser run** is allowed at a time (`POST /api/run/start` returns HTTP `409 Conflict` if busy).

### Views & Workflows

1. **Live Run Console**
   - Launch bar with Job URL, Resume Variant selector (`Auto-route` or named variant), **Options** popover (`Provider`, `Model Override`, `Max Steps`, `Force duplicate`), and **Start Run / Abort** button.
   - Real-time SSE log stream with filter box, Auto-scroll toggle, Copy, Clear, and `Last-Event-ID` catch-up replay if you refresh the tab mid-run.
   - **Docked Action-Needed Banner:** Appears automatically when the agent hits a blocking prompt (`captcha`, `login_or_2fa`, `missing_required_field`, `custom_widget`) and updates the browser tab title to `[Action Needed] ApplyPilot`. Reply directly in the input (Enter), or click **Done in Chrome**, **Skip Field**, or **Abort**.
   - **Right Inspector & Review Sign-Off Panel:** Tracks live URL, active model/rotations, step count, elapsed timer, and vision mode. After the run finishes, transforms into the opt-in **Q&A Learning** selector (`Global` / `Company` / `Skip`) and **Review & Sign-Off** panel with the `final_review.png` thumbnail (click to zoom), `incomplete` warning callout if stopped mid-form, optional notes, and one-click status buttons that close Chrome cleanly.
2. **Applications**
   - Compact KPI strip (Total Applications, Submitted, Needs Review / Incomplete, Tokens & Known Cost).
   - Instant search (company, role, URL, notes), status filter pills (`All`, `Submitted`, `Ready`, `Incomplete`, `Failed`, `Interview`), and **Export CSV**.
   - Clicking any row opens a **560px Slide-Over Detail Drawer** with inline Status/Notes editing and three tabs:
     - **Overview:** Job context, requirement chips, telemetry grid, Q&A memory hits, flagged fields.
     - **Tailored & Fields:** Open-ended tailored responses with 1-click Copy and `grounded_sources` chips, plus filled fields from `report.json`.
     - **Screenshot:** Full `final_review.png` preview with click-to-zoom lightbox.
3. **Batch Queue**
   - Multi-line URL paste input with optional note and **Force duplicate URLs** toggle, showing added/skipped/invalid counts.
   - Inline **Run Now** (launches immediately on Live Run), **Remove**, and **Clear Finished**.
4. **Q&A Memory Bank**
   - Search and scope filter (`All`, `Global`, `Company`), inline Add/Edit form, and Delete with confirmation.
5. **Profile & System (Strictly Redacted)**
   - Active LLM provider/model, fallback chain chips, pacing/resilience settings, and **boolean-only** API key status indicators (zero secrets ever sent).
   - Saved Login Sessions domain table (session vs. persistent cookie counts, retention TTLs, per-domain or full Clear).
   - Resume Variants table with file existence indicators.
   - Read-only collapsible Candidate Profile Inspector (Personal, Education, Experience, Projects, Skills, Custom Q&A).

### UI Keyboard Shortcuts & Preferences

| Shortcut / Control | Action |
| :--- | :--- |
| `Ctrl+K` / `Cmd+K` | Open Command Palette (jump to views, toggle theme, export CSV, focus URL bar, open recent applications) |
| `N` | Jump to Live Run and focus the Job URL input |
| `Esc` | Close lightbox, command palette, detail drawer, or options popover |
| Theme toggle (sidebar) | Switch Dark (default) / Light theme, persisted in `localStorage` before first paint (zero flash) |
| Sidebar toggle | Collapse (`56px`) / expand (`220px`), persisted in `localStorage` |

### Web UI API Surface

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /` & `GET /static/{path}` | Serves frontend assets (contained to `static/`). |
| `GET /api/run/state` | Active run state, pending prompt/QA-learn/review payload, and recent events. |
| `GET /api/run/stream` | `text/event-stream` SSE feed with `Last-Event-ID` replay and 15s `: ping` keepalive. |
| `POST /api/run/start` | Starts a background fill run (`202 Accepted` or `409 Conflict` if busy). |
| `POST /api/run/respond` | Answers the active `ask_human` prompt. |
| `POST /api/run/qa-learn` | Submits opt-in Q&A persistence choices (`global` / `company` / `skip`). |
| `POST /api/run/review` | Updates final status/notes and closes the open Chrome review session. |
| `POST /api/run/abort` | Aborts the active run and triggers safe teardown. |
| `GET /api/applications` & `GET /api/stats` | List/filter/search tracked applications and aggregate KPIs. |
| `GET /api/applications/export.csv` | Downloads flat UTF-8 CSV export. |
| `GET /api/applications/{id}` & `PATCH /api/applications/{id}` | Full record detail (with `report.json` extras) and status/notes update. |
| `GET /api/applications/{id}/screenshot` | Serves `final_review.png` (strictly contained to `data/runs/`; `403` otherwise). |
| `GET/POST /api/queue`, `DELETE /api/queue/{id}`, `POST /api/queue/clear` | Batch queue CRUD. |
| `GET/POST /api/qa`, `DELETE /api/qa/{entry_id}` | Q&A memory bank CRUD. |
| `GET /api/overview` | Redacted profile, resumes, LLM config (boolean key flags only), and session counts. |
| `DELETE /api/sessions` | Clears all saved cookies or those matching `?domain=`. |

FastAPI interactive docs are also available locally at `http://127.0.0.1:8765/api/docs`.

---

## Configuration Reference (`.env`)

### LLM Provider Switching Examples

```env
# --- Option 1: Google Gemini (default) ---
LLM_PROVIDER=google
LLM_MODEL=gemini-3.5-flash-lite
GOOGLE_API_KEY=...

# --- Option 2: OpenRouter (:free model) with Gemini fallback ---
LLM_PROVIDER=openrouter
LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free
OPENROUTER_API_KEY=...
LLM_FALLBACK_PROVIDER=google
LLM_FALLBACK_MODEL=gemini-3.5-flash-lite

# --- Option 3: Groq with Gemini fallback ---
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=...
LLM_FALLBACK_PROVIDER=google
LLM_FALLBACK_MODEL=gemini-3.5-flash-lite

# --- Option 4: Local / custom OpenAI-compatible (Ollama, vLLM, LM Studio) ---
LLM_PROVIDER=openai_compatible
LLM_MODEL=qwen2.5:14b
LLM_BASE_URL=http://localhost:11434/v1
OPENAI_COMPATIBLE_API_KEY=ollama

# --- Multi-provider cooldown-aware fallback chain ('|' delimiter is safe for '/' and ':free') ---
LLM_FALLBACK_CHAIN=google|gemini-3.5-flash-lite,groq|openai/gpt-oss-120b,openrouter|nvidia/nemotron-3.5-super-vl:free
```

### All Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ANONYMIZED_TELEMETRY` | `false` | Keeps `browser-use` telemetry disabled. |
| `LLM_PROVIDER` | `google` | `google`, `openai`, `anthropic`, `browser_use`, `openrouter`, `groq`, or `openai_compatible`. |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model ID for the active provider. |
| `LLM_BASE_URL` | *(empty)* | Overrides base URL for `openrouter`/`groq`; required for `openai_compatible`. |
| `LLM_FALLBACK_CHAIN` | *(empty)* | Comma-separated `provider\|model` rotation pool. Overrides single fallback pair when set. |
| `LLM_FALLBACK_PROVIDER` | *(empty)* | Single fallback provider (defaults to `LLM_PROVIDER` when `LLM_FALLBACK_MODEL` is set). |
| `LLM_FALLBACK_MODEL` | *(empty)* | Single fallback model name. |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `BROWSER_USE_API_KEY` / `OPENROUTER_API_KEY` / `GROQ_API_KEY` / `OPENAI_COMPATIBLE_API_KEY` | *(empty)* | Fill in only the key(s) for your active and fallback providers. |
| `MAX_STEPS` | `40` | Step budget per application run (`1`–`200`). |
| `ENABLE_JUDGE` | `false` | Enables `browser-use` judge mode. |
| `HEADLESS` | `false` | Run Chromium headlessly (disables interactive prompts and review pauses). |
| `AGENT_MAX_CONTEXT_CHARS` | `48000` | Context compaction cap (`0` disables override, otherwise `>= 8000`). |
| `LLM_MAX_RETRIES` | `2` | Retries per candidate before failing over (`0`–`20`). |
| `LLM_RETRY_BASE_DELAY_SEC` | `3.0` | Exponential backoff base delay. |
| `LLM_MAX_RETRY_WAIT_SEC` | `65.0` | Maximum sleep duration on backoff/cooldown waits. |
| `LLM_MIN_REQUEST_INTERVAL_SEC` | `0.0` | Manual per-request minimum spacing (`0` defers to `LLM_AUTO_PACE`). |
| `LLM_AUTO_PACE` | `true` | Applies free-tier defaults per provider (`google`: `4.2s`, `groq`: `6.5s`, `openrouter`: `3.2s`). |
| `LLM_FAST_FAILOVER_WAIT_SEC` | `15.0` | Rotates immediately to another healthy pool model if wait exceeds this threshold. |
| `BROWSER_MODE` | `chromium` | `chromium` (isolated persistent profile) or `chrome` (attach to local Chrome). |
| `BROWSER_PROFILE_DIR` | `./data/browser_profile` | Dedicated Chromium profile directory (never use Chrome's OS default profile). |
| `SESSION_STATE_PATH` | `./data/browser_sessions/cookies.json` | Persistent CDP cookie store for SSO/session cookies. |
| `SESSION_COOKIE_TTL_HOURS` | `24.0` | Max lifetime for session-only cookies (`expires <= 0`). |
| `SESSION_IDLE_PRUNE_DAYS` | `30` | Prunes cookies from domains not seen within this window. |
| `PROFILE_PATH` | `./data/profile.json` | Default candidate profile JSON path. |
| `QA_BANK_PATH` | `./data/qa_bank.json` | Default Q&A memory bank JSON path. |
| `TRACKER_DB_PATH` | `./data/applications.db` | Default SQLite application tracker DB path. |

---

## CLI Command Reference

### Validate & Profile Onboarding

```powershell
apply-pilot profile init                                    # Copy template to data/profile.json
apply-pilot profile init --out data/my_profile.json --force # Custom path / overwrite
apply-pilot profile resumes --profile data/profile.json     # List default & JD-routed variants
apply-pilot validate --profile data/profile.json            # Full config, PDF, QA, DB & session check
```

### Portal Login & Session Management

```powershell
# Open isolated Chromium for manual OAuth / 2FA / CAPTCHA login (zero LLM cost)
apply-pilot login --url "https://internshala.com/login"

# Inspect saved domains and session/persistent counts (never prints cookie values)
apply-pilot session status

# Clear cookies for one portal or everything (optionally wipe browser_profile dir)
apply-pilot session clear --domain amazon
apply-pilot session clear --yes --clear-profile
```

### Apply & Local Testing

```powershell
# Safe local Mock ATS runs (isolated from real DB, QA bank, and cookies by default)
apply-pilot test-local
apply-pilot test-local --scenario multipage
apply-pilot test-local --scenario multipage --no-interactive

# Real URL dry-run (stops before Submit, tracks in SQLite, saves screenshot)
apply-pilot apply --url "https://boards.greenhouse.io/example/jobs/12345" --profile data/profile.json

# Useful overrides
apply-pilot apply --url "<URL>" --resume ml_ai --max-steps 60
apply-pilot apply --url "<URL>" --provider groq --model openai/gpt-oss-120b
apply-pilot apply --url "<URL>" --fallback-provider google --fallback-model gemini-3.5-flash-lite
apply-pilot apply --url "<URL>" --browser-mode chrome
apply-pilot apply --url "<URL>" --no-interactive --no-learn --no-confirm-status
apply-pilot apply --url "<URL>" --no-track --no-persist-session --force
```

### Q&A Memory Bank (`qa`)

```powershell
apply-pilot qa list
apply-pilot qa list --company "Acme"
apply-pilot qa add --key earliest_joining_date --question "Earliest joining date?" --answer "2027-05-15"
apply-pilot qa add --key referral_code --question "Referral code?" --answer "ACME-42" --scope company --company "Acme"
apply-pilot qa search "joining date" --company "Acme"
apply-pilot qa remove earliest_joining_date
```

### Tracker & Batch Queue (`tracker`, `queue`)

```powershell
# Queue URLs directly or from a text file (1 URL per line, # comments allowed)
apply-pilot queue add "https://boards.greenhouse.io/example/jobs/12345" --note "Priority"
apply-pilot queue import .\data\urls.txt
apply-pilot queue list
apply-pilot queue run --profile data/profile.json --limit 5
apply-pilot queue remove 3
apply-pilot queue clear            # Clears completed/skipped/failed (keeps pending)
apply-pilot queue clear --all      # Prompts before clearing pending items too

# Tracker inspection, status updates, metrics, and CSV export
apply-pilot tracker list
apply-pilot tracker list --status incomplete --company "Acme"
apply-pilot tracker show 1
apply-pilot tracker mark 1 submitted --notes "Submitted manually after checking GPA"
apply-pilot tracker stats
apply-pilot tracker export --out .\data\applications_export.csv
```

---

## Browser Modes & Persistent Sessions

- **`chromium` (default):** Launches an isolated local Chromium instance stored at `BROWSER_PROFILE_DIR` (`./data/browser_profile`). Combined with `BrowserSessionStore` (`./data/browser_sessions/cookies.json`), both persistent and session-only SSO cookies are restored before navigation and saved cleanly on exit.
- **`chrome`:** Attaches to your already-open local Google Chrome instance (does not pass `user_data_dir`, respecting Chrome 136+ remote debugging rules). If attachment fails, enable remote debugging in `chrome://inspect/#remote-debugging` and approve Chrome's prompt, or switch back to `--browser-mode chromium`.

---

## Security & Privacy

- **Gitignored by default:** `.env`, `data/profile.json`, `data/qa_bank.json`, `data/resumes/`, `data/browser_profile/`, `data/browser_sessions/`, `data/*cookies*.json`, `data/*session*.json`, `data/*storage_state*.json`, `data/runs/`, and `*.db` (`-wal`/`-shm`/`-journal`).
- **Zero secret leaks:** `GET /api/overview` returns boolean-only flags (`api_keys: {"google": true, ...}`), and `BrowserSessionStore` / `apply-pilot session status` / `DELETE /api/sessions` never print, log, or return cookie values.
- **Path containment:** Web UI screenshot serving strictly verifies paths reside inside `data/runs/` (`403` otherwise), and static file serving is locked to `src/apply_pilot/web/static/`.
- **Loopback by default:** `apply-pilot ui` refuses non-loopback hosts unless `--allow-remote` is passed.
- **Telemetry disabled:** `os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")` runs before importing `browser_use`.

---

## Testing

Run the full test suite (82 tests across 9 modules, including Web UI API, security, session persistence, rate-limit pool, vision fallback, completion audit, and deterministic form tools):

```powershell
pytest -v
```

---

## Troubleshooting

- **Rate limits (`429`) or oversized payload (`413`):** Configure `LLM_FALLBACK_CHAIN` with a second provider (e.g., Gemini + Groq + OpenRouter) and keep `LLM_AUTO_PACE=true`. Large payloads (`413`) automatically rotate away from tight TPM models, and waits above `LLM_FAST_FAILOVER_WAIT_SEC` rotate immediately.
- **Model rejects screenshots (`HTTP 400`):** Handled automatically—`ResilientModel` strips images, latches text-only mode for that `(provider, model)`, and retries using DOM inspection.
- **Portal keeps asking to log in:** Run `apply-pilot login --url "<portal login URL>"` once, finish OAuth/2FA/CAPTCHA, and press Enter. Dead/invalidated portal cookies are auto-purged when `login_or_2fa` or `blocked_auth_or_captcha` triggers; to reset manually, run `apply-pilot session clear --domain <portal>`.
- **`status="incomplete"` after a run:** The CDP completion guard detected you were still mid-form (forward navigation buttons or unvisited stepper stages remained, or `max_steps` was reached). Finish manually in the open Chrome window, or raise `--max-steps`.
- **Resume PDF validation error:** Ensure `files.resume_pdf` and every `files.resumes.<label>.path` exist on disk and end in `.pdf` (relative paths resolve against the profile's directory and current working directory).
- **Cannot attach in `--browser-mode chrome`:** Keep Google Chrome open and allow remote debugging via `chrome://inspect/#remote-debugging`, or switch back to `--browser-mode chromium`.

---

## Project Layout

```text
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── profile.example.json
│   ├── sample_resume.pdf
│   └── sample_resume_ml.pdf
├── src/apply_pilot/
│   ├── __init__.py
│   ├── cli.py                # Typer CLI: ui, validate, login, session, profile, qa, tracker, queue, test-local, apply
│   ├── config.py             # Pydantic Settings loading .env (providers, resilience, TTLs, paths)
│   ├── dom_scripts.py        # Self-contained JS IIFEs for inspect, React-safe batch fill & safe nav click
│   ├── interaction.py        # CLIInteractionBridge, WebInteractionBridge (SSE + futures) & BridgeLogHandler
│   ├── llm_factory.py        # Multi-provider Chat* factory (google, openrouter, groq, openai, anthropic, ...)
│   ├── llm_resilience.py     # Cooldown-aware pool, 413/429 fast failover, auto-pace & vision 400 fallback
│   ├── prompts.py            # Zero-hallucination, no-submit, multi-page, JD-tailoring & tool prompts
│   ├── qa_memory.py          # Atomic persistent Q&A memory bank (data/qa_bank.json)
│   ├── resume_router.py      # Deterministic JD-based multi-resume selector
│   ├── runner.py             # Chromium/Chrome lifecycle, CDP completion audit, screenshots, dedup & tracking
│   ├── schemas.py            # Strict Pydantic v2 models for profiles, reports & run metadata
│   ├── session_store.py      # Persistent CDP cookie store, TTL/idle auto-pruning & reactive domain purge
│   ├── tools.py              # browser-use 1.0 Tools (ask_human, save_job_context, lookup_qa_memory, DOM tools)
│   ├── tracker.py            # SQLite WAL tracker, migrations, CSV export & sequential batch queue
│   ├── url_utils.py          # URL canonicalization & soft (company, role) normalization
│   └── web/
│       ├── __init__.py
│       ├── run_manager.py    # Single-active-run async task manager & queue sync
│       ├── server.py         # FastAPI REST + SSE server with strict redaction & path containment
│       └── static/
│           ├── index.html    # Zero-build SPA shell (pre-paint theme bootstrap, 16px SVG stroke icons)
│           ├── tokens.css    # Dark (default) & Light design tokens
│           ├── styles.css    # Workstation layout, tables, slide-over drawer, command palette
│           └── app.js        # Vanilla JS SSE client, CRUD views, shortcuts & XSS-safe rendering
└── tests/
    ├── mock_ats_form.html
    ├── mock_multipage_ats.html
    ├── test_schemas.py
    ├── test_phase2.py
    ├── test_phase3.py
    ├── test_phase4.py
    ├── test_phase5.py
    ├── test_providers_and_completion.py
    ├── test_optimization.py
    ├── test_session_persistence.py
    └── test_web_ui.py
```

---

## Roadmap & Milestones

- **Phase 1 — Core Foundation (Complete):** Repo layout, strict Pydantic schemas, LLM factory, local browser wrapper, dry-run CLI, audit report, single-page Mock ATS harness.
- **Phase 2 — Multi-Page ATS & Human-in-the-Loop (Complete):** `apply-pilot login`, `chrome` attach mode, `ask_human` escalation, React-safe prompts, 4-stage Mock ATS harness.
- **Phase 3 — JD Tailoring & Q&A Memory (Complete):** `save_job_context`, grounded open-ended responses, persistent `data/qa_bank.json` with opt-in learning and `apply-pilot qa`.
- **Phase 4 — Tracker & Sequential Queue (Complete):** SQLite WAL tracker, canonical URL deduplication, `apply-pilot queue`, CSV export, `RunExecutionMeta`.
- **Phase 5 — Multi-Resume, Resilience & Hardening (Complete):** JD-based multi-resume routing, retry/backoff/fallback pool, `final_review.png` archiving, SQLite migrations, `apply-pilot profile`.
- **Multi-Provider, Vision Fallback & Completion Guard (Complete):** `openrouter`/`groq`/`openai_compatible` switching, Vision → Text-Only HTTP `400` fallback, CDP completion audit (`incomplete` status).
- **Rate-Limit Optimization & Auto-Cleaning Sessions (Complete):** Deterministic DOM form tools, cooldown-aware `LLM_FALLBACK_CHAIN`, HTTP `413` failover, CDP cookie store with TTL/idle pruning & reactive `login_or_2fa` cleanup.
- **Local Web UI (Complete):** FastAPI + Uvicorn + SSE dashboard (`apply-pilot ui`) with zero-build Dark/Light frontend, live interactive prompts, slide-over record drawer, and command palette.
