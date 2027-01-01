"""Local SQLite application tracker and sequential batch queue (stdlib sqlite3, WAL mode)."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field

from apply_pilot.schemas import ApplicationReport, RunExecutionMeta
from apply_pilot.url_utils import canonicalize_url, normalize_company_role

ApplicationStatus = Literal[
    "ready_for_review",
    "incomplete",
    "submitted",
    "skipped",
    "blocked_auth_or_captcha",
    "failed",
    "interview",
    "rejected",
    "withdrawn",
]
QueueStatus = Literal["pending", "processing", "completed", "skipped", "failed"]

VALID_APPLICATION_STATUSES = frozenset(get_args(ApplicationStatus))
VALID_QUEUE_STATUSES = frozenset(get_args(QueueStatus))
DUPLICATE_TRACKED_STATUSES = frozenset({"submitted", "ready_for_review", "interview"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_url TEXT NOT NULL,
    canonical_url TEXT NOT NULL,
    company TEXT NOT NULL DEFAULT '',
    role_title TEXT NOT NULL DEFAULT '',
    location TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    resume_path TEXT NOT NULL,
    resume_label TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    steps INTEGER,
    duration_seconds REAL,
    cost_usd REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    requests INTEGER,
    pages_visited INTEGER,
    filled_count INTEGER,
    flagged_count INTEGER,
    intervention_count INTEGER,
    tailored_responses_json TEXT NOT NULL DEFAULT '[]',
    flagged_fields_json TEXT NOT NULL DEFAULT '[]',
    qa_memory_hits_json TEXT NOT NULL DEFAULT '[]',
    job_summary TEXT NOT NULL DEFAULT '',
    report_path TEXT NOT NULL DEFAULT '',
    screenshot_path TEXT NOT NULL DEFAULT '',
    retry_count INTEGER NOT NULL DEFAULT 0,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_applications_canonical_url ON applications(canonical_url);
CREATE INDEX IF NOT EXISTS idx_applications_status ON applications(status);
CREATE INDEX IF NOT EXISTS idx_applications_company_role ON applications(company, role_title);

CREATE TABLE IF NOT EXISTS application_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_url TEXT NOT NULL,
    canonical_url TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    application_id INTEGER REFERENCES applications(id) ON DELETE SET NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("screenshot_path", "TEXT NOT NULL DEFAULT ''"),
    ("retry_count", "INTEGER NOT NULL DEFAULT 0"),
    ("fallback_used", "INTEGER NOT NULL DEFAULT 0"),
)

CSV_COLUMNS = [
    "id",
    "status",
    "company",
    "role_title",
    "location",
    "canonical_url",
    "raw_url",
    "resume_path",
    "resume_label",
    "provider",
    "model",
    "steps",
    "duration_seconds",
    "cost_usd",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "requests",
    "retry_count",
    "fallback_used",
    "pages_visited",
    "filled_count",
    "flagged_count",
    "intervention_count",
    "created_at",
    "updated_at",
    "report_path",
    "screenshot_path",
    "notes",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ApplicationRecord(BaseModel):
    """Hydrated row from the `applications` table."""

    id: int
    raw_url: str
    canonical_url: str
    company: str = ""
    role_title: str = ""
    location: str = ""
    status: str
    resume_path: str
    resume_label: str = ""
    provider: str = ""
    model: str = ""
    steps: int | None = None
    duration_seconds: float | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    requests: int | None = None
    pages_visited: int | None = None
    filled_count: int = 0
    flagged_count: int = 0
    intervention_count: int = 0
    tailored_responses_json: str = "[]"
    flagged_fields_json: str = "[]"
    qa_memory_hits_json: str = "[]"
    job_summary: str = ""
    report_path: str = ""
    screenshot_path: str = ""
    retry_count: int = 0
    fallback_used: int = 0
    notes: str = ""
    created_at: str
    updated_at: str


class QueueItem(BaseModel):
    """Hydrated row from the `application_queue` table."""

    id: int
    raw_url: str
    canonical_url: str
    status: str
    application_id: int | None = None
    note: str = ""
    created_at: str
    updated_at: str


class TrackerStats(BaseModel):
    """Aggregate statistics across tracked applications."""

    total_applications: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)
    total_steps: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    runs_missing_cost: int = 0


class SkippedURL(BaseModel):
    """URL skipped or rejected during enqueue/import."""

    raw_url: str
    canonical_url: str | None = None
    reason: str


class EnqueueResult(BaseModel):
    """Outcome summary returned by `ApplicationTracker.enqueue_urls`."""

    added: list[QueueItem] = Field(default_factory=list)
    skipped: list[SkippedURL] = Field(default_factory=list)
    invalid: list[SkippedURL] = Field(default_factory=list)


def _row_to_app_record(row: sqlite3.Row) -> ApplicationRecord:
    data = dict(row)
    for col in ("filled_count", "flagged_count", "intervention_count", "retry_count", "fallback_used"):
        if data.get(col) is None:
            data[col] = 0
    if data.get("screenshot_path") is None:
        data["screenshot_path"] = ""
    return ApplicationRecord(**data)


def _row_to_queue_item(row: sqlite3.Row) -> QueueItem:
    return QueueItem(**dict(row))


class ApplicationTracker:
    """SQLite-backed tracker for application history, deduplication, and batch queue state."""

    def __init__(self, db_path: Path = Path("./data/applications.db")) -> None:
        self.db_path = db_path.expanduser()
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Idempotently add Phase 5 columns to older Phase 4 `applications` tables."""
        rows = conn.execute("PRAGMA table_info(applications)").fetchall()
        existing_cols = {str(r["name"]) for r in rows}
        for col_name, col_def in _MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE applications ADD COLUMN {col_name} {col_def}")

    def init_schema(self) -> None:
        """Create tracker and queue tables plus indexes, applying idempotent migrations."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            self._migrate_schema(conn)

    def count_applications(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM applications").fetchone()
            return int(row["cnt"]) if row else 0

    def find_existing_by_url(self, raw_url: str) -> list[ApplicationRecord]:
        """Return existing tracked applications matching the canonicalized URL (newest first)."""
        canonical = canonicalize_url(raw_url)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM applications WHERE canonical_url = ? ORDER BY id DESC",
                (canonical,),
            ).fetchall()
        return [_row_to_app_record(r) for r in rows]

    def find_similar_company_role(
        self,
        company: str,
        role_title: str,
        *,
        exclude_id: int | None = None,
    ) -> list[ApplicationRecord]:
        """Soft duplicate check matching normalized (company, role_title) when both are non-empty."""
        target = normalize_company_role(company, role_title)
        if not target[0] or not target[1]:
            return []

        with self._connect() as conn:
            if exclude_id is not None:
                rows = conn.execute(
                    "SELECT * FROM applications WHERE company != '' AND role_title != '' AND id != ? ORDER BY id DESC",
                    (exclude_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM applications WHERE company != '' AND role_title != '' ORDER BY id DESC"
                ).fetchall()

        matches: list[ApplicationRecord] = []
        for row in rows:
            if normalize_company_role(row["company"], row["role_title"]) == target:
                matches.append(_row_to_app_record(row))
        return matches

    def record_run(
        self,
        report: ApplicationReport,
        meta: RunExecutionMeta,
        resume_path: Path,
        *,
        resume_label: str = "",
        notes: str = "",
    ) -> int:
        """Persist an application fill run and return its new application ID."""
        canonical = canonicalize_url(report.url)
        ctx = report.job_context
        company = ctx.company.strip() if ctx else ""
        role_title = ctx.role_title.strip() if ctx else ""
        location = ctx.location.strip() if ctx else ""
        job_summary = ctx.summary.strip() if ctx else ""

        combined_notes_parts = [p.strip() for p in (report.notes, notes) if p and p.strip()]
        combined_notes = "\n".join(combined_notes_parts)
        now = _utc_now_iso()

        tailored_json = json.dumps(
            [item.model_dump(mode="json") for item in report.tailored_responses],
            ensure_ascii=False,
        )
        flagged_json = json.dumps(
            [item.model_dump(mode="json") for item in report.flagged_fields],
            ensure_ascii=False,
        )
        memory_hits_json = json.dumps(list(report.qa_memory_hits), ensure_ascii=False)

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO applications (
                    raw_url, canonical_url, company, role_title, location,
                    status, resume_path, resume_label, provider, model,
                    steps, duration_seconds, cost_usd, input_tokens, output_tokens,
                    cache_read_tokens, requests, pages_visited,
                    filled_count, flagged_count, intervention_count,
                    tailored_responses_json, flagged_fields_json, qa_memory_hits_json,
                    job_summary, report_path, screenshot_path, retry_count, fallback_used,
                    notes, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?
                )
                """,
                (
                    report.url,
                    canonical,
                    company,
                    role_title,
                    location,
                    report.status,
                    str(resume_path),
                    resume_label,
                    meta.provider,
                    meta.model,
                    meta.steps,
                    meta.duration_seconds,
                    meta.cost_usd,
                    meta.input_tokens,
                    meta.output_tokens,
                    meta.cache_read_tokens,
                    meta.requests,
                    report.pages_visited,
                    len(report.filled_fields),
                    len(report.flagged_fields),
                    len(report.human_interventions),
                    tailored_json,
                    flagged_json,
                    memory_hits_json,
                    job_summary,
                    meta.report_path,
                    report.screenshot_path,
                    meta.retry_count,
                    1 if meta.fallback_used else 0,
                    combined_notes,
                    now,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_application(self, app_id: int) -> ApplicationRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()
        return _row_to_app_record(row) if row else None

    def update_status(
        self,
        app_id: int,
        status: ApplicationStatus,
        notes: str | None = None,
    ) -> ApplicationRecord:
        """Update an application's lifecycle status and optionally its notes."""
        if status not in VALID_APPLICATION_STATUSES:
            allowed = ", ".join(sorted(VALID_APPLICATION_STATUSES))
            raise ValueError(f"Invalid status {status!r}. Allowed values: {allowed}")

        now = _utc_now_iso()
        with self._connect() as conn:
            if notes is not None:
                cursor = conn.execute(
                    "UPDATE applications SET status = ?, notes = ?, updated_at = ? WHERE id = ?",
                    (status, notes, now, app_id),
                )
            else:
                cursor = conn.execute(
                    "UPDATE applications SET status = ?, updated_at = ? WHERE id = ?",
                    (status, now, app_id),
                )
            if cursor.rowcount == 0:
                raise LookupError(f"Application #{app_id} not found.")
            row = conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()
        return _row_to_app_record(row)

    def list_applications(
        self,
        *,
        status: str | None = None,
        company: str | None = None,
        limit: int = 50,
    ) -> list[ApplicationRecord]:
        clauses: list[str] = []
        params: list[object] = []

        if status:
            if status not in VALID_APPLICATION_STATUSES:
                allowed = ", ".join(sorted(VALID_APPLICATION_STATUSES))
                raise ValueError(f"Invalid status filter {status!r}. Allowed values: {allowed}")
            clauses.append("status = ?")
            params.append(status)

        if company and company.strip():
            clauses.append("LOWER(company) LIKE ?")
            params.append(f"%{company.strip().lower()}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM applications {where_sql} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [_row_to_app_record(r) for r in rows]

    def get_stats(self) -> TrackerStats:
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_applications,
                    COALESCE(SUM(steps), 0) AS total_steps,
                    COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    SUM(CASE WHEN cost_usd IS NULL THEN 1 ELSE 0 END) AS runs_missing_cost
                FROM applications
                """
            ).fetchone()
            status_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status ORDER BY status"
            ).fetchall()

        return TrackerStats(
            total_applications=int(totals["total_applications"] or 0),
            status_counts={str(r["status"]): int(r["cnt"]) for r in status_rows},
            total_steps=int(totals["total_steps"] or 0),
            total_input_tokens=int(totals["total_input_tokens"] or 0),
            total_output_tokens=int(totals["total_output_tokens"] or 0),
            total_cost_usd=float(totals["total_cost_usd"] or 0.0),
            runs_missing_cost=int(totals["runs_missing_cost"] or 0),
        )

    def export_csv(self, output_path: Path) -> int:
        """Atomically export all application rows to a flat UTF-8 CSV file."""
        resolved = output_path.expanduser()
        resolved.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM applications ORDER BY id ASC").fetchall()

        fd, tmp_name = tempfile.mkstemp(
            dir=str(resolved.parent),
            prefix=".applications_export_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for row in rows:
                    row_dict = dict(row)
                    writer.writerow({col: row_dict.get(col, "") for col in CSV_COLUMNS})
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, resolved)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        return len(rows)

    def enqueue_urls(
        self,
        urls: list[str],
        *,
        note: str = "",
        force: bool = False,
    ) -> EnqueueResult:
        """Validate, canonicalize, deduplicate, and enqueue URLs into `application_queue`."""
        result = EnqueueResult()
        now = _utc_now_iso()

        with self._connect() as conn:
            for raw in urls:
                cleaned = raw.strip()
                if not cleaned:
                    continue

                try:
                    canonical = canonicalize_url(cleaned)
                except ValueError as exc:
                    result.invalid.append(SkippedURL(raw_url=cleaned, reason=str(exc)))
                    continue

                existing_q = conn.execute(
                    "SELECT * FROM application_queue WHERE canonical_url = ?",
                    (canonical,),
                ).fetchone()
                if existing_q is not None:
                    if not force or existing_q["status"] == "pending":
                        result.skipped.append(
                            SkippedURL(
                                raw_url=cleaned,
                                canonical_url=canonical,
                                reason=f"already in queue (#{existing_q['id']}, status={existing_q['status']})",
                            )
                        )
                        continue
                    # Re-queue finished item when force=True (respecting UNIQUE canonical_url).
                    conn.execute(
                        """
                        UPDATE application_queue
                        SET raw_url = ?, status = 'pending', application_id = NULL, note = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (cleaned, note, now, existing_q["id"]),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM application_queue WHERE id = ?",
                        (existing_q["id"],),
                    ).fetchone()
                    result.added.append(_row_to_queue_item(updated_row))
                    continue

                if not force:
                    existing_app = conn.execute(
                        """
                        SELECT id, status FROM applications
                        WHERE canonical_url = ? AND status IN ('submitted', 'ready_for_review', 'interview')
                        ORDER BY id DESC LIMIT 1
                        """,
                        (canonical,),
                    ).fetchone()
                    if existing_app is not None:
                        result.skipped.append(
                            SkippedURL(
                                raw_url=cleaned,
                                canonical_url=canonical,
                                reason=f"already tracked as application #{existing_app['id']} ({existing_app['status']})",
                            )
                        )
                        continue

                cursor = conn.execute(
                    """
                    INSERT INTO application_queue (raw_url, canonical_url, status, note, created_at, updated_at)
                    VALUES (?, ?, 'pending', ?, ?, ?)
                    """,
                    (cleaned, canonical, note, now, now),
                )
                row = conn.execute(
                    "SELECT * FROM application_queue WHERE id = ?",
                    (cursor.lastrowid,),
                ).fetchone()
                result.added.append(_row_to_queue_item(row))

        return result

    def list_queue(self, *, status: str | None = None) -> list[QueueItem]:
        if status:
            if status not in VALID_QUEUE_STATUSES:
                allowed = ", ".join(sorted(VALID_QUEUE_STATUSES))
                raise ValueError(f"Invalid queue status {status!r}. Allowed values: {allowed}")
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM application_queue WHERE status = ? ORDER BY id ASC",
                    (status,),
                ).fetchall()
        else:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM application_queue ORDER BY id ASC").fetchall()
        return [_row_to_queue_item(r) for r in rows]

    def next_pending_queue_item(self) -> QueueItem | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM application_queue WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
            ).fetchone()
        return _row_to_queue_item(row) if row else None

    def update_queue_item(
        self,
        queue_id: int,
        status: QueueStatus,
        *,
        application_id: int | None = None,
        note: str | None = None,
    ) -> None:
        if status not in VALID_QUEUE_STATUSES:
            allowed = ", ".join(sorted(VALID_QUEUE_STATUSES))
            raise ValueError(f"Invalid queue status {status!r}. Allowed values: {allowed}")

        now = _utc_now_iso()
        fields = ["status = ?", "updated_at = ?"]
        params: list[object] = [status, now]
        if application_id is not None:
            fields.append("application_id = ?")
            params.append(application_id)
        if note is not None:
            fields.append("note = ?")
            params.append(note)
        params.append(queue_id)

        with self._connect() as conn:
            conn.execute(
                f"UPDATE application_queue SET {', '.join(fields)} WHERE id = ?",
                params,
            )

    def remove_queue_item(self, queue_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM application_queue WHERE id = ?", (queue_id,))
            return cursor.rowcount > 0

    def clear_queue(self, *, only_done: bool = True) -> int:
        with self._connect() as conn:
            if only_done:
                cursor = conn.execute(
                    "DELETE FROM application_queue WHERE status IN ('completed', 'skipped', 'failed')"
                )
            else:
                cursor = conn.execute("DELETE FROM application_queue")
            return int(cursor.rowcount)
