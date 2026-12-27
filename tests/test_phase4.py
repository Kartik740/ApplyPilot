"""Unit tests for Phase 4: URL canonicalization, SQLite tracker, batch queue, telemetry, and CLI."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from apply_pilot.cli import app
from apply_pilot.config import Settings
from apply_pilot.prompts import build_system_message
from apply_pilot.runner import RunOutcome, _build_execution_meta
from apply_pilot.schemas import (
    ApplicationReport,
    FieldActionLog,
    FlaggedField,
    JobContext,
    RunExecutionMeta,
    TailoredResponseLog,
)
from apply_pilot.tracker import ApplicationTracker
from apply_pilot.url_utils import canonicalize_url, normalize_company_role

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


def _make_sample_report(
    url: str,
    *,
    company: str = "CloudScale Systems",
    role_title: str = "Software Engineering Intern",
    status: str = "ready_for_review",
) -> ApplicationReport:
    return ApplicationReport(
        url=url,
        status=status,  # type: ignore[arg-type]
        filled_fields=[FieldActionLog(field_name="First Name", value_used="Aarav")],
        flagged_fields=[FlaggedField(field_name="Referral Code", reason="Not in profile")],
        resume_uploaded=True,
        stopped_before_submit=True,
        notes="Stopped cleanly before Submit.",
        pages_visited=4,
        current_stage="Review & Submit",
        job_context=JobContext(
            company=company,
            role_title=role_title,
            location="Bengaluru",
            key_requirements=["Python", "FastAPI", "PostgreSQL"],
            summary="Backend & Data Infrastructure internship.",
        ),
        tailored_responses=[
            TailoredResponseLog(
                field_name="why_cloudscale",
                question="Why CloudScale?",
                answer="Built QueryPulse with FastAPI and PostgreSQL.",
                grounded_sources=["project:QueryPulse", "skill:FastAPI"],
            )
        ],
        qa_memory_hits=["earliest_joining_date"],
    )


def test_canonicalize_url_and_company_role() -> None:
    url_a = (
        "HTTPS://Boards.Greenhouse.IO:443/acme/jobs/12345/"
        "?utm_source=linkedin&utm_medium=social&gh_jid=999&gh_src=abc&jobId=42#apply"
    )
    url_b = "https://boards.greenhouse.io/acme/jobs/12345?jobId=42&gh_jid=999&fbclid=xyz&ref=top"
    assert canonicalize_url(url_a) == "https://boards.greenhouse.io/acme/jobs/12345?gh_jid=999&jobId=42"
    assert canonicalize_url(url_a) == canonicalize_url(url_b)

    # Root trailing slash & default HTTP port :80
    assert canonicalize_url("http://EXAMPLE.com:80") == "http://example.com/"
    assert canonicalize_url("http://example.com:8080/careers/?jk=77&source=x") == (
        "http://example.com:8080/careers?jk=77"
    )
    assert canonicalize_url("https://jobs.example.com/role?reqId=A1&lever-source=li") == (
        "https://jobs.example.com/role?reqId=A1"
    )

    with pytest.raises(ValueError, match="Invalid URL"):
        canonicalize_url("not-a-url")

    assert normalize_company_role("  CloudScale   Systems ", "SWE\tIntern ") == (
        "cloudscale systems",
        "swe intern",
    )


def test_tracker_db_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRACKER_DB_PATH", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.tracker_db_path == Path("./data/applications.db")


def test_prompts_include_js_iife_rule() -> None:
    sys_msg = build_system_message()
    assert "IIFE" in sys_msg
    assert "(() => { ...; return result; })()" in sys_msg


def test_build_execution_meta_extracts_usage_with_nullable_cost(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, llm_provider="google", llm_model="gemini-3.5-flash-lite")  # type: ignore[call-arg]
    fake_result = SimpleNamespace(
        steps=12,
        duration_s=18.4,
        cost_usd=None,
        usage={"input": 1200, "output": 350, "cache_read": 400, "cache_write": 0, "requests": 12},
    )
    meta = _build_execution_meta(settings, fake_result, tmp_path, tmp_path / "report.json")
    assert meta.provider == "google"
    assert meta.model == "gemini-3.5-flash-lite"
    assert meta.steps == 12
    assert meta.duration_seconds == 18.4
    assert meta.cost_usd is None
    assert meta.input_tokens == 1200
    assert meta.output_tokens == 350
    assert meta.cache_read_tokens == 400
    assert meta.cache_write_tokens == 0
    assert meta.requests == 12


def test_tracker_record_dedup_status_stats_and_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "tracker.db"
    tracker = ApplicationTracker(db_path)

    # Confirm WAL mode enabled
    conn = sqlite3.connect(str(db_path))
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert mode.lower() == "wal"

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4\n%%EOF\n")

    rep1 = _make_sample_report("https://jobs.example.com/1?utm_source=x&gh_jid=101")
    meta1 = RunExecutionMeta(
        provider="google",
        model="gemini-3.5-flash-lite",
        steps=10,
        duration_seconds=15.0,
        cost_usd=0.0025,
        input_tokens=1000,
        output_tokens=200,
        cache_read_tokens=300,
        requests=10,
        report_path=str(tmp_path / "r1.json"),
    )
    id1 = tracker.record_run(rep1, meta1, resume_path=resume)
    assert id1 == 1

    # Second run: same company/role under a different URL, cost_usd=None
    rep2 = _make_sample_report(
        "https://jobs.example.com/2?gh_jid=202",
        company="  cloudscale   systems ",
        role_title="software engineering intern",
        status="failed",
    )
    meta2 = RunExecutionMeta(
        provider="google",
        model="gemini-helium",
        steps=5,
        duration_seconds=8.0,
        cost_usd=None,
        input_tokens=500,
        output_tokens=100,
        requests=5,
        report_path=str(tmp_path / "r2.json"),
    )
    id2 = tracker.record_run(rep2, meta2, resume_path=resume)
    assert id2 == 2

    # Canonical URL duplicate match strips tracking params
    dups = tracker.find_existing_by_url("https://jobs.example.com/1/?gh_jid=101&fbclid=abc#top")
    assert [r.id for r in dups] == [id1]

    # Soft company/role duplicate check
    similar = tracker.find_similar_company_role("CloudScale Systems", "Software Engineering Intern", exclude_id=id2)
    assert [r.id for r in similar] == [id1]
    assert tracker.find_similar_company_role("", "Software Engineering Intern") == []

    # Status updates & errors
    updated = tracker.update_status(id1, "submitted", notes="Submitted manually")
    assert updated.status == "submitted"
    assert updated.notes == "Submitted manually"

    with pytest.raises(ValueError, match="Invalid status"):
        tracker.update_status(id1, "hired")  # type: ignore[arg-type]

    with pytest.raises(LookupError, match="not found"):
        tracker.update_status(9999, "submitted")

    # Filters
    assert [r.id for r in tracker.list_applications(status="submitted")] == [id1]
    assert len(tracker.list_applications(company="cloudscale")) == 2

    # Stats with nullable cost_usd
    stats = tracker.get_stats()
    assert stats.total_applications == 2
    assert stats.status_counts == {"failed": 1, "submitted": 1}
    assert stats.total_steps == 15
    assert stats.total_input_tokens == 1500
    assert stats.total_output_tokens == 300
    assert abs(stats.total_cost_usd - 0.0025) < 1e-9
    assert stats.runs_missing_cost == 1

    # Export CSV
    csv_path = tmp_path / "exports" / "apps.csv"
    exported = tracker.export_csv(csv_path)
    assert exported == 2
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["status"] == "submitted"
    assert rows[0]["company"] == "CloudScale Systems"
    assert rows[1]["cost_usd"] == ""


def test_queue_enqueue_dedup_force_and_clear(tmp_path: Path) -> None:
    tracker = ApplicationTracker(tmp_path / "queue.db")
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4\n%%EOF\n")

    # Track an already-submitted application (agent logs ready_for_review, human marks submitted)
    rep = _make_sample_report("https://jobs.example.com/submitted-role?gh_jid=10", status="ready_for_review")
    submitted_id = tracker.record_run(rep, RunExecutionMeta(), resume_path=resume)
    tracker.update_status(submitted_id, "submitted")

    res = tracker.enqueue_urls(
        [
            "https://jobs.example.com/submitted-role/?gh_jid=10&utm_source=email",  # tracked dup
            "https://jobs.example.com/new-role?utm_campaign=fall&jobId=5",          # add
            "https://jobs.example.com/new-role/?jobId=5&ref=nav",                   # queue dup
            "ftp://invalid.example.com/file",                                       # invalid
            "",                                                                     # ignored blank
        ]
    )
    assert len(res.added) == 1
    assert res.added[0].canonical_url == "https://jobs.example.com/new-role?jobId=5"
    assert len(res.skipped) == 2
    assert len(res.invalid) == 1

    # Force bypasses already-tracked skip
    forced = tracker.enqueue_urls(["https://jobs.example.com/submitted-role?gh_jid=10"], force=True)
    assert len(forced.added) == 1

    # Mark first item completed, second remains pending
    tracker.update_queue_item(res.added[0].id, "completed", note="done")
    assert tracker.clear_queue(only_done=True) == 1
    assert len(tracker.list_queue()) == 1  # pending item preserved

    # Force re-queueing a finished item resets it cleanly without UNIQUE constraint error
    tracker.update_queue_item(forced.added[0].id, "failed", note="oops")
    requeued = tracker.enqueue_urls(["https://jobs.example.com/submitted-role?gh_jid=10"], force=True)
    assert len(requeued.added) == 1
    assert requeued.added[0].status == "pending"

    assert tracker.clear_queue(only_done=False) == 1
    assert tracker.list_queue() == []


def test_cli_tracker_and_queue_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "160")
    runner = CliRunner()
    db_file = tmp_path / "cli_test.db"
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "\n".join(
            [
                "# Comment line",
                "",
                "https://jobs.example.com/a?utm_source=gh&jobId=1",
                "https://jobs.example.com/a/?jobId=1&fbclid=zzz",
                "https://jobs.example.com/b?gh_jid=2",
                "not-a-valid-url",
            ]
        ),
        encoding="utf-8",
    )

    res_imp = runner.invoke(app, ["queue", "import", str(urls_file), "--db", str(db_file)])
    assert res_imp.exit_code == 0, res_imp.stdout
    assert "Added: 2" in res_imp.stdout
    assert "Skipped: 1" in res_imp.stdout
    assert "Invalid: 1" in res_imp.stdout

    res_add = runner.invoke(
        app,
        ["queue", "add", "https://jobs.example.com/c", "--note", "priority", "--db", str(db_file)],
    )
    assert res_add.exit_code == 0, res_add.stdout

    res_qlist = runner.invoke(app, ["queue", "list", "--db", str(db_file)])
    assert res_qlist.exit_code == 0
    assert [item.canonical_url for item in ApplicationTracker(db_file).list_queue()] == [
        "https://jobs.example.com/a?jobId=1",
        "https://jobs.example.com/b?gh_jid=2",
        "https://jobs.example.com/c",
    ]
    assert "priority" in res_qlist.stdout
    assert "example.com" in res_qlist.stdout

    # Test queue run sequentially using mocked run_application
    called_urls: list[str] = []

    def fake_run_application(*, url: str, tracker_db_path: Path, **kwargs):
        called_urls.append(url)
        tr = ApplicationTracker(tracker_db_path)
        rep = _make_sample_report(url, status="ready_for_review")
        meta = RunExecutionMeta(provider="google", model="gemini-3.5-flash-lite", steps=6, cost_usd=None)
        app_id = tr.record_run(rep, meta, resume_path=tmp_path / "r.pdf")
        return RunOutcome(
            report=rep,
            report_path=tmp_path / "report.json",
            meta=meta,
            application_id=app_id,
            final_status="ready_for_review",
        )

    monkeypatch.setattr("apply_pilot.runner.run_application", fake_run_application)

    res_run = runner.invoke(
        app,
        [
            "queue",
            "run",
            "--profile",
            str(EXAMPLE_PROFILE_PATH),
            "--db",
            str(db_file),
            "--limit",
            "2",
            "--no-interactive",
        ],
    )
    assert res_run.exit_code == 0, res_run.stdout
    assert len(called_urls) == 2
    assert "jobId=1" in called_urls[0]
    assert "gh_jid=2" in called_urls[1]

    # Verify KeyboardInterrupt resets processing item cleanly back to pending
    def interrupt_run_application(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("apply_pilot.runner.run_application", interrupt_run_application)
    res_int = runner.invoke(
        app,
        [
            "queue",
            "run",
            "--profile",
            str(EXAMPLE_PROFILE_PATH),
            "--db",
            str(db_file),
            "--no-interactive",
        ],
    )
    assert res_int.exit_code == 130
    pending = ApplicationTracker(db_file).list_queue(status="pending")
    assert len(pending) == 1
    assert pending[0].canonical_url == "https://jobs.example.com/c"

    # Tracker commands
    res_tlist = runner.invoke(app, ["tracker", "list", "--db", str(db_file)])
    assert res_tlist.exit_code == 0
    assert "CloudScale" in res_tlist.stdout
    assert "Systems" in res_tlist.stdout
    assert "ready_for" in res_tlist.stdout or "ready_for_review" in res_tlist.stdout

    res_show = runner.invoke(app, ["tracker", "show", "1", "--db", str(db_file)])
    assert res_show.exit_code == 0
    assert "QueryPulse" in res_show.stdout

    res_mark = runner.invoke(
        app,
        ["tracker", "mark", "1", "submitted", "--notes", "Sent", "--db", str(db_file)],
    )
    assert res_mark.exit_code == 0
    assert "submitted" in res_mark.stdout

    res_stats = runner.invoke(app, ["tracker", "stats", "--db", str(db_file)])
    assert res_stats.exit_code == 0
    assert "Total Applications: 2" in res_stats.stdout
    assert "runs missing cost: 2" in res_stats.stdout

    csv_out = tmp_path / "out.csv"
    res_exp = runner.invoke(app, ["tracker", "export", "--out", str(csv_out), "--db", str(db_file)])
    assert res_exp.exit_code == 0
    assert csv_out.exists()

    res_clear = runner.invoke(app, ["queue", "clear", "--all", "--yes", "--db", str(db_file)])
    assert res_clear.exit_code == 0
