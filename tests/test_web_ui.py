"""Unit and API tests for ApplyPilot local Web UI (FastAPI + SSE + InteractionBridge)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from apply_pilot.cli import app as cli_app
from apply_pilot.config import Settings
from apply_pilot.interaction import WebInteractionBridge
from apply_pilot.runner import RunOutcome
from apply_pilot.schemas import (
    ApplicationReport,
    FieldActionLog,
    FlaggedField,
    JobContext,
    RunExecutionMeta,
    TailoredResponseLog,
)
from apply_pilot.session_store import BrowserSessionStore
from apply_pilot.tracker import ApplicationTracker
from apply_pilot.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PROFILE = REPO_ROOT / "data" / "profile.example.json"
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00"
    b"\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_settings(
    tmp_path: Path,
    *,
    google_key: str = "SECRET-GOOGLE-KEY-XYZ123",
    groq_key: str = "SECRET-GROQ-KEY-987654",
) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="google",
        llm_model="gemini-3.5-flash-lite",
        google_api_key=google_key,
        groq_api_key=groq_key,
        llm_fallback_chain="groq|openai/gpt-oss-120b",
        browser_profile_dir=tmp_path / "browser_profile",
        session_state_path=tmp_path / "cookies.json",
        profile_path=SAMPLE_PROFILE,
        qa_bank_path=tmp_path / "qa_bank.json",
        tracker_db_path=tmp_path / "applications.db",
    )


def _make_client(
    tmp_path: Path,
    *,
    settings: Settings | None = None,
    runner_fn: Any = None,
) -> tuple[TestClient, Settings, Path]:
    cfg = settings or _make_settings(tmp_path)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    web_app = create_app(
        profile_path=SAMPLE_PROFILE,
        qa_bank_path=cfg.qa_bank_path,
        tracker_db_path=cfg.tracker_db_path,
        session_state_path=cfg.session_state_path,
        runs_dir=runs_dir,
        settings_loader=lambda **overrides: cfg.model_copy(update=overrides) if overrides else cfg,
        runner_fn=runner_fn,
    )
    return TestClient(web_app), cfg, runs_dir


def test_static_assets_and_index_served(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.headers["content-type"]
    assert "ApplyPilot" in r_index.text
    assert 'localStorage.getItem("applypilot.theme")' in r_index.text

    for asset in ("tokens.css", "styles.css", "app.js"):
        r = client.get(f"/static/{asset}")
        assert r.status_code == 200, f"{asset} returned {r.status_code}"
        assert len(r.text) > 100

    # Static path traversal must be refused.
    bad = client.get("/static/../../config.py")
    assert bad.status_code in (403, 404)


def test_overview_redacts_secrets_and_cookies(tmp_path: Path) -> None:
    secret_google = "AIzaSy-SUPER-SECRET-GOOGLE-KEY-0001"
    secret_groq = "gsk_SUPER-SECRET-GROQ-KEY-0002"
    secret_cookie = "SESSIONID-MEGA-SECRET-VALUE-9999"

    cfg = _make_settings(tmp_path, google_key=secret_google, groq_key=secret_groq)
    store = BrowserSessionStore(cfg.session_state_path)
    store.save_cookies(
        [
            {"name": "sid", "value": secret_cookie, "domain": ".example.com", "path": "/", "expires": -1},
        ]
    )

    client, _, _ = _make_client(tmp_path, settings=cfg)
    resp = client.get("/api/overview")
    assert resp.status_code == 200
    raw_body = resp.text

    # Strict redaction assertions
    assert secret_google not in raw_body
    assert secret_groq not in raw_body
    assert secret_cookie not in raw_body

    data = resp.json()
    assert data["llm"]["api_keys"]["google"] is True
    assert data["llm"]["api_keys"]["groq"] is True
    assert data["llm"]["api_keys"]["anthropic"] is False
    assert data["sessions"]["total_cookies"] == 1
    assert data["sessions"]["distinct_domains"] == 1
    assert data["profile"]["personal"]["email"] == "aarav.sharma.example@example.com"
    assert len(data["resumes"]) >= 1

    # Clearing sessions works cleanly without returning cookie values
    del_resp = client.delete("/api/sessions?domain=example.com")
    assert del_resp.status_code == 200
    assert del_resp.json()["removed"] == 1
    assert secret_cookie not in del_resp.text


def test_applications_api_crud_csv_and_screenshot_security(tmp_path: Path) -> None:
    client, cfg, runs_dir = _make_client(tmp_path)
    tracker = ApplicationTracker(cfg.tracker_db_path)

    run_dir = runs_dir / "20270101_120000"
    run_dir.mkdir(parents=True)
    shot_file = run_dir / "final_review.png"
    shot_file.write_bytes(TINY_PNG)

    report = ApplicationReport(
        url="https://jobs.acme.example/roles/42?utm_source=test",
        status="ready_for_review",
        filled_fields=[FieldActionLog(field_name="email", value_used="aarav@example.com")],
        flagged_fields=[FlaggedField(field_name="salary", reason="missing from profile")],
        resume_uploaded=True,
        stopped_before_submit=True,
        current_stage="Review & Submit",
        reached_final_review=True,
        job_context=JobContext(
            company="Acme Corp",
            role_title="Backend Engineer Intern",
            location="Remote",
            key_requirements=["Python", "FastAPI"],
            summary="Build reliable APIs.",
        ),
        tailored_responses=[
            TailoredResponseLog(
                field_name="why_acme",
                question="Why Acme?",
                answer="I enjoy building FastAPI services.",
                grounded_sources=["skill:FastAPI"],
            )
        ],
        qa_memory_hits=["earliest_joining_date"],
        selected_resume_label="backend_infra",
        selected_resume_path=str(REPO_ROOT / "data" / "sample_resume.pdf"),
        screenshot_path=str(shot_file),
    )
    report_path = run_dir / "report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    meta = RunExecutionMeta(
        provider="google",
        model="gemini-3.5-flash-lite",
        steps=12,
        duration_seconds=34.5,
        cost_usd=0.0042,
        input_tokens=1500,
        output_tokens=300,
        report_path=str(report_path),
    )
    app_id = tracker.record_run(report, meta, REPO_ROOT / "data" / "sample_resume.pdf", resume_label="backend_infra")

    # Outside runs_dir screenshot (path traversal target)
    outside_png = tmp_path / "outside.png"
    outside_png.write_bytes(TINY_PNG)
    bad_report = report.model_copy(
        update={
            "url": "https://evil.example/job/1",
            "screenshot_path": str(outside_png),
            "job_context": JobContext(company="Other Corp", role_title="Other Role"),
        }
    )
    bad_id = tracker.record_run(bad_report, meta.model_copy(update={"report_path": ""}), REPO_ROOT / "data" / "sample_resume.pdf")

    # List / filter / search
    r_list = client.get("/api/applications")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 2

    r_search = client.get("/api/applications?search=acme")
    assert r_search.status_code == 200
    assert len(r_search.json()["items"]) == 1
    assert r_search.json()["items"][0]["id"] == app_id

    # Detail includes parsed report extras
    r_detail = client.get(f"/api/applications/{app_id}")
    assert r_detail.status_code == 200
    d = r_detail.json()
    assert d["has_screenshot"] is True
    assert d["filled_fields"][0]["field_name"] == "email"
    assert d["tailored_responses"][0]["grounded_sources"] == ["skill:FastAPI"]
    assert d["qa_memory_hits"] == ["earliest_joining_date"]

    # Valid screenshot served inside runs_dir
    r_shot = client.get(f"/api/applications/{app_id}/screenshot")
    assert r_shot.status_code == 200
    assert r_shot.headers["content-type"] == "image/png"
    assert r_shot.content == TINY_PNG

    # Traversal screenshot rejected with 403
    r_bad_shot = client.get(f"/api/applications/{bad_id}/screenshot")
    assert r_bad_shot.status_code == 403

    # PATCH status & notes (valid + invalid)
    r_patch = client.patch(f"/api/applications/{app_id}", json={"status": "submitted", "notes": "Applied manually"})
    assert r_patch.status_code == 200
    assert r_patch.json()["status"] == "submitted"
    assert r_patch.json()["notes"] == "Applied manually"

    r_bad_patch = client.patch(f"/api/applications/{app_id}", json={"status": "not_a_real_status"})
    assert r_bad_patch.status_code == 400

    # Stats & CSV export
    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["status_counts"]["submitted"] == 1

    r_csv = client.get("/api/applications/export.csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert "Acme Corp" in r_csv.text


def test_queue_and_qa_crud(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path)

    # Queue CRUD
    r_add = client.post(
        "/api/queue",
        json={
            "urls": [
                "https://boards.greenhouse.io/acme/jobs/101?utm_source=x",
                "not-a-url",
            ],
            "note": "batch 1",
        },
    )
    assert r_add.status_code == 200
    res = r_add.json()
    assert len(res["added"]) == 1
    assert len(res["invalid"]) == 1
    qid = res["added"][0]["id"]

    r_get = client.get("/api/queue")
    assert r_get.status_code == 200
    assert len(r_get.json()["items"]) == 1
    assert "utm_source" not in r_get.json()["items"][0]["canonical_url"]

    assert client.delete(f"/api/queue/{qid}").status_code == 200
    assert client.delete(f"/api/queue/{qid}").status_code == 404

    r_clear = client.post("/api/queue/clear", json={"only_done": True})
    assert r_clear.status_code == 200
    assert r_clear.json()["ok"] is True

    # Q&A CRUD
    r_qa_add = client.post(
        "/api/qa",
        json={
            "field_key": "earliest_joining_date",
            "question": "When can you start?",
            "answer": "2027-03-01",
            "scope": "global",
        },
    )
    assert r_qa_add.status_code == 200
    entry_id = r_qa_add.json()["id"]

    r_qa_co = client.post(
        "/api/qa",
        json={
            "field_key": "referral_code",
            "question": "Referral code?",
            "answer": "ACME-42",
            "scope": "company",
            "company": "Acme",
        },
    )
    assert r_qa_co.status_code == 200

    assert len(client.get("/api/qa").json()["items"]) == 2
    assert len(client.get("/api/qa?scope=company").json()["items"]) == 1
    assert len(client.get("/api/qa?search=joining").json()["items"]) == 1

    assert client.delete(f"/api/qa/{entry_id}").status_code == 200
    assert client.delete(f"/api/qa/{entry_id}").status_code == 404


def test_web_interaction_bridge_prompt_and_replay() -> None:
    async def _run() -> None:
        bridge = WebInteractionBridge()
        bridge.bind_loop()

        ev1 = await bridge.emit("log", {"message": "first"})
        assert ev1.id == 1

        # ask_human sets pending_prompt, emits prompt_required, and unblocks on resolve_prompt
        task = asyncio.create_task(
            bridge.ask_human(
                category="missing_required_field",
                field_name="expected_stipend",
                question="What is your expected stipend?",
                current_url="https://jobs.example/1",
            )
        )
        await asyncio.sleep(0.02)
        assert bridge.pending_prompt is not None
        assert bridge.pending_prompt["field_name"] == "expected_stipend"

        replayed = bridge.events_since(ev1.id)
        assert any(e.type == "prompt_required" for e in replayed)

        assert bridge.resolve_prompt("25000 INR") is True
        answer = await task
        assert answer == "25000 INR"
        assert bridge.pending_prompt is None
        assert any(e.type == "prompt_resolved" for e in bridge.events_since(ev1.id))

        # review_ready + notes + abort safety
        rep = ApplicationReport(
            url="https://jobs.example/1",
            status="incomplete",
            resume_uploaded=True,
            stopped_before_submit=True,
        )
        rev_task = asyncio.create_task(bridge.wait_for_review_and_status(7, rep, "incomplete"))
        await asyncio.sleep(0.02)
        assert bridge.pending_review is not None
        assert bridge.resolve_review("submitted", notes="checked manually") is True
        chosen = await rev_task
        assert chosen == "submitted"
        assert bridge.pop_review_notes() == "checked manually"

        # Abort unblocks pending prompt
        p2 = asyncio.create_task(bridge.ask_human("captcha", None, "Solve CAPTCHA"))
        await asyncio.sleep(0.02)
        bridge.abort()
        assert await p2 == "abort"

    asyncio.run(_run())


def test_run_start_enforces_single_active_run_409(tmp_path: Path) -> None:
    gate: list[asyncio.Event] = []

    async def _mock_runner(*, url: str, bridge: Any, **kwargs: Any) -> RunOutcome:
        ev = asyncio.Event()
        gate.append(ev)
        await bridge.emit("run_started", {"url": url, "provider": "google", "model": "mock"})
        await ev.wait()
        rep = ApplicationReport(
            url=url,
            status="ready_for_review",
            resume_uploaded=True,
            stopped_before_submit=True,
        )
        await bridge.emit("run_finished", {"application_id": 1, "status": "ready_for_review", "url": url})
        return RunOutcome(
            report=rep,
            report_path=tmp_path / "report.json",
            meta=RunExecutionMeta(provider="google", model="mock", steps=2),
            application_id=1,
            final_status="ready_for_review",
        )

    client, _, _ = _make_client(tmp_path, runner_fn=_mock_runner)

    with client:
        r1 = client.post("/api/run/start", json={"url": "https://jobs.example/first"})
        assert r1.status_code == 202

        # Second concurrent start must return 409 Conflict
        r2 = client.post("/api/run/start", json={"url": "https://jobs.example/second"})
        assert r2.status_code == 409

        # Abort cleanly finishes the active mock run
        r_abort = client.post("/api/run/abort")
        assert r_abort.status_code == 200
        assert r_abort.json()["ok"] is True

        # Give background task a moment to settle
        for _ in range(40):
            st = client.get("/api/run/state").json()
            if not st["busy"]:
                break
            time.sleep(0.05)
        assert client.get("/api/run/state").json()["busy"] is False


def test_cli_ui_help_and_refuses_non_loopback_without_flag() -> None:
    runner = CliRunner()

    help_res = runner.invoke(cli_app, ["ui", "--help"])
    assert help_res.exit_code == 0
    assert "--host" in help_res.output
    assert "--port" in help_res.output
    assert "--allow-remote" in help_res.output
    assert "--no-open" in help_res.output

    deny_res = runner.invoke(cli_app, ["ui", "--host", "0.0.0.0", "--no-open"])
    assert deny_res.exit_code == 1
    assert "Refusing to bind Web UI to non-loopback host" in deny_res.output
