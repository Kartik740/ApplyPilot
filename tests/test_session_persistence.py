"""Unit tests for persistent CDP cookie sessions, checkpoints, graceful close, and .gitignore protection."""

from __future__ import annotations

import asyncio
import builtins
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from apply_pilot.cli import app
from apply_pilot.config import Settings
from apply_pilot.runner import RunOutcome, _graceful_stop_browser, run_application_async
from apply_pilot.schemas import ApplicationReport, RunExecutionMeta
from apply_pilot.session_store import (
    BrowserSessionStore,
    extract_registrable_domain,
    merge_cookies,
    prune_cookies,
    restore_cookies_to_browser,
    sanitize_cookie_for_cdp,
)
from apply_pilot.tools import AgentRunState, build_agent_tools, get_registered_tool

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PROFILE_PATH = REPO_ROOT / "data" / "profile.example.json"


class _FakeCookieBrowser:
    def __init__(
        self,
        cookies: list[dict[str, Any]] | None = None,
        *,
        fail_batch_set: bool = False,
        fail_cookie_name: str | None = None,
    ) -> None:
        self.cookies = list(cookies or [])
        self.fail_batch_set = fail_batch_set
        self.fail_cookie_name = fail_cookie_name
        self.cdp_calls: list[tuple[str, dict[str, Any]]] = []
        self.stopped = False
        self.started = False

    def _cdp(self):
        def call(method: str, **params: Any) -> dict[str, Any]:
            self.cdp_calls.append((method, params))
            if method in ("Storage.getCookies", "Network.getAllCookies"):
                return {"cookies": self.cookies}
            if method == "Storage.setCookies":
                if self.fail_batch_set:
                    raise RuntimeError("Batch cookie rejected")
                return {}
            if method == "Network.setCookie":
                if self.fail_cookie_name and params.get("name") == self.fail_cookie_name:
                    raise RuntimeError("Strict cookie rejected")
                return {"success": True}
            if method == "Browser.close":
                return {}
            return {}

        return call

    async def start(self) -> dict[str, str]:
        self.started = True
        return {}

    async def stop(self) -> list[Path]:
        self.stopped = True
        return []


def test_session_store_atomic_merge_and_expiry_filtering(tmp_path: Path) -> None:
    store_path = tmp_path / "sessions" / "cookies.json"
    store = BrowserSessionStore(store_path)
    future = time.time() + 3600
    past = time.time() - 3600

    # Portal A cookies: 1 session-only SSO + 1 persistent + 1 expired
    total_a, doms_a = store.save_merged_cookies(
        [
            {"name": "sso_a", "value": "secret-a1", "domain": ".amazon.jobs", "path": "/", "session": True, "expires": -1},
            {"name": "pref_a", "value": "dark", "domain": ".amazon.jobs", "path": "/", "expires": future},
            {"name": "old_a", "value": "stale", "domain": ".amazon.jobs", "path": "/", "expires": past},
        ]
    )
    assert total_a == 2
    assert doms_a == 1

    # Portal B cookies merged without wiping Portal A
    total_b, doms_b = store.save_merged_cookies(
        [
            {"name": "auth_b", "value": "secret-b1", "domain": ".internshala.com", "path": "/", "expires": -1},
            # Update sso_a with rotated value
            {"name": "sso_a", "value": "secret-a2", "domain": ".amazon.jobs", "path": "/", "session": True, "expires": -1},
        ]
    )
    assert total_b == 3
    assert doms_b == 2

    loaded = store.load_cookies()
    values_by_key = {(c["name"], c["domain"]): c["value"] for c in loaded}
    assert values_by_key[("sso_a", ".amazon.jobs")] == "secret-a2"
    assert values_by_key[("pref_a", ".amazon.jobs")] == "dark"
    assert values_by_key[("auth_b", ".internshala.com")] == "secret-b1"
    assert ("old_a", ".amazon.jobs") not in values_by_key

    # Summary NEVER leaks cookie values
    summary = store.get_summary()
    assert summary.total_cookies == 3
    assert summary.session_cookies == 2
    assert summary.persistent_cookies == 1
    assert summary.distinct_domains == 2
    assert "secret-a2" not in summary.model_dump_json()
    assert "secret-b1" not in summary.model_dump_json()

    # Clear one domain preserves the other
    assert store.clear(domain="amazon") == 2
    remaining = store.load_cookies()
    assert len(remaining) == 1
    assert remaining[0]["domain"] == ".internshala.com"

    # Clear all removes file
    assert store.clear() == 1
    assert not store_path.exists()


def test_sanitize_cookie_and_restore_batch_fallback() -> None:
    future = time.time() + 3600
    past = time.time() - 3600

    # Session cookie strips read-only fields & omits expires
    sanitized_sess = sanitize_cookie_for_cdp(
        {
            "name": "SID",
            "value": "val",
            "domain": ".atoz.amazon",
            "path": "/",
            "size": 12,
            "session": True,
            "sameParty": False,
            "expires": -1,
            "sameSite": "None",
            "secure": False,
        }
    )
    assert sanitized_sess is not None
    assert "size" not in sanitized_sess
    assert "session" not in sanitized_sess
    assert "sameParty" not in sanitized_sess
    assert "expires" not in sanitized_sess
    assert sanitized_sess["secure"] is True  # SameSite=None invariant

    # Persistent cookie keeps expires
    sanitized_pers = sanitize_cookie_for_cdp(
        {"name": "P", "value": "1", "domain": "example.com", "expires": future}
    )
    assert sanitized_pers is not None and sanitized_pers["expires"] == future

    # Expired and malformed rejected
    assert sanitize_cookie_for_cdp({"name": "OLD", "value": "1", "domain": "example.com", "expires": past}) is None
    assert sanitize_cookie_for_cdp({"name": "", "value": "1", "domain": "example.com"}) is None

    # Batch failure falls back to per-cookie Network.setCookie so bad cookie doesn't block good ones
    cookies = [
        {"name": "good_1", "value": "v1", "domain": ".amazon.jobs", "path": "/", "expires": -1},
        {"name": "bad_one", "value": "v2", "domain": ".amazon.jobs", "path": "/", "expires": -1},
        {"name": "good_2", "value": "v3", "domain": ".internshala.com", "path": "/", "expires": future},
    ]
    fake_browser = _FakeCookieBrowser(fail_batch_set=True, fail_cookie_name="bad_one")
    restored, skipped = asyncio.run(restore_cookies_to_browser(fake_browser, cookies))
    assert restored == 2
    assert skipped == 1


def test_ask_human_login_saves_cookies_on_done_not_abort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = BrowserSessionStore(tmp_path / "cookies.json")
    browser = _FakeCookieBrowser(
        cookies=[{"name": "sso", "value": "live-token", "domain": ".atoz.amazon", "path": "/", "expires": -1}]
    )
    state = AgentRunState()
    tools = build_agent_tools(
        state,
        browser=browser,
        session_store=store,
        interactive=True,
        headless=False,
    )
    ask_human = get_registered_tool(tools, "ask_human")

    # Abort must NOT save cookies
    monkeypatch.setattr(builtins, "input", lambda _p="": "abort")
    asyncio.run(ask_human(category="login_or_2fa", question="Log in"))
    assert not store.path.exists()

    # Empty Enter / 'done' saves immediately
    monkeypatch.setattr(builtins, "input", lambda _p="": "")
    asyncio.run(ask_human(category="login_or_2fa", question="Log in"))
    assert store.path.exists()
    assert store.get_summary().total_cookies == 1


def test_teardown_saves_cookies_on_failure_and_calls_graceful_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_path = tmp_path / "cookies.json"
    fake_browser = _FakeCookieBrowser(
        cookies=[{"name": "sso", "value": "saved-on-crash", "domain": ".atoz.amazon", "path": "/", "expires": -1}]
    )

    class _CrashingAgent:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def run(self, max_steps: int = 40) -> Any:
            raise RuntimeError("boom mid-run")

    monkeypatch.setattr("apply_pilot.runner._build_browser", lambda *a, **kw: fake_browser)
    monkeypatch.setattr("apply_pilot.runner.Agent", _CrashingAgent)
    monkeypatch.setattr("apply_pilot.runner.create_resilient_llm", lambda s: (object(), None))

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="google",
        google_api_key="dummy",
        browser_profile_dir=tmp_path / "profile",
        headless=True,
    )
    with pytest.raises(RuntimeError, match="boom mid-run"):
        asyncio.run(
            run_application_async(
                url="https://atoz.amazon/en-us/jobs/job/10627794",
                profile_path=EXAMPLE_PROFILE_PATH,
                settings=settings,
                runs_dir=tmp_path / "runs",
                session_state_path=store_path,
                persist_session=True,
                interactive=False,
                learn=False,
                confirm_status=False,
            )
        )

    assert store_path.exists()
    assert BrowserSessionStore(store_path).get_summary().total_cookies == 1
    assert any(m == "Browser.close" for m, _ in fake_browser.cdp_calls)
    assert fake_browser.stopped is True

    # Verify chrome attach mode NEVER sends Browser.close
    attach_browser = _FakeCookieBrowser()
    asyncio.run(_graceful_stop_browser(attach_browser, browser_mode="chrome", save_session=False))  # type: ignore[arg-type]
    assert not any(m == "Browser.close" for m, _ in attach_browser.cdp_calls)
    assert attach_browser.stopped is True


def test_test_local_isolates_session_and_cli_session_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    calls: list[dict[str, Any]] = []

    def fake_run_application(**kwargs: Any) -> RunOutcome:
        calls.append(kwargs)
        rep = ApplicationReport(
            url=kwargs["url"],
            status="ready_for_review",
            resume_uploaded=True,
            stopped_before_submit=True,
        )
        return RunOutcome(report=rep, report_path=tmp_path / "r.json", meta=RunExecutionMeta())

    monkeypatch.setattr("apply_pilot.runner.run_application", fake_run_application)
    res_local = runner.invoke(app, ["test-local", "--no-interactive"])
    assert res_local.exit_code == 0, res_local.stdout
    assert calls[-1]["isolate_session"] is True
    assert calls[-1]["persist_session"] is False

    # Seed store and test session status / clear CLI
    sess_file = tmp_path / "cookies.json"
    store = BrowserSessionStore(sess_file)
    store.save_merged_cookies(
        [
            {"name": "s1", "value": "topsecret-xyz", "domain": ".atoz.amazon", "path": "/", "expires": -1},
            {"name": "s2", "value": "othersecret-abc", "domain": ".internshala.com", "path": "/", "expires": -1},
        ]
    )

    res_status = runner.invoke(app, ["session", "status", "--session-file", str(sess_file)])
    assert res_status.exit_code == 0, res_status.stdout
    assert "atoz.amazon" in res_status.stdout
    assert "internshala.com" in res_status.stdout
    assert "topsecret-xyz" not in res_status.stdout
    assert "othersecret-abc" not in res_status.stdout

    res_clear = runner.invoke(
        app,
        ["session", "clear", "--domain", "amazon", "--yes", "--session-file", str(sess_file)],
    )
    assert res_clear.exit_code == 0, res_clear.stdout
    assert store.get_summary().total_cookies == 1
    assert store.get_summary().domains[0].domain == "internshala.com"


def test_gitignore_protects_session_and_profile_artifacts() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        "data/browser_profile/",
        "data/browser_sessions/",
        "data/*cookies*.json",
        "data/*session*.json",
        "data/*storage_state*.json",
    ):
        assert pattern in gitignore

    if (REPO_ROOT / ".git").exists():
        res = subprocess.run(
            [
                "git",
                "check-ignore",
                "data/browser_profile/test",
                "data/browser_sessions/cookies.json",
                "data/my_cookies.json",
                "data/portal_session.json",
                "data/storage_state.json",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert "cookies.json" in res.stdout


def test_extract_registrable_domain_and_multi_part_suffixes() -> None:
    assert extract_registrable_domain("https://atoz.amazon/en-us/jobs/job/10627794") == "atoz.amazon"
    assert extract_registrable_domain(".auth.workday.com") == "workday.com"
    assert extract_registrable_domain("jobs.acme.co.in") == "acme.co.in"
    assert extract_registrable_domain("https://careers.sub.domain.co.uk:8443/apply") == "domain.co.uk"
    assert extract_registrable_domain("co.in") == "co.in"
    assert extract_registrable_domain("127.0.0.1:8000") == "127.0.0.1"


def test_prune_cookies_ttl_idle_no_self_renewal_and_strip_ap_metadata(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    base_now = 1_800_000_000.0

    def iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    cookies = [
        # Valid fresh session cookie (2h old, TTL=24h)
        {
            "name": "fresh_sess",
            "value": "v1",
            "domain": ".atoz.amazon",
            "path": "/",
            "session": True,
            "expires": -1,
            "_ap_is_session": True,
            "_ap_saved_at": iso(base_now - 2 * 3600),
            "_ap_last_seen_at": iso(base_now - 3600),
        },
        # Stale session cookie (25h old, TTL=24h)
        {
            "name": "stale_sess",
            "value": "v2",
            "domain": ".atoz.amazon",
            "path": "/",
            "session": True,
            "expires": -1,
            "_ap_is_session": True,
            "_ap_saved_at": iso(base_now - 25 * 3600),
            "_ap_last_seen_at": iso(base_now - 3600),
        },
        # Expired persistent cookie
        {
            "name": "expired_pers",
            "value": "v3",
            "domain": ".example.com",
            "path": "/",
            "expires": base_now - 60,
            "_ap_is_session": False,
            "_ap_saved_at": iso(base_now - 3600),
            "_ap_last_seen_at": iso(base_now - 3600),
        },
        # Idle persistent cookie (35 days idle, limit 30 days)
        {
            "name": "idle_pers",
            "value": "v4",
            "domain": ".oldportal.com",
            "path": "/",
            "expires": base_now + 86400 * 90,
            "_ap_is_session": False,
            "_ap_saved_at": iso(base_now - 86400 * 40),
            "_ap_last_seen_at": iso(base_now - 86400 * 35),
        },
        # Valid persistent cookie
        {
            "name": "valid_pers",
            "value": "v5",
            "domain": ".internshala.com",
            "path": "/",
            "expires": base_now + 86400 * 30,
            "_ap_is_session": False,
            "_ap_saved_at": iso(base_now - 86400 * 5),
            "_ap_last_seen_at": iso(base_now - 86400 * 2),
        },
    ]

    kept, stats = prune_cookies(cookies, now=base_now, session_ttl_hours=24.0, idle_prune_days=30)
    assert [c["name"] for c in kept] == ["fresh_sess", "valid_pers"]
    assert stats.stale_session == 1
    assert stats.expired_persistent == 1
    assert stats.idle == 1
    assert stats.total == 3

    # load_cookies() rewrites cookies.json immediately when stale items are pruned
    store_path = tmp_path / "cookies.json"
    store = BrowserSessionStore(store_path, session_ttl_hours=24.0, idle_prune_days=30)
    store._write_atomic(cookies, now=base_now)  # noqa: SLF001
    loaded = store.load_cookies(now=base_now)
    assert [c["name"] for c in loaded] == ["fresh_sess", "valid_pers"]
    on_disk = json.loads(store_path.read_text(encoding="utf-8"))
    assert len(on_disk["cookies"]) == 2

    # Unchanged value does NOT reset _ap_saved_at; changed value or forced reset DOES
    old_saved = iso(base_now - 10 * 3600)
    existing = [
        {
            "name": "sid",
            "value": "same-val",
            "domain": ".atoz.amazon",
            "path": "/",
            "session": True,
            "expires": -1,
            "_ap_is_session": True,
            "_ap_saved_at": old_saved,
            "_ap_last_seen_at": old_saved,
        }
    ]
    merged_same = merge_cookies(
        existing,
        [{"name": "sid", "value": "same-val", "domain": ".atoz.amazon", "path": "/", "session": True, "expires": -1}],
        now=base_now,
    )
    assert merged_same[0]["_ap_saved_at"] == old_saved
    assert merged_same[0]["_ap_last_seen_at"] == iso(base_now)

    merged_changed = merge_cookies(
        existing,
        [{"name": "sid", "value": "new-val", "domain": ".atoz.amazon", "path": "/", "session": True, "expires": -1}],
        now=base_now,
    )
    assert merged_changed[0]["_ap_saved_at"] == iso(base_now)

    merged_forced = merge_cookies(
        existing,
        [{"name": "sid", "value": "same-val", "domain": ".atoz.amazon", "path": "/", "session": True, "expires": -1}],
        now=base_now,
        force_reset_saved_at=True,
    )
    assert merged_forced[0]["_ap_saved_at"] == iso(base_now)

    # sanitize_cookie_for_cdp strips all _ap_* metadata keys
    sanitized = sanitize_cookie_for_cdp(merged_same[0], now=base_now)
    assert sanitized is not None
    assert not any(k.startswith("_ap_") for k in sanitized)


def test_reactive_invalidation_purge_abort_and_replace_on_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_path = tmp_path / "cookies.json"
    store = BrowserSessionStore(store_path)
    store.save_cookies(
        [
            {"name": "old_dead_sid", "value": "dead", "domain": ".atoz.amazon", "path": "/", "expires": -1},
            {"name": "keep_me", "value": "alive", "domain": ".internshala.com", "path": "/", "expires": -1},
        ]
    )

    class _UrlBrowser(_FakeCookieBrowser):
        def _cdp(self):
            base = super()._cdp()

            def call(method: str, **params: Any) -> dict[str, Any]:
                if method == "Runtime.evaluate":
                    return {"result": {"value": "https://atoz.amazon/login"}}
                return base(method, **params)

            return call

    browser = _UrlBrowser(
        cookies=[
            {"name": "new_live_sid", "value": "fresh", "domain": ".atoz.amazon", "path": "/", "expires": -1},
        ]
    )
    state = AgentRunState(target_url="https://atoz.amazon/en-us/jobs/job/10627794")
    tools = build_agent_tools(
        state,
        browser=browser,
        session_store=store,
        interactive=True,
        headless=False,
    )
    ask_human = get_registered_tool(tools, "ask_human")

    # 1. Abort purges target portal cookies on disk and leaves internshala untouched
    monkeypatch.setattr(builtins, "input", lambda _p="": "abort")
    asyncio.run(ask_human(category="login_or_2fa", question="Please log in"))
    after_abort = store.load_cookies()
    assert [(c["name"], c["domain"]) for c in after_abort] == [("keep_me", ".internshala.com")]

    # 2. Seed dead cookie again, reply 'done' -> replaces domain cleanly (drops old_dead_sid!)
    store.save_cookies(
        [{"name": "old_dead_sid", "value": "dead2", "domain": ".atoz.amazon", "path": "/", "expires": -1}]
    )
    monkeypatch.setattr(builtins, "input", lambda _p="": "done")
    asyncio.run(ask_human(category="login_or_2fa", question="Please log in"))
    after_done = store.load_cookies()
    names = {c["name"] for c in after_done}
    assert "old_dead_sid" not in names
    assert "new_live_sid" in names
    assert "keep_me" in names


def test_blocked_auth_teardown_purges_instead_of_resaving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    store_path = tmp_path / "cookies.json"
    store = BrowserSessionStore(store_path)
    store.save_cookies(
        [
            {"name": "stale_amazon", "value": "dead", "domain": ".atoz.amazon", "path": "/", "expires": -1},
            {"name": "valid_other", "value": "ok", "domain": ".internshala.com", "path": "/", "expires": -1},
        ]
    )

    fake_browser = _FakeCookieBrowser(
        cookies=[
            {"name": "stale_amazon", "value": "dead", "domain": ".atoz.amazon", "path": "/", "expires": -1},
        ]
    )

    class _BlockedAgent:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def run(self, max_steps: int = 40) -> Any:
            return SimpleNamespace(
                status="completed",
                steps=1,
                duration_s=1.0,
                cost_usd=None,
                usage={},
                structured_output=ApplicationReport(
                    url="https://atoz.amazon/en-us/jobs/job/10627794",
                    status="blocked_auth_or_captcha",
                    resume_uploaded=False,
                    stopped_before_submit=True,
                    stop_reason="blocked_auth_or_captcha",
                ),
                final_result=lambda: None,
            )

    monkeypatch.setattr("apply_pilot.runner._build_browser", lambda *a, **kw: fake_browser)
    monkeypatch.setattr("apply_pilot.runner.Agent", _BlockedAgent)
    monkeypatch.setattr("apply_pilot.runner.create_resilient_llm", lambda s: (object(), None))

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="google",
        google_api_key="dummy",
        browser_profile_dir=tmp_path / "profile",
        headless=True,
    )
    asyncio.run(
        run_application_async(
            url="https://atoz.amazon/en-us/jobs/job/10627794",
            profile_path=EXAMPLE_PROFILE_PATH,
            settings=settings,
            runs_dir=tmp_path / "runs",
            session_state_path=store_path,
            persist_session=True,
            interactive=False,
            learn=False,
            confirm_status=False,
        )
    )

    remaining = store.load_cookies()
    assert [(c["name"], c["domain"]) for c in remaining] == [("valid_other", ".internshala.com")]
