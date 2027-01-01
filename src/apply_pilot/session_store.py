"""Persistent CDP cookie session store with TTL auto-pruning, registrable-domain purge, and strict privacy."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape

console = Console()

_STORE_VERSION = 1
_ALLOWED_COOKIE_PARAMS = frozenset(
    {
        "name",
        "value",
        "domain",
        "path",
        "secure",
        "httpOnly",
        "sameSite",
        "priority",
        "sourceScheme",
        "sourcePort",
        "partitionKey",
    }
)

_MULTI_PART_SUFFIXES = frozenset(
    {
        "co.in",
        "org.in",
        "ac.in",
        "gov.in",
        "net.in",
        "res.in",
        "co.uk",
        "org.uk",
        "ac.uk",
        "gov.uk",
        "me.uk",
        "com.au",
        "net.au",
        "org.au",
        "edu.au",
        "co.jp",
        "ne.jp",
        "or.jp",
        "ac.jp",
        "com.sg",
        "org.sg",
        "edu.sg",
        "com.br",
        "co.nz",
        "co.za",
        "com.mx",
        "co.kr",
        "com.cn",
        "com.hk",
        "com.tw",
    }
)


def _utc_now_iso(now: float | None = None) -> str:
    dt = (
        datetime.fromtimestamp(now, tz=timezone.utc)
        if now is not None
        else datetime.now(timezone.utc)
    )
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso_epoch(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _normalize_domain(raw: str) -> str:
    return raw.strip().lower().lstrip(".")


def extract_registrable_domain(host_or_url: str) -> str:
    """Normalize a URL or cookie domain to its registrable domain (multi-part suffix safe)."""
    raw = (host_or_url or "").strip()
    if not raw:
        return ""

    if "://" in raw:
        host = (urlsplit(raw).hostname or "").strip().lower().strip(".")
    else:
        head = raw.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].strip()
        if head.startswith("[") and "]" in head:
            host = head[1 : head.index("]")].lower()
        else:
            host = head.rsplit(":", 1)[0] if head.count(":") == 1 else head
        host = host.strip().lower().strip(".")

    if not host:
        return ""
    if host == "localhost" or all(part.isdigit() for part in host.split(".")):
        return host

    labels = [part for part in host.split(".") if part]
    if len(labels) <= 2:
        return ".".join(labels)

    tail2 = ".".join(labels[-2:])
    if tail2 in _MULTI_PART_SUFFIXES and len(labels) >= 3:
        return ".".join(labels[-3:])
    return tail2


def _cookie_identity(cookie: dict[str, Any]) -> tuple[str, str, str, str]:
    name = str(cookie.get("name", ""))
    domain = str(cookie.get("domain", "")).strip().lower()
    path = str(cookie.get("path", "/") or "/")
    part_key = cookie.get("partitionKey")
    part_str = json.dumps(part_key, sort_keys=True) if part_key is not None else ""
    return (name, domain, path, part_str)


def _is_session_cookie(cookie: dict[str, Any]) -> bool:
    if cookie.get("_ap_is_session") is True:
        return True
    if cookie.get("session") is True:
        return True
    expires = cookie.get("expires")
    if expires is None:
        return True
    try:
        return float(expires) <= 0
    except (TypeError, ValueError):
        return True


def _is_expired_persistent(cookie: dict[str, Any], now: float) -> bool:
    if _is_session_cookie(cookie):
        return False
    try:
        exp = float(cookie["expires"])
    except (KeyError, TypeError, ValueError):
        return False
    return exp > 0 and exp < now


class PruneStats(BaseModel):
    """Breakdown of cookies evicted during automatic hygiene pruning."""

    expired_persistent: int = 0
    stale_session: int = 0
    idle: int = 0
    malformed: int = 0

    @property
    def total(self) -> int:
        return self.expired_persistent + self.stale_session + self.idle + self.malformed


def prune_cookies(
    cookies: list[dict[str, Any]],
    *,
    now: float | None = None,
    session_ttl_hours: float = 24.0,
    idle_prune_days: int = 30,
) -> tuple[list[dict[str, Any]], PruneStats]:
    """Evict malformed, expired persistent, stale session-only, and idle cookies."""
    ts = time.time() if now is None else now
    now_iso = _utc_now_iso(ts)
    session_max_age_sec = session_ttl_hours * 3600.0
    idle_max_age_sec = idle_prune_days * 86400.0

    stats = PruneStats()
    kept: list[dict[str, Any]] = []

    for raw in cookies:
        if not isinstance(raw, dict):
            stats.malformed += 1
            continue
        name = raw.get("name")
        domain = raw.get("domain")
        if not isinstance(name, str) or not name or not isinstance(domain, str) or not domain.strip():
            stats.malformed += 1
            continue

        item = dict(raw)
        is_sess = _is_session_cookie(item)
        item["_ap_is_session"] = is_sess
        saved_at_epoch = _parse_iso_epoch(item.get("_ap_saved_at"))
        last_seen_epoch = _parse_iso_epoch(item.get("_ap_last_seen_at"))
        if saved_at_epoch is None:
            item["_ap_saved_at"] = now_iso
            saved_at_epoch = ts
        if last_seen_epoch is None:
            item["_ap_last_seen_at"] = now_iso
            last_seen_epoch = ts

        if not is_sess and _is_expired_persistent(item, ts):
            stats.expired_persistent += 1
            continue
        if is_sess and (ts - saved_at_epoch) > session_max_age_sec:
            stats.stale_session += 1
            continue
        if (ts - last_seen_epoch) > idle_max_age_sec:
            stats.idle += 1
            continue

        kept.append(item)

    return kept, stats


def filter_valid_cookies(cookies: list[dict[str, Any]], *, now: float | None = None) -> list[dict[str, Any]]:
    """Keep valid non-expired persistent cookies and live session-only SSO cookies."""
    ts = time.time() if now is None else now
    kept: list[dict[str, Any]] = []
    for raw in cookies:
        if not isinstance(raw, dict):
            continue
        name = raw.get("name")
        domain = raw.get("domain")
        if not isinstance(name, str) or not name or not isinstance(domain, str) or not domain.strip():
            continue
        if _is_expired_persistent(raw, ts):
            continue
        kept.append(dict(raw))
    return kept


def merge_cookies(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    *,
    now: float | None = None,
    force_reset_saved_at: bool = False,
) -> list[dict[str, Any]]:
    """Merge incoming cookies by `(name, domain, path, partitionKey)` without self-renewing unchanged values."""
    ts = time.time() if now is None else now
    now_iso = _utc_now_iso(ts)
    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for raw in filter_valid_cookies(existing, now=ts):
        item = dict(raw)
        item.setdefault("_ap_is_session", _is_session_cookie(item))
        item.setdefault("_ap_saved_at", now_iso)
        item.setdefault("_ap_last_seen_at", now_iso)
        merged[_cookie_identity(item)] = item

    for raw in filter_valid_cookies(incoming, now=ts):
        item = dict(raw)
        key = _cookie_identity(item)
        prev = merged.get(key)
        is_sess = _is_session_cookie(item)
        item["_ap_is_session"] = is_sess
        item["_ap_last_seen_at"] = now_iso

        if prev is not None and not force_reset_saved_at and str(item.get("value", "")) == str(prev.get("value", "")):
            item["_ap_saved_at"] = prev.get("_ap_saved_at") or now_iso
        else:
            item["_ap_saved_at"] = now_iso

        merged[key] = item

    return list(merged.values())


def sanitize_cookie_for_cdp(cookie: dict[str, Any], *, now: float | None = None) -> dict[str, Any] | None:
    """Convert a stored CDP Cookie dict into a valid CookieParam dict (stripping `_ap_*` and read-only fields)."""
    if not isinstance(cookie, dict):
        return None
    name = cookie.get("name")
    domain = cookie.get("domain")
    value = cookie.get("value")
    if not isinstance(name, str) or not name or not isinstance(domain, str) or not domain.strip():
        return None
    if value is None:
        return None

    ts = time.time() if now is None else now
    if _is_expired_persistent(cookie, ts):
        return None

    param: dict[str, Any] = {
        k: v
        for k, v in cookie.items()
        if k in _ALLOWED_COOKIE_PARAMS and not k.startswith("_ap_") and v is not None
    }
    param["name"] = name
    param["value"] = str(value)
    param["domain"] = domain.strip()
    if not param.get("path"):
        param["path"] = "/"

    if not _is_session_cookie(cookie):
        try:
            param["expires"] = float(cookie["expires"])
        except (KeyError, TypeError, ValueError):
            pass

    if str(param.get("sameSite", "")).lower() == "none":
        param["secure"] = True

    return param


def count_distinct_domains(cookies: list[dict[str, Any]]) -> int:
    return len({_normalize_domain(str(c.get("domain", ""))) for c in cookies if c.get("domain")})


def collect_registrable_domains(cookies: list[dict[str, Any]]) -> set[str]:
    return {
        extract_registrable_domain(str(c.get("domain", "")))
        for c in cookies
        if c.get("domain") and extract_registrable_domain(str(c.get("domain", "")))
    }


class DomainSessionStats(BaseModel):
    """Per-domain cookie count summary (no cookie values ever stored here)."""

    domain: str
    total: int
    session: int
    persistent: int


class SessionSummary(BaseModel):
    """Aggregate summary of saved browser session cookies (safe for CLI/logs)."""

    path: str
    exists: bool
    total_cookies: int = 0
    session_cookies: int = 0
    persistent_cookies: int = 0
    distinct_domains: int = 0
    updated_at: str = ""
    domains: list[DomainSessionStats] = Field(default_factory=list)


class BrowserSessionStore:
    """Atomic JSON cookie store preserving multi-domain persistent + session-only SSO cookies."""

    def __init__(
        self,
        path: Path = Path("./data/browser_sessions/cookies.json"),
        *,
        session_ttl_hours: float = 24.0,
        idle_prune_days: int = 30,
    ) -> None:
        self.path = path.expanduser().resolve()
        self.session_ttl_hours = session_ttl_hours
        self.idle_prune_days = idle_prune_days

    def _read_envelope_unpruned(self) -> tuple[list[dict[str, Any]], str]:
        if not self.path.exists():
            return [], ""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            console.print(
                f"[yellow]Warning: could not read session store {escape(str(self.path))}: "
                f"{escape(str(exc))}[/yellow]"
            )
            return [], ""

        if not isinstance(raw, dict):
            return [], ""
        cookies = raw.get("cookies")
        updated_at = str(raw.get("updated_at", ""))
        if not isinstance(cookies, list):
            return [], updated_at
        return cookies, updated_at

    def load_raw_envelope(self, *, now: float | None = None) -> tuple[list[dict[str, Any]], str]:
        cookies, updated_at = self._read_envelope_unpruned()
        if not self.path.exists():
            return [], ""
        pruned, stats = prune_cookies(
            cookies,
            now=now,
            session_ttl_hours=self.session_ttl_hours,
            idle_prune_days=self.idle_prune_days,
        )
        if stats.total > 0:
            updated_at = self._write_atomic(pruned, now=now)
            console.print(
                f"[dim]Auto-cleaned {stats.total} expired/stale session cookie(s).[/dim]"
            )
        return pruned, updated_at

    def load_cookies(self, *, now: float | None = None) -> list[dict[str, Any]]:
        cookies, _ = self.load_raw_envelope(now=now)
        return cookies

    def _write_atomic(self, cookies: list[dict[str, Any]], *, now: float | None = None) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        updated_at = _utc_now_iso(now)
        payload = json.dumps(
            {
                "version": _STORE_VERSION,
                "updated_at": updated_at,
                "cookies": cookies,
            },
            indent=2,
            ensure_ascii=False,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".cookies_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return updated_at

    def save_cookies(
        self,
        incoming: list[dict[str, Any]],
        *,
        replace_domains: set[str] | None = None,
        force_reset_saved_at: bool = False,
        now: float | None = None,
    ) -> tuple[int, int]:
        """Merge or domain-replace incoming cookies, auto-prune, and write atomically."""
        ts = time.time() if now is None else now
        existing_raw, _ = self._read_envelope_unpruned()
        existing_pruned, _ = prune_cookies(
            existing_raw,
            now=ts,
            session_ttl_hours=self.session_ttl_hours,
            idle_prune_days=self.idle_prune_days,
        )

        norm_replace: set[str] = set()
        if replace_domains:
            norm_replace = {
                extract_registrable_domain(dom)
                for dom in replace_domains
                if dom and extract_registrable_domain(dom)
            }
            if norm_replace:
                existing_pruned = [
                    c
                    for c in existing_pruned
                    if extract_registrable_domain(str(c.get("domain", ""))) not in norm_replace
                ]

        merged = merge_cookies(
            existing_pruned,
            incoming,
            now=ts,
            force_reset_saved_at=force_reset_saved_at or bool(norm_replace),
        )
        final_cookies, _ = prune_cookies(
            merged,
            now=ts,
            session_ttl_hours=self.session_ttl_hours,
            idle_prune_days=self.idle_prune_days,
        )
        self._write_atomic(final_cookies, now=ts)
        return len(final_cookies), count_distinct_domains(final_cookies)

    def save_merged_cookies(self, incoming: list[dict[str, Any]]) -> tuple[int, int]:
        """Merge incoming cookies with existing store on disk; return `(total_cookies, distinct_domains)`."""
        if not incoming:
            existing = self.load_cookies()
            return len(existing), count_distinct_domains(existing)
        return self.save_cookies(incoming, replace_domains=None, force_reset_saved_at=False)

    def purge_domains(self, domains: set[str]) -> int:
        """Remove all stored cookies whose registrable domain matches any entry in `domains`."""
        if not self.path.exists() or not domains:
            return 0
        targets = {
            extract_registrable_domain(dom)
            for dom in domains
            if dom and extract_registrable_domain(dom)
        }
        if not targets:
            return 0

        existing_raw, _ = self._read_envelope_unpruned()
        kept = [
            c
            for c in existing_raw
            if isinstance(c, dict)
            and extract_registrable_domain(str(c.get("domain", ""))) not in targets
        ]
        removed = len(existing_raw) - len(kept)
        if removed > 0:
            if kept:
                self._write_atomic(kept)
            else:
                try:
                    self.path.unlink()
                except OSError:
                    self._write_atomic([])
        return removed

    def get_summary(self) -> SessionSummary:
        exists = self.path.exists()
        cookies, updated_at = self.load_raw_envelope()
        per_domain: dict[str, dict[str, int]] = {}
        session_count = 0
        persistent_count = 0

        for cookie in cookies:
            dom = _normalize_domain(str(cookie.get("domain", "")))
            if not dom:
                continue
            bucket = per_domain.setdefault(dom, {"total": 0, "session": 0, "persistent": 0})
            bucket["total"] += 1
            if _is_session_cookie(cookie):
                bucket["session"] += 1
                session_count += 1
            else:
                bucket["persistent"] += 1
                persistent_count += 1

        domain_stats = [
            DomainSessionStats(
                domain=dom,
                total=vals["total"],
                session=vals["session"],
                persistent=vals["persistent"],
            )
            for dom, vals in per_domain.items()
        ]
        domain_stats.sort(key=lambda d: (-d.total, d.domain))

        return SessionSummary(
            path=str(self.path),
            exists=exists,
            total_cookies=len(cookies),
            session_cookies=session_count,
            persistent_cookies=persistent_count,
            distinct_domains=len(per_domain),
            updated_at=updated_at,
            domains=domain_stats,
        )

    def clear(self, domain: str | None = None) -> int:
        """Clear all saved cookies or only those matching `domain` substring. Returns count removed."""
        if not self.path.exists():
            return 0
        existing = self.load_cookies()
        if not domain or not domain.strip():
            removed = len(existing)
            try:
                self.path.unlink()
            except OSError:
                self._write_atomic([])
            return removed

        needle = _normalize_domain(domain)
        kept = [
            c for c in existing if needle not in _normalize_domain(str(c.get("domain", "")))
        ]
        removed = len(existing) - len(kept)
        if removed > 0:
            self._write_atomic(kept)
        return removed


async def export_cookies_from_browser(browser: Any) -> list[dict[str, Any]]:
    """Read cookies across all domains via CDP Storage.getCookies (fallback: Network.getAllCookies)."""
    try:
        cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
        try:
            resp = await asyncio.to_thread(cdp, "Storage.getCookies")
        except Exception:
            resp = await asyncio.to_thread(cdp, "Network.getAllCookies")
        cookies = resp.get("cookies") if isinstance(resp, dict) else None
        if isinstance(cookies, list):
            return filter_valid_cookies(cookies)
        return []
    except Exception as exc:
        console.print(f"[yellow]Warning: could not export session cookies: {escape(str(exc))}[/yellow]")
        return []


async def restore_cookies_to_browser(
    browser: Any,
    cookies: list[dict[str, Any]],
) -> tuple[int, int]:
    """Restore sanitized cookies via CDP Storage.setCookies with per-cookie Network.setCookie fallback."""
    params: list[dict[str, Any]] = []
    skipped = 0
    now = time.time()
    for cookie in cookies:
        sanitized = sanitize_cookie_for_cdp(cookie, now=now)
        if sanitized is None:
            skipped += 1
        else:
            params.append(sanitized)

    if not params:
        return 0, skipped

    try:
        cdp = browser._cdp()  # noqa: SLF001 - verified browser-use 1.0.12 CDP helper
    except Exception as exc:
        console.print(f"[yellow]Warning: could not attach CDP for cookie restore: {escape(str(exc))}[/yellow]")
        return 0, skipped + len(params)

    try:
        await asyncio.to_thread(cdp, "Storage.setCookies", cookies=params)
        return len(params), skipped
    except Exception:
        restored = 0
        for item in params:
            try:
                await asyncio.to_thread(cdp, "Network.setCookie", **item)
                restored += 1
            except Exception:
                if str(item.get("name", "")).startswith("__Host-") and item.get("domain"):
                    alt = {k: v for k, v in item.items() if k != "domain"}
                    host = str(item["domain"]).lstrip(".")
                    alt["url"] = f"https://{host}/"
                    alt["secure"] = True
                    alt["path"] = "/"
                    try:
                        await asyncio.to_thread(cdp, "Network.setCookie", **alt)
                        restored += 1
                        continue
                    except Exception:
                        pass
                skipped += 1
        return restored, skipped


async def save_browser_session(
    browser: Any,
    store: BrowserSessionStore,
    *,
    replace_domains: set[str] | None = None,
    force_reset_saved_at: bool = False,
) -> tuple[int, int]:
    """Export cookies from the active browser and merge/replace atomically into `store`."""
    exported = await export_cookies_from_browser(browser)
    if not exported:
        return 0, 0
    return store.save_cookies(
        exported,
        replace_domains=replace_domains,
        force_reset_saved_at=force_reset_saved_at,
    )
