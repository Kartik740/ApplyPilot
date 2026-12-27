"""Canonical URL normalization and company/role matching helpers for deduplication."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from apply_pilot.schemas import validate_http_url

TRACKING_QUERY_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "referrer",
        "source",
        "gh_src",
        "lever-source",
        "ashby_jid_source",
    }
)
TRACKING_PARAM_PREFIXES = ("utm_",)
_WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_url(raw_url: str) -> str:
    """Normalize an HTTP(S) URL for deterministic duplicate detection.

    - Validates scheme (http/https) and non-empty host.
    - Lowercases scheme and hostname; strips default ports (:80 / :443).
    - Removes #fragment and collapses trailing slash (except root '/').
    - Strips common tracking params (utm_*, fbclid, gclid, gh_src, etc.) while
      preserving functional job-ID params (gh_jid, jobId, jk, reqId, id, ...).
    - Sorts remaining query params deterministically.
    """
    validated = validate_http_url(raw_url)
    parts = urlsplit(validated)

    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    if ":" in hostname:
        netloc = f"[{hostname}]"
    else:
        netloc = hostname

    port = parts.port
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"

    path = parts.path.rstrip("/") or "/"

    kept_params: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        key_lower = key.lower()
        if key_lower in TRACKING_QUERY_PARAMS or key_lower.startswith(TRACKING_PARAM_PREFIXES):
            continue
        kept_params.append((key, value))
    kept_params.sort(key=lambda item: (item[0], item[1]))
    query = urlencode(kept_params, doseq=False)

    return urlunsplit((scheme, netloc, path, query, ""))


def normalize_company_role(company: str, role_title: str) -> tuple[str, str]:
    """Normalize company and role title for soft duplicate checks."""
    norm_company = _WHITESPACE_RE.sub(" ", company.strip().lower())
    norm_role = _WHITESPACE_RE.sub(" ", role_title.strip().lower())
    return norm_company, norm_role
