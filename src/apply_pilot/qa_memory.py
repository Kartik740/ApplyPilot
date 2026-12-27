"""Persistent local Q&A memory bank with atomic writes and company-aware matching."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from apply_pilot.schemas import HumanInterventionLog, QAEntry, QAScope, QASource

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NON_LEARNABLE_REPLIES = frozenset({"", "done", "skip", "abort"})
_NON_LEARNABLE_PREFIXES = ("[unavailable", "[interrupted")


def normalize_field_key(raw: str) -> str:
    """Normalize a field label or identifier into a snake_case key."""
    cleaned = _NON_ALNUM_RE.sub("_", raw.strip().lower()).strip("_")
    return cleaned or "unknown_field"


def normalize_company(raw: str | None) -> str | None:
    """Normalize a company name for case-insensitive matching."""
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    return cleaned or None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _make_entry_id(field_key: str, scope: QAScope, company: str | None) -> str:
    digest = hashlib.sha1(f"{scope}|{company or ''}|{field_key}".encode("utf-8")).hexdigest()[:8]
    return f"{field_key[:28]}-{digest}"


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class QAMemoryStore:
    """Atomic JSON-backed persistent Q&A memory bank."""

    def __init__(self, path: Path = Path("./data/qa_bank.json")) -> None:
        self.path = path.expanduser()

    def load(self) -> list[QAEntry]:
        """Load all entries from disk, returning [] cleanly if the file does not exist yet."""
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in Q&A bank file {self.path}: {exc}") from exc
        if not isinstance(raw, list):
            raise ValueError(f"Q&A bank file {self.path} must contain a JSON array.")
        return [QAEntry.model_validate(item) for item in raw]

    def _save_atomic(self, entries: list[QAEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            [entry.model_dump(mode="json") for entry in entries],
            indent=2,
            ensure_ascii=False,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".qa_bank_",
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

    def upsert(
        self,
        field_key: str,
        question: str,
        answer: str,
        *,
        scope: QAScope = "global",
        company: str | None = None,
        source: QASource = "human_intervention",
    ) -> QAEntry:
        """Create or update a Q&A entry keyed by `(normalized field_key, scope, normalized company)`."""
        norm_key = normalize_field_key(field_key)
        clean_answer = answer.strip()
        if not clean_answer:
            raise ValueError("answer must be non-empty")
        clean_question = question.strip()

        norm_company = normalize_company(company) if scope == "company" else None
        if scope == "company" and not norm_company:
            raise ValueError("company is required when scope == 'company'")

        entries = self.load()
        now = _utc_now_iso()

        for idx, existing in enumerate(entries):
            if (
                existing.field_key == norm_key
                and existing.scope == scope
                and existing.company == norm_company
            ):
                patterns = list(existing.question_patterns)
                existing_lower = {p.strip().lower() for p in patterns}
                if clean_question and clean_question.lower() not in existing_lower:
                    patterns.append(clean_question)
                updated = existing.model_copy(
                    update={
                        "question_patterns": patterns,
                        "answer": clean_answer,
                        "source": source,
                        "updated_at": now,
                    }
                )
                entries[idx] = updated
                self._save_atomic(entries)
                return updated

        new_entry = QAEntry(
            id=_make_entry_id(norm_key, scope, norm_company),
            field_key=norm_key,
            question_patterns=[clean_question] if clean_question else [],
            answer=clean_answer,
            scope=scope,
            company=norm_company,
            source=source,
            created_at=now,
            updated_at=now,
        )
        entries.append(new_entry)
        self._save_atomic(entries)
        return new_entry

    def delete(self, entry_id_or_key: str) -> bool:
        """Delete an entry by exact ID, or all entries matching normalized `field_key`."""
        target = entry_id_or_key.strip()
        if not target:
            return False
        entries = self.load()

        by_id = [e for e in entries if e.id != target]
        if len(by_id) != len(entries):
            self._save_atomic(by_id)
            return True

        norm_key = normalize_field_key(target)
        by_key = [e for e in entries if e.field_key != norm_key]
        if len(by_key) != len(entries):
            self._save_atomic(by_key)
            return True

        return False

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        limit: int = 8,
    ) -> list[QAEntry]:
        """Search saved Q&As using token overlap + substring scoring, prioritizing company scope."""
        q_clean = query.strip().lower()
        q_tokens = _tokenize(q_clean)
        if not q_clean and not q_tokens:
            return []

        norm_company = normalize_company(company)
        scored: list[tuple[int, float, str, QAEntry]] = []

        for entry in self.load():
            if entry.scope == "company":
                if not norm_company or entry.company != norm_company:
                    continue
                scope_priority = 1
            else:
                scope_priority = 0

            key_text = entry.field_key.replace("_", " ")
            patterns_text = " ".join(entry.question_patterns).lower()
            answer_text = entry.answer.lower()
            combined_text = f"{key_text} {patterns_text} {answer_text}"
            entry_tokens = _tokenize(combined_text)

            score = 0.0
            if q_clean:
                if q_clean in key_text or q_clean in patterns_text:
                    score += 3.0
                elif q_clean in answer_text:
                    score += 1.5
                q_norm_key = normalize_field_key(q_clean)
                if q_norm_key == entry.field_key:
                    score += 4.0

            if q_tokens:
                overlap = q_tokens & entry_tokens
                score += len(overlap) * 1.0
                if overlap and len(overlap) == len(q_tokens):
                    score += 2.0

            if score > 0:
                scored.append((scope_priority, score, entry.updated_at, entry))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored[:limit]]

    def get_prompt_entries(
        self,
        *,
        company: str | None = None,
        max_entries: int = 25,
    ) -> list[QAEntry]:
        """Return matching company-scoped entries first, then most recently updated global entries."""
        if max_entries <= 0:
            return []
        norm_company = normalize_company(company)
        entries = self.load()

        company_entries = [
            e for e in entries if e.scope == "company" and norm_company and e.company == norm_company
        ]
        global_entries = [e for e in entries if e.scope == "global"]

        company_entries.sort(key=lambda e: e.updated_at, reverse=True)
        global_entries.sort(key=lambda e: e.updated_at, reverse=True)

        return (company_entries + global_entries)[:max_entries]


def extract_learnable_interventions(
    interventions: list[HumanInterventionLog],
) -> list[HumanInterventionLog]:
    """Filter ask_human logs down to concrete, reusable `missing_required_field` answers.

    Keeps the latest concrete answer per normalized field name/question.
    """
    latest_by_key: dict[str, HumanInterventionLog] = {}
    order: list[str] = []

    for item in interventions:
        if item.category != "missing_required_field":
            continue
        reply = item.human_response.strip()
        lower = reply.lower()
        if lower in _NON_LEARNABLE_REPLIES or lower.startswith(_NON_LEARNABLE_PREFIXES):
            continue

        raw_key = item.field_name if item.field_name and item.field_name.strip() else item.question
        norm_key = normalize_field_key(raw_key)
        if norm_key in latest_by_key:
            order.remove(norm_key)
        latest_by_key[norm_key] = item
        order.append(norm_key)

    return [latest_by_key[key] for key in order]
