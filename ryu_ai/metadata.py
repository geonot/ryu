"""Structured project metadata with provenance and staleness.

The previous design rendered ``.ryu/metadata.json`` as a flat
``"k: v, k: v"`` string — no structure, no provenance, no way to tell a
load-bearing architectural constraint from a throwaway note.

This module keeps the on-disk format **backward compatible** (a plain
``{key: value}`` JSON object still loads) while upgrading entries to a typed
record carrying a ``category`` (identity / stack / convention / goal /
constraint), a ``confidence`` in [0, 1], an update timestamp, and a
``source``.  Rendering groups entries by category into a dense, scannable
block and flags stale, low-confidence items so the agent can tell durable
truth from a fading guess.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("ryu")

_CATEGORIES = ("identity", "stack", "convention", "goal", "constraint", "note")
_DEFAULT_CATEGORY = "note"

# Order categories appear in the rendered section (most load-bearing first).
_CATEGORY_ORDER = {c: i for i, c in enumerate(
    ("identity", "stack", "constraint", "convention", "goal", "note")
)}

# Heuristic auto-categorization from key names when caller omits a category.
_KEY_CATEGORY_HINTS: dict[str, str] = {
    "name": "identity", "project": "identity", "description": "identity",
    "repo": "identity", "owner": "identity", "license": "identity",
    "stack": "stack", "language": "stack", "framework": "stack",
    "runtime": "stack", "db": "stack", "database": "stack", "deploy": "stack",
    "goal": "goal", "objective": "goal", "milestone": "goal",
    "constraint": "constraint", "requirement": "constraint", "must": "constraint",
    "convention": "convention", "style": "convention", "lint": "convention",
}

# Entries older than this with confidence below the floor are flagged stale.
_STALE_DAYS = 45.0
_STALE_CONF = 0.6


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _guess_category(key: str) -> str:
    k = key.lower()
    for hint, cat in _KEY_CATEGORY_HINTS.items():
        if hint in k:
            return cat
    return _DEFAULT_CATEGORY


@dataclass
class MetaEntry:
    key: str
    value: str
    category: str = _DEFAULT_CATEGORY
    confidence: float = 0.9
    source: str = "agent"
    ts_updated: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "category": self.category,
            "confidence": self.confidence,
            "source": self.source,
            "ts_updated": self.ts_updated,
        }

    @classmethod
    def from_any(cls, key: str, data: Any) -> "MetaEntry":
        # Legacy flat form: ``"key": "value"``.
        if not isinstance(data, dict):
            return cls(key=key, value=str(data), category=_guess_category(key))
        cat = str(data.get("category", _guess_category(key))).lower()
        if cat not in _CATEGORIES:
            cat = _DEFAULT_CATEGORY
        try:
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.9))))
        except (TypeError, ValueError):
            conf = 0.9
        return cls(
            key=key,
            value=str(data.get("value", "")),
            category=cat,
            confidence=conf,
            source=str(data.get("source", "agent")),
            ts_updated=str(data.get("ts_updated") or _now_iso()),
        )

    def age_days(self, now: datetime | None = None) -> float:
        now = now or datetime.now(timezone.utc)
        try:
            t = datetime.fromisoformat(self.ts_updated)
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            return 0.0
        return max(0.0, (now - t).total_seconds() / 86400.0)

    def is_stale(self, now: datetime | None = None) -> bool:
        return self.confidence < _STALE_CONF and self.age_days(now) > _STALE_DAYS


class MetadataStore:
    """Typed, provenance-aware project metadata over ``.ryu/metadata.json``."""

    def __init__(self, cwd: Path | None = None) -> None:
        self._path = (cwd or Path.cwd()) / ".ryu" / "metadata.json"
        self._entries: dict[str, MetaEntry] = {}
        self._load()

    # ── persistence ───────────────────────────────────────────────────
    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text())
        except (json.JSONDecodeError, OSError):
            log.debug("metadata.json unreadable — starting fresh", exc_info=True)
            return
        if not isinstance(raw, dict):
            return
        items = raw.get("entries") if isinstance(raw.get("entries"), dict) else raw
        for key, data in items.items():
            if key in ("version", "entries"):
                continue
            self._entries[key] = MetaEntry.from_any(key, data)

    def _flush(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 2,
                "entries": {k: e.to_dict() for k, e in self._entries.items()},
            }
            self._path.write_text(json.dumps(payload, indent=2) + "\n")
        except OSError:
            log.debug("Failed to persist metadata store", exc_info=True)

    # ── operations ────────────────────────────────────────────────────
    def set(
        self,
        key: str,
        value: str,
        *,
        category: str | None = None,
        confidence: float | None = None,
        source: str | None = None,
    ) -> str:
        existing = self._entries.get(key)
        cat = (category or (existing.category if existing else _guess_category(key))).lower()
        if cat not in _CATEGORIES:
            cat = _DEFAULT_CATEGORY
        entry = MetaEntry(
            key=key,
            value=value,
            category=cat,
            confidence=(
                confidence if confidence is not None
                else (existing.confidence if existing else 0.9)
            ),
            source=source or (existing.source if existing else "agent"),
            ts_updated=_now_iso(),
        )
        self._entries[key] = entry
        self._flush()
        return f"Metadata '{key}' updated ({cat}, conf={entry.confidence:.2f})"

    def delete(self, key: str) -> str:
        if key not in self._entries:
            return f"Metadata key {key!r} not found."
        del self._entries[key]
        self._flush()
        return f"Metadata key {key!r} deleted."

    def as_dict(self) -> dict[str, str]:
        """Flat ``{key: value}`` view (used where plain metadata is expected)."""
        return {k: e.value for k, e in self._entries.items()}

    def __len__(self) -> int:
        return len(self._entries)

    def entry(self, key: str) -> MetaEntry | None:
        return self._entries.get(key)

    # ── rendering ─────────────────────────────────────────────────────
    def build_prompt_section(self) -> str:
        """Return a compact, category-grouped ``## Project Metadata`` block.

        Returns an empty string when no metadata exists so nothing is injected
        into prompts for projects that never set any.
        """
        if not self._entries:
            return ""
        now = datetime.now(timezone.utc)
        by_cat: dict[str, list[MetaEntry]] = {}
        for e in self._entries.values():
            by_cat.setdefault(e.category, []).append(e)

        lines = ["## Project Metadata"]
        for cat in sorted(by_cat, key=lambda c: _CATEGORY_ORDER.get(c, 99)):
            entries = sorted(by_cat[cat], key=lambda e: e.key)
            parts = []
            for e in entries:
                flag = " ⚠stale" if e.is_stale(now) else ""
                conf = "" if e.confidence >= 0.85 else f"(~{e.confidence:.1f})"
                parts.append(f"{e.key}={e.value}{conf}{flag}")
            lines.append(f"- **{cat}**: " + "; ".join(parts))
        return "\n".join(lines)
