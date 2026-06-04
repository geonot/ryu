"""Persistent key/value memory store for the Ryu agent.

Entries are stored in ``.ryu/memory.json`` and automatically injected into
the system prompt as a ``## Memory`` section so the agent can recall them
across context resets and process restarts.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("ryu")

_MAX_INJECT_ENTRIES = 20
_MAX_VALUE_DISPLAY = 80


class MemoryStore:
    """Lightweight persistent key/value scratchpad.

    Values are stored as ``{key: {value, ts}}`` objects in
    ``.ryu/memory.json``.  All mutating operations flush to disk
    immediately so no data is lost on process exit.
    """

    def __init__(self, data_root: Path) -> None:
        self._path = data_root / "memory.json"
        self._store: dict[str, dict[str, Any]] = {}
        self._load()

    # ── persistence ───────────────────────────────────────────────────

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text())
                if isinstance(raw, dict):
                    self._store = raw
            except (json.JSONDecodeError, OSError):
                log.debug("memory.json unreadable — starting fresh", exc_info=True)

    def _flush(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._store, indent=2))
        except OSError:
            log.debug("Failed to persist memory store", exc_info=True)

    # ── operations ────────────────────────────────────────────────────

    def set(self, key: str, value: str) -> str:
        """Store *value* under *key*, overwriting any previous entry."""
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._store[key] = {"value": value, "ts": ts}
        self._flush()
        return f"Memory set: {key!r} = {value[:60]!r}{'…' if len(value) > 60 else ''}"

    def get(self, key: str) -> str:
        """Return the stored value for *key*, or a not-found message."""
        entry = self._store.get(key)
        if entry is None:
            return f"Memory key {key!r} not found."
        return f"{key}: {entry['value']}  (set {entry['ts']})"

    def list_all(self) -> str:
        """Return a formatted table of all stored entries."""
        if not self._store:
            return "Memory is empty."
        lines = [f"Memory ({len(self._store)} entries):"]
        for k, v in self._store.items():
            preview = v["value"]
            if len(preview) > _MAX_VALUE_DISPLAY:
                preview = preview[:_MAX_VALUE_DISPLAY] + "…"
            lines.append(f"  {k}: {preview}")
        return "\n".join(lines)

    def delete(self, key: str) -> str:
        """Remove *key* from the store."""
        if key not in self._store:
            return f"Memory key {key!r} not found."
        del self._store[key]
        self._flush()
        return f"Memory key {key!r} deleted."

    def clear(self, scope: str = "session") -> str:
        """Clear entries.

        ``scope="all"`` wipes the persistent store on disk too.  The
        default ``"session"`` scope only clears the in-memory dict (the
        file retains its previous state until the next ``set``/``delete``).
        """
        count = len(self._store)
        self._store.clear()
        if scope == "all":
            self._flush()
            return f"Memory cleared ({count} entries removed from store and disk)."
        return f"Memory cleared ({count} entries removed from in-memory store)."

    # ── system-prompt injection ───────────────────────────────────────

    def build_prompt_section(self) -> str:
        """Return a ``## Memory`` markdown block for the system prompt.

        Returns an empty string when the store is empty so no noise is
        injected into prompts for projects that never use memory.
        """
        if not self._store:
            return ""
        lines = ["## Memory", ""]
        items = list(self._store.items())[:_MAX_INJECT_ENTRIES]
        for k, v in items:
            val = v["value"]
            if len(val) > _MAX_VALUE_DISPLAY:
                val = val[:_MAX_VALUE_DISPLAY] + "…"
            lines.append(f"- **{k}**: {val}")
        if len(self._store) > _MAX_INJECT_ENTRIES:
            lines.append(f"- *(+{len(self._store) - _MAX_INJECT_ENTRIES} more entries — use `memory list` to see all)*")
        lines.append("")
        return "\n".join(lines)
