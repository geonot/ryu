"""Persistent, addressable conversation archive.

Ryu historically persisted exactly one blob — ``.ryu/scrollback/session_0.json``
— and replayed it into the main session at every startup.  That had three
problems:

1. **Startup cost.** The blob grew without bound (400 records, ~400 KB in the
   wild). Mounting it meant parsing a large JSON *and* constructing hundreds of
   widgets before the UI was interactive.
2. **No consent.** You always got last week's conversation whether you wanted it
   or not; starting clean meant `/context clear`.
3. **No addressability.** One slot. Yesterday's session overwrote the day
   before's, and there was no way to name, list or return to a specific one.

This module replaces that with a content store keyed by a short integer id:

    .ryu/conversations/index.json     ← lightweight metadata for ALL conversations
    .ryu/conversations/<id>.json      ← the heavy payload (messages + scrollback)

The split matters. ``/conversations`` lists date, summary, message and token
counts by reading *only* ``index.json`` (a few KB), so listing stays O(1) in
conversation size — no payload is touched until you actually restore one.

A conversation stores both halves of the state:

* ``messages``   — the API-visible history, so restoring rebuilds the *agent's*
  memory, not merely the visual transcript.
* ``scrollback`` — the front-end render records, so the TUI can repaint the
  conversation exactly as it looked.

Restoring either half alone would be a lie: replaying only scrollback gives you
a conversation the model cannot remember; replaying only messages gives you a
blank pane attached to a live context.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Payload keys that live in the per-conversation file rather than the index.
_HEAVY = ("messages", "scrollback")

# Bound on persisted render records — mirrors the old scrollback cap so a
# runaway session cannot produce an unopenable archive entry.
MAX_RECORDS = 400


def _now() -> str:
    # Millisecond precision: two saves inside the same second must not tie,
    # or "newest first" ordering becomes arbitrary.
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sort_key(meta: "ConversationMeta") -> tuple:
    """Newest-first ordering with a deterministic tiebreak.

    Timestamps can still collide (same millisecond, or a restored archive
    written by an older build), so fall back to numeric id — higher ids are
    younger. Non-numeric ids sort last but stay stable.
    """
    try:
        num = int(meta.id)
    except (TypeError, ValueError):
        num = -1
    return (meta.updated_at, num)


@dataclass
class ConversationMeta:
    """Index entry — everything ``/conversations`` needs, and nothing heavy."""

    id: str
    created_at: str
    updated_at: str
    summary: str = ""
    name: str = ""
    message_count: int = 0
    tokens: int = 0
    session_name: str = "main"

    def age(self) -> str:
        """Human-friendly relative age of the last update ('3h', '2d')."""
        try:
            then = datetime.fromisoformat(self.updated_at)
        except Exception:
            return "?"
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - then
        secs = int(delta.total_seconds())
        if secs < 60:
            return f"{secs}s"
        if secs < 3600:
            return f"{secs // 60}m"
        if secs < 86400:
            return f"{secs // 3600}h"
        return f"{secs // 86400}d"

    def when(self) -> str:
        """Local calendar date/time of the last update, for display."""
        try:
            dt = datetime.fromisoformat(self.updated_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone().strftime("%Y-%m-%d %H:%M")
        except Exception:
            return self.updated_at or "?"

    def label(self) -> str:
        """Best available human label: explicit name, else derived summary."""
        return self.name or self.summary or "(empty)"


@dataclass
class Conversation:
    """A full archived conversation: metadata plus both state halves."""

    meta: ConversationMeta
    messages: list[dict[str, Any]] = field(default_factory=list)
    scrollback: list[Any] = field(default_factory=list)


def derive_summary(messages: list[dict[str, Any]], scrollback: list[Any]) -> str:
    """Best-effort one-line gist of a conversation.

    Prefers the first *user* turn, since that states the intent; falls back to
    the first user render record when the API history is unavailable (e.g. a
    conversation captured from scrollback alone).
    """
    text = ""
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    break
                if isinstance(block, str):
                    text = block
                    break
        if text:
            break
    if not text:
        for rec in scrollback:
            if isinstance(rec, dict) and rec.get("kind") == "message" and rec.get("role") == "user":
                text = str(rec.get("content", ""))
                break
    # Tool-result envelopes and steering markers make for useless summaries.
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(r"^\[(steering|progress)\]\s*", "", text)
    if len(text) > 72:
        text = text[:69].rstrip() + "..."
    return text


class ConversationStore:
    """File-backed archive of conversations, addressed by short integer id.

    Every mutating operation is best-effort and never raises into the caller:
    losing an archive write must never take down a live session. Reads that hit
    corrupt JSON degrade to "that conversation is missing" rather than crashing
    the list.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.index_path = self.root / "index.json"

    # ── storage plumbing ────────────────────────────────────────────────
    def _ensure_dir(self) -> bool:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            return True
        except Exception:
            return False

    def _payload_path(self, conv_id: str) -> Path:
        return self.root / f"{conv_id}.json"

    def _read_index(self) -> dict[str, ConversationMeta]:
        try:
            raw = json.loads(self.index_path.read_text())
        except Exception:
            return {}
        out: dict[str, ConversationMeta] = {}
        for entry in raw.get("conversations", []):
            try:
                # Tolerate forward/backward schema drift: keep only known fields.
                allowed = {k: entry[k] for k in ConversationMeta.__annotations__ if k in entry}
                meta = ConversationMeta(**allowed)
                out[meta.id] = meta
            except Exception:
                continue
        return out

    def _write_index(self, metas: dict[str, ConversationMeta]) -> None:
        if not self._ensure_dir():
            return
        ordered = sorted(metas.values(), key=_sort_key, reverse=True)
        payload = {"version": 1, "conversations": [asdict(m) for m in ordered]}
        tmp = self.index_path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2, default=str))
            tmp.replace(self.index_path)  # atomic: never leave a torn index
        except Exception:
            try:
                tmp.unlink()
            except Exception:
                pass

    def _next_id(self, metas: dict[str, ConversationMeta]) -> str:
        """Smallest unused positive integer id, as a string."""
        used = set()
        for key in metas:
            try:
                used.add(int(key))
            except (TypeError, ValueError):
                continue
        # Orphaned payloads (index lost, files present) must not be overwritten.
        try:
            for path in self.root.glob("*.json"):
                if path.name == "index.json":
                    continue
                try:
                    used.add(int(path.stem))
                except ValueError:
                    continue
        except Exception:
            pass
        n = 1
        while n in used:
            n += 1
        return str(n)

    # ── public API ──────────────────────────────────────────────────────
    def list(self) -> list[ConversationMeta]:
        """All conversations, newest first. Reads only the index."""
        return sorted(self._read_index().values(), key=_sort_key, reverse=True)

    def resolve(self, ref: str) -> ConversationMeta | None:
        """Resolve a user-supplied reference to a conversation.

        Accepts an exact id, or a unique case-insensitive prefix of a name.
        Returns None when the reference is unknown or ambiguous.
        """
        ref = (ref or "").strip()
        if not ref:
            return None
        metas = self._read_index()
        if ref in metas:
            return metas[ref]
        low = ref.lower()
        hits = [m for m in metas.values() if m.name and m.name.lower().startswith(low)]
        return hits[0] if len(hits) == 1 else None

    def save(
        self,
        messages: list[dict[str, Any]],
        scrollback: list[Any],
        conv_id: str | None = None,
        name: str = "",
        session_name: str = "main",
        tokens: int = 0,
    ) -> str | None:
        """Persist a conversation, creating or updating it. Returns its id.

        Empty conversations are not archived — starting Ryu and quitting should
        not litter the store with blank entries.
        """
        if not messages and not scrollback:
            return None
        if not self._ensure_dir():
            return None
        metas = self._read_index()
        if conv_id and conv_id in metas:
            meta = metas[conv_id]
        else:
            conv_id = conv_id or self._next_id(metas)
            meta = ConversationMeta(id=conv_id, created_at=_now(), updated_at=_now())
        meta.updated_at = _now()
        meta.summary = derive_summary(messages, scrollback) or meta.summary
        meta.message_count = len(messages)
        meta.tokens = int(tokens or 0)
        meta.session_name = session_name or meta.session_name
        if name:
            meta.name = name

        records = scrollback[-MAX_RECORDS:] if isinstance(scrollback, list) else []
        payload = {
            "meta": asdict(meta),
            "messages": messages,
            "scrollback": records,
        }
        try:
            path = self._payload_path(meta.id)
            tmp = path.with_suffix(".json.tmp")
            # default=str so live widget backrefs / non-JSON values degrade to
            # text instead of aborting the whole write.
            tmp.write_text(json.dumps(payload, default=str))
            tmp.replace(path)
        except Exception:
            return None
        metas[meta.id] = meta
        self._write_index(metas)
        return meta.id

    def load(self, conv_id: str) -> Conversation | None:
        """Read a full conversation payload by id."""
        meta = self.resolve(conv_id)
        target = meta.id if meta else conv_id
        try:
            raw = json.loads(self._payload_path(target).read_text())
        except Exception:
            return None
        try:
            allowed = {
                k: raw.get("meta", {})[k]
                for k in ConversationMeta.__annotations__
                if k in raw.get("meta", {})
            }
            loaded_meta = ConversationMeta(**allowed)
        except Exception:
            loaded_meta = meta or ConversationMeta(id=target, created_at=_now(), updated_at=_now())
        return Conversation(
            meta=loaded_meta,
            messages=raw.get("messages") or [],
            scrollback=raw.get("scrollback") or [],
        )

    def rename(self, conv_id: str, name: str) -> bool:
        metas = self._read_index()
        meta = self.resolve(conv_id)
        if meta is None or meta.id not in metas:
            return False
        metas[meta.id].name = name
        self._write_index(metas)
        return True

    def delete(self, conv_id: str) -> bool:
        metas = self._read_index()
        meta = self.resolve(conv_id)
        if meta is None or meta.id not in metas:
            return False
        try:
            self._payload_path(meta.id).unlink()
        except Exception:
            pass
        del metas[meta.id]
        self._write_index(metas)
        return True

    def latest(self) -> ConversationMeta | None:
        entries = self.list()
        return entries[0] if entries else None

    # ── migration ───────────────────────────────────────────────────────
    def import_legacy_scrollback(self, legacy_dir: Path) -> str | None:
        """Fold a pre-archive ``scrollback/session_0.json`` into the store.

        Runs once: the legacy file is renamed to ``.imported`` afterwards so a
        later startup does not create a duplicate entry. Returns the new id.
        """
        path = Path(legacy_dir) / "session_0.json"
        if not path.exists():
            return None
        # Idempotence guard. Renaming the source is not sufficient on its own:
        # an older Ryu build still running in another terminal rewrites
        # session_0.json on its 30s autosave timer, which would otherwise make
        # every startup import "new" history and pile up duplicates.
        marker = Path(legacy_dir) / ".imported"
        if marker.exists():
            return None
        try:
            payload = json.loads(path.read_text())
        except Exception:
            return None
        records = payload.get("records") or []
        if not records:
            return None
        conv_id = self.save(
            messages=[],
            scrollback=records,
            name="imported history",
            session_name=str(payload.get("name", "main")),
        )
        try:
            marker.write_text(_now())
            path.rename(path.with_suffix(".json.imported"))
        except Exception:
            pass
        return conv_id
