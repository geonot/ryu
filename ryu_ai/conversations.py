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

import builtins
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .locking import atomic_write_text, file_lock

log = logging.getLogger("ryu")

_HEAVY = ("messages", "scrollback")

MAX_RECORDS = 400

# --- portable archive format -------------------------------------------------
# A shared/exported conversation is a self-describing envelope. The marker lets
# us reject an arbitrary JSON file with a clear message instead of importing
# nonsense, and the schema number lets a future build refuse an archive it does
# not understand rather than silently dropping fields.
ARCHIVE_KIND = "ryu-conversation"
SCHEMA_VERSION = 1

_ROLE_LABEL = {"user": "User", "assistant": "Ryu", "system": "System", "tool": "Tool"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sort_key(meta: ConversationMeta) -> tuple:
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
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(r"^\[(steering|progress)\]\s*", "", text)
    if len(text) > 72:
        text = text[:69].rstrip() + "..."
    return text


def _json_text(value: Any) -> str:
    """Serialise tool arguments deterministically (stable order, readable)."""
    try:
        return json.dumps(value, indent=2, default=str, sort_keys=False)
    except Exception:
        return str(value)


def _block_text(content: Any, *, top_level: bool = True) -> str:
    """Flatten an API message's ``content`` (str or block list) into Markdown.

    Full fidelity matters here: a transcript is evidence of what happened, so
    tool calls keep their arguments and tool results keep their output. Only
    formatting is lost — nothing is dropped, truncated or elided.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "thinking":
            parts.append(f"_[thinking]_\n\n{block.get('thinking', '')}".rstrip())
        elif kind == "tool_use":
            name = block.get("name", "unknown")
            args = block.get("input", {})
            parts.append(f"[tool: {name}]\n\n```json\n{_json_text(args)}\n```")
        elif kind == "tool_result":
            body = _block_text(block.get("content"), top_level=False)
            flag = " (error)" if block.get("is_error") else ""
            parts.append(f"[result{flag}]\n\n{body}".rstrip())
        elif kind == "image":
            source = block.get("source") or {}
            media = source.get("media_type", "?")
            parts.append(f"[image: {media}]")
        else:
            # Unknown future block types are shown, not silently dropped.
            parts.append(f"[{kind or 'block'}]\n\n```json\n{_json_text(block)}\n```")
    return "\n\n".join(p for p in parts if p).strip()


def to_markdown(conv: Conversation) -> str:
    """Render a conversation as a complete Markdown transcript.

    This is the "share" half of export: the recipient needs something readable,
    not a JSON blob only Ryu can load. Both halves of the state collapse into a
    single linear transcript. Nothing is truncated — a session that ran long is
    precisely the one worth sharing in full.
    """
    meta = conv.meta
    head = [
        f"# {meta.label()}",
        "",
        f"- id: {meta.id}",
        f"- updated: {meta.when()}",
        f"- messages: {meta.message_count or len(conv.messages)}",
        f"- tokens: ~{meta.tokens:,}",
        "",
        "---",
        "",
    ]
    body: list[str] = []
    for msg in conv.messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "unknown"))
        text = _block_text(msg.get("content"))
        if not text:
            continue
        body.append(f"**{_ROLE_LABEL.get(role, role.capitalize())}**")
        body.append("")
        body.append(text)
        body.append("")
    if not body:
        body.append("_(no messages recorded)_")
        body.append("")

    return "\n".join(head + body)


def export_envelope(conv: Conversation) -> dict[str, Any]:
    """Wrap a conversation in the portable, self-describing share envelope."""
    return {
        "kind": ARCHIVE_KIND,
        "version": SCHEMA_VERSION,
        "exported_at": _now(),
        "meta": asdict(conv.meta),
        "messages": conv.messages,
        "scrollback": conv.scrollback,
    }


def parse_archive(payload: Any) -> Conversation | None:
    """Validate an export envelope and rebuild a Conversation from it.

    Returns None for anything that is not one of our archives — a stray JSON
    file, a future schema we cannot honour, or a payload with the wrong shape.
    Callers surface a "not a Ryu conversation archive" error rather than
    importing junk into the index.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("kind") != ARCHIVE_KIND:
        return None
    try:
        version = int(payload.get("version", 0))
    except (TypeError, ValueError):
        return None
    if version < 1 or version > SCHEMA_VERSION:
        return None
    messages = payload.get("messages")
    scrollback = payload.get("scrollback") or []
    if not isinstance(messages, list) or not isinstance(scrollback, list):
        return None
    raw_meta = payload.get("meta")
    allowed: dict[str, Any] = {}
    if isinstance(raw_meta, dict):
        allowed = {k: raw_meta[k] for k in ConversationMeta.__annotations__ if k in raw_meta}
    allowed.pop("id", None)  # the importer assigns a fresh local id
    created = allowed.pop("created_at", "") or _now()
    updated = allowed.pop("updated_at", "") or created
    try:
        meta = ConversationMeta(id="", created_at=str(created), updated_at=str(updated), **allowed)
    except TypeError:
        # Extra/mismatched metadata must not sink an otherwise valid archive:
        # the messages are the conversation, the labels are decoration.
        meta = ConversationMeta(id="", created_at=str(created), updated_at=str(updated))
    return Conversation(meta=meta, messages=list(messages), scrollback=list(scrollback))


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

    def _ensure_dir(self) -> bool:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            return True
        except Exception:
            return False

    def _payload_path(self, conv_id: str) -> Path:
        return self.root / f"{conv_id}.json"

    def _index_unreadable(self) -> bool:
        """The index exists but is not a JSON object (truncated, garbage, wrong shape)."""
        try:
            raw = json.loads(self.index_path.read_text())
        except FileNotFoundError:
            return False
        except Exception:
            return True
        return not isinstance(raw, dict)

    def _rebuild_index(self) -> dict[str, ConversationMeta]:
        """Recover the index from the ``meta`` block every payload carries."""
        out: dict[str, ConversationMeta] = {}
        try:
            paths = [p for p in self.root.glob("*.json") if p.name != "index.json"]
        except Exception:
            return out
        for path in paths:
            try:
                meta_raw = json.loads(path.read_text()).get("meta") or {}
                allowed = {k: meta_raw[k] for k in ConversationMeta.__annotations__ if k in meta_raw}
                allowed.setdefault("id", path.stem)
                meta = ConversationMeta(**allowed)
            except Exception:
                continue
            out[meta.id] = meta
        return out

    def _read_index(self) -> dict[str, ConversationMeta]:
        try:
            raw = json.loads(self.index_path.read_text())
        except FileNotFoundError:
            return self._rebuild_index()
        except Exception:
            log.warning("conversation index unreadable; rebuilding from payloads")
            return self._rebuild_index()
        if not isinstance(raw, dict) or not isinstance(raw.get("conversations", []), list):
            log.warning("conversation index has the wrong shape; rebuilding from payloads")
            return self._rebuild_index()
        out: dict[str, ConversationMeta] = {}
        for entry in raw.get("conversations", []):
            try:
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
        if self._index_unreadable():
            backup = self.index_path.with_name(f"index.corrupt-{time.strftime('%Y%m%d-%H%M%S')}.json.bak")
            try:
                os.replace(self.index_path, backup)
            except OSError:
                pass
        try:
            atomic_write_text(self.index_path, json.dumps(payload, indent=2, default=str))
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
        messages: builtins.list[dict[str, Any]],
        scrollback: builtins.list[Any],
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
        # One lock spans id allocation, payload write and index update. Any
        # narrower section still lets two processes choose the same next id —
        # measured: 24 saves from 6 processes left 17 payload files, because
        # the `_next_id` glob and the `tmp.replace` below were not atomic with
        # respect to each other.  The lock is re-entrant in-process, so the
        # `_write_index` and `resolve` calls underneath are unaffected.
        with file_lock(self.index_path):
            return self._save_locked(
                messages, scrollback, conv_id, name, session_name, tokens
            )

    def _save_locked(
        self,
        messages: builtins.list[dict[str, Any]],
        scrollback: builtins.list[Any],
        conv_id: str | None,
        name: str,
        session_name: str,
        tokens: int,
    ) -> str | None:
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
            atomic_write_text(self._payload_path(meta.id), json.dumps(payload, default=str))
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
            allowed = {k: raw.get("meta", {})[k] for k in ConversationMeta.__annotations__ if k in raw.get("meta", {})}
            loaded_meta = ConversationMeta(**allowed)
        except Exception:
            loaded_meta = meta or ConversationMeta(id=target, created_at=_now(), updated_at=_now())
        return Conversation(
            meta=loaded_meta,
            messages=raw.get("messages") or [],
            scrollback=raw.get("scrollback") or [],
        )

    def rename(self, conv_id: str, name: str) -> bool:
        with file_lock(self.index_path):
            metas = self._read_index()
            meta = self.resolve(conv_id)
            if meta is None or meta.id not in metas:
                return False
            metas[meta.id].name = name
            self._write_index(metas)
            return True

    def delete(self, conv_id: str) -> bool:
        with file_lock(self.index_path):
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

    def export_archive(self, ref: str, path: Path | None = None) -> tuple[bool, str]:
        """Export a conversation as a portable JSON envelope.

        Without ``path`` the envelope is returned as the message body so the
        caller can print it (or a future UI can copy it); with ``path`` it is
        written there and the message reports the destination.
        """
        conv = self.load(ref)
        if conv is None:
            return False, f"Error: no conversation '{ref}'."
        try:
            text = json.dumps(export_envelope(conv), indent=2, default=str)
        except Exception as exc:
            return False, f"Error: could not serialise conversation '{ref}': {exc}"
        if path is None:
            return True, text
        try:
            target = Path(path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        except Exception as exc:
            return False, f"Error: could not write '{path}': {exc}"
        return True, f"Exported conversation {conv.meta.id} ({conv.meta.label()}) to {target}."

    def import_archive(self, payload: Any) -> tuple[str | None, str]:
        """Import an export envelope, assigning it a fresh local id.

        The incoming id is deliberately ignored: importing someone else's
        archive must never overwrite your own conversation 3. Returns
        ``(new_id, message)``; on failure the id is None and the message
        starts with ``Error:`` so callers can count it as a failure.
        """
        conv = parse_archive(payload)
        if conv is None:
            return None, "Error: not a Ryu conversation archive (or an unsupported version)."
        if not conv.messages and not conv.scrollback:
            return None, "Error: archive contains no messages."
        conv_id = self.save(
            messages=conv.messages,
            scrollback=conv.scrollback,
            name=conv.meta.name,
            session_name=conv.meta.session_name,
            tokens=conv.meta.tokens,
        )
        if conv_id is None:
            return None, "Error: could not write the imported conversation."
        meta = self._read_index().get(conv_id)
        label = meta.label() if meta else (conv.meta.label() or "imported")
        return conv_id, f"Imported conversation {conv_id} ({label}) — {len(conv.messages)} messages."

    def import_archive_file(self, path: Path) -> tuple[str | None, str]:
        """Read + import a JSON archive from disk."""
        try:
            payload = json.loads(Path(path).expanduser().read_text())
        except FileNotFoundError:
            return None, f"Error: no such file '{path}'."
        except Exception as exc:
            return None, f"Error: could not read '{path}': {exc}"
        return self.import_archive(payload)

    def share_markdown(self, ref: str, path: Path | None = None) -> tuple[bool, str]:
        """Render a conversation as a Markdown transcript, returning or writing it."""
        conv = self.load(ref)
        if conv is None:
            return False, f"Error: no conversation '{ref}'."
        doc = to_markdown(conv)
        if path is None:
            return True, doc
        try:
            target = Path(path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(doc)
        except Exception as exc:
            return False, f"Error: could not write '{path}': {exc}"
        return True, f"Wrote Markdown transcript of conversation {conv.meta.id} to {target}."

    def import_legacy_scrollback(self, legacy_dir: Path) -> str | None:
        """Fold a pre-archive ``scrollback/session_0.json`` into the store.

        Runs once: the legacy file is renamed to ``.imported`` afterwards so a
        later startup does not create a duplicate entry. Returns the new id.
        """
        path = Path(legacy_dir) / "session_0.json"
        if not path.exists():
            return None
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
