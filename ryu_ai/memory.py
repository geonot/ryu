"""Persistent, on-demand memory for the Ryu agent.

Model
-----
Every memory has three parts:

* ``key``     — stable identifier
* ``summary`` — one line (<= 160 chars) saying what the memory is about
* ``data``    — the full content, unbounded

Nothing is injected into the prompt. The agent browses ``key + summary``
with ``memory_list`` (optionally relevance-ranked by a query) and pulls the
full ``data`` with ``memory_get`` only when it needs it. This keeps resident
context at zero while making every memory discoverable, and avoids the old
failure mode of truncated bodies being shown every turn.

Entries also carry ``kind``, ``tags``, ``confidence``, ``pinned`` and access
stats; these drive ordering in ``memory_list`` (salience) and ranking for
queries (TF-IDF relevance blended with salience).

Stored in ``.ryu/memory.json`` (envelope version 3). Older files — v2
``value`` entries and the legacy flat ``{key: {value, ts}}`` schema — load
transparently; missing summaries are derived from the first line of data and
written back on load.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .locking import LockTimeout, atomic_write_text, file_lock

log = logging.getLogger("ryu")

_KIND_WEIGHT: dict[str, float] = {
    "decision": 1.00,
    "pitfall": 0.95,
    "convention": 0.90,
    "glossary": 0.75,
    "preference": 0.70,
    "fact": 0.55,
    "summary": 0.85,
    "todo": 0.50,
}
_DEFAULT_KIND = "fact"

_RECENCY_HALFLIFE_DAYS = 14.0
_FREQ_WEIGHT = 0.25
_PIN_BOOST = 0.50

_SUMMARY_MAX = 160

_VALID_KINDS = set(_KIND_WEIGHT)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    """a an the of to in on for and or but is are was were be been being this that these those it its
    with as at by from into over under then than so if else while do does did has have had not no yes
    you your we our they their he she his her i me my mine ours yours them us can will would should could
    use used using set get add new make made also just only more most less least very much many few
    """.split()
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stem(word: str) -> str:
    """Light, dependency-free suffix stripper (a pragmatic Porter subset).

    Unifies common morphological variants so the lexical index matches across
    inflections: ``tokens``→``token``, ``scaling``→``scal``, ``decisions``→
    ``decision``, ``running``→``run``.  This materially lifts recall under
    vocabulary mismatch without any model or network dependency.  It is
    intentionally conservative — over-stemming hurts precision more than it
    helps recall at our corpus sizes.
    """
    w = word
    if len(w) <= 3:
        return w
    for suf in ("sses", "ies", " ss"):
        if w.endswith(suf):
            w = w[: -len(suf)] + ("ss" if suf != "ies" else "i")
            break
    else:
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
    for suf in ("ing", "edly", "ed", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1]


def _content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed and stemmed — used for relevance scoring."""
    return [_stem(t) for t in _tokenize(text) if t not in _STOPWORDS]


def derive_summary(data: str, limit: int = _SUMMARY_MAX) -> str:
    """First non-empty line of *data*, cut at a word boundary to *limit*."""
    for line in data.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            break
    else:
        return ""
    line = re.sub(r"\s+", " ", line)
    if len(line) <= limit:
        return line
    cut = line[: limit - 1].rsplit(" ", 1)[0] or line[: limit - 1]
    return cut.rstrip(" ,;:-—") + "…"


def _clean_summary(summary: str | None, data: str) -> str:
    s = re.sub(r"\s+", " ", (summary or "").strip())
    if not s:
        return derive_summary(data)
    if len(s) > _SUMMARY_MAX:
        s = s[: _SUMMARY_MAX - 1].rstrip() + "…"
    return s


_CONTENT_FIELDS = ("key", "summary", "data", "kind", "tags", "confidence", "source", "ts_created")


def _content_equal(a: MemoryEntry, b: MemoryEntry) -> bool:
    """True when *a* and *b* differ at most in usage metadata (reads, pin)."""
    return all(getattr(a, f) == getattr(b, f) for f in _CONTENT_FIELDS)


@dataclass
class MemoryEntry:
    """A single structured memory: key + one-line summary + full data."""

    key: str
    summary: str
    data: str
    kind: str = _DEFAULT_KIND
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.9
    source: str = "agent"
    pinned: bool = False
    ts_created: str = field(default_factory=_now_iso)
    ts_accessed: str = field(default_factory=_now_iso)
    access_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, key: str, data: dict[str, Any]) -> MemoryEntry:
        kind = str(data.get("kind", _DEFAULT_KIND)).lower()
        if kind not in _VALID_KINDS:
            kind = _DEFAULT_KIND
        tags = data.get("tags") or []
        if not isinstance(tags, list):
            tags = [str(tags)]
        try:
            confidence = float(data.get("confidence", 0.9))
        except (TypeError, ValueError):
            confidence = 0.9
        try:
            access_count = int(data.get("access_count", 0))
        except (TypeError, ValueError):
            access_count = 0
        ts_created = data.get("ts_created") or data.get("ts") or _now_iso()
        body = str(data["data"] if "data" in data else data.get("value", ""))
        return cls(
            key=key,
            summary=_clean_summary(data.get("summary"), body),
            data=body,
            kind=kind,
            tags=[str(t) for t in tags],
            confidence=max(0.0, min(1.0, confidence)),
            source=str(data.get("source", "agent")),
            pinned=bool(data.get("pinned", False)),
            ts_created=ts_created,
            ts_accessed=data.get("ts_accessed") or ts_created,
            access_count=access_count,
        )

    def age_days(self, now: datetime | None = None) -> float:
        now = now or datetime.now(timezone.utc)
        try:
            created = datetime.fromisoformat(self.ts_created)
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            return 0.0
        return max(0.0, (now - created).total_seconds() / 86400.0)

    def search_text(self) -> str:
        # Summary and key are weighted by repetition: they are the curated,
        # high-signal part of the entry.
        return f"{self.key} {self.key} {self.summary} {self.summary} {self.data} {' '.join(self.tags)} {self.kind}"


def _entries_corrupt(raw: dict) -> bool:
    """A v3 envelope whose ``entries`` is not a mapping.

    Files without an ``entries`` key are the legacy flat schema and stay
    loadable; only a present-but-wrong ``entries`` is corruption.
    """
    return "entries" in raw and not isinstance(raw["entries"], dict)


class MemoryStore:
    """On-demand memory: browse key+summary, fetch full data by key."""

    def __init__(self, data_root: Path) -> None:
        self._path = data_root / "memory.json"
        self._entries: dict[str, MemoryEntry] = {}
        self._index: dict[str, dict[str, int]] = {}
        self._index_dirty = True
        #: Guards the read-modify-write in ``_touch`` and the whole-file rewrite
        #: in ``_flush``. Both are reachable concurrently: ``memory_get`` and
        #: ``memory_list`` are in ``ToolExecutor.PARALLEL_SAFE``, so a turn that
        #: batches two ``memory_get`` calls runs them on two threads. Without
        #: this, two ``access_count += 1`` increments could collapse into one
        #: and two interleaved ``write_text`` calls could truncate the store.
        self._lock = threading.RLock()
        #: The state this store last agreed on with disk. ``_flush`` compares
        #: three copies — what we loaded (*base*), what we have now, and what is
        #: on disk — so a sibling's newer writes survive our flush and our own
        #: deletes are not resurrected by a sibling's stale snapshot. A
        #: process-local "deleted keys" set is not enough for that: the sibling
        #: never saw the delete, so only the base-vs-ours diff can tell it the
        #: key was unchanged rather than re-added.
        self._base: dict[str, MemoryEntry] = {}
        self._load()

    # ── persistence ────────────────────────────────────────────────────
    def _load(self) -> None:
        if not self._path.exists():
            self._base = {}
            return
        try:
            raw = json.loads(self._path.read_text())
        except (json.JSONDecodeError, OSError):
            log.debug("memory.json unreadable — starting fresh", exc_info=True)
            self._base = {}
            return
        if not isinstance(raw, dict):
            self._base = {}
            return
        if _entries_corrupt(raw):
            self._base = {}
            with file_lock(self._path):
                self._move_aside()
            return
        items = e if isinstance(e := raw.get("entries"), dict) else raw
        needs_migration = raw.get("version") != 3
        for key, data in items.items():
            if not isinstance(data, dict):
                data = {"value": str(data)}
            if "summary" not in data or "data" not in data:
                needs_migration = True
            self._entries[key] = MemoryEntry.from_dict(key, data)
        self._index_dirty = True
        self._base = {k: copy.copy(e) for k, e in self._entries.items()}
        if needs_migration and self._entries:
            self._flush()

    def _disk_entries(self) -> dict[str, MemoryEntry] | None:
        """Current entries on disk, or None when the file cannot be read.

        None means "unknown", which is deliberately different from ``{}``
        ("empty"): a transient read error must not be treated as "every sibling
        deleted everything" and have us write that conclusion to disk.
        """
        try:
            raw = json.loads(self._path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict) or _entries_corrupt(raw):
            return None
        items = e if isinstance(e := raw.get("entries"), dict) else raw
        out: dict[str, MemoryEntry] = {}
        for key, data in items.items():
            if not isinstance(data, dict):
                data = {"value": str(data)}
            out[key] = MemoryEntry.from_dict(key, data)
        return out

    def _move_aside(self) -> None:
        """Rename an unreadable memory file to ``<stem>.corrupt-<time><suffix>``.

        The caller holds ``file_lock(self._path)``. Any later write then lands
        on an empty path instead of replacing the only copy of those bytes.
        """
        if not self._path.exists():
            return
        backup = self._path.with_name(
            f"{self._path.stem}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}{self._path.suffix}"
        )
        try:
            os.replace(self._path, backup)
            log.warning("memory file unreadable; moved aside to %s", backup)
        except OSError:
            log.warning("memory file unreadable and could not be backed up", exc_info=True)

    def _flush(self, *, replace: bool = False) -> None:
        """Persist ``self._entries``, merged with whatever other terminals wrote.

        Flushing a snapshot wholesale is what lost 58 of 200 keys across 8
        processes: each process wrote the state it had loaded at startup,
        discarding every key a sibling had added since.

        The merge is three-way, using ``self._base`` as the common ancestor:

        * a key absent locally but present in base was **deleted here** — drop it;
        * a key that differs from base was **changed here** — ours wins;
        * everything else is **untouched here** — disk wins, so a sibling's
          writes survive and its view of a key we deleted stays deleted.

        ``replace`` is for :meth:`clear`: adopt nothing, so every key including
        siblings' newer ones is wiped.
        """
        with self._lock:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with file_lock(self._path):
                    if replace:
                        merged = dict(self._entries)
                    else:
                        disk = self._disk_entries()
                        if disk is None:
                            # Unknown disk state: writing a merge would invent
                            # deletions we never made. Keep the unreadable file
                            # aside so the write below cannot destroy it.
                            self._move_aside()
                            merged = dict(self._entries)
                        else:
                            merged = dict(disk)
                            for key in self._base:
                                if key not in self._entries:
                                    merged.pop(key, None)
                            for key, entry in self._entries.items():
                                previous = self._base.get(key)
                                if previous is not None and previous == entry:
                                    continue
                                theirs = disk.get(key)
                                if (
                                    previous is not None
                                    and theirs is not None
                                    and _content_equal(previous, entry)
                                ):
                                    # Only usage metadata changed here (a read or a
                                    # pin): adopt the disk content so a sibling's
                                    # newer write is not reverted. Updated in place:
                                    # a concurrent reader may hold this object and
                                    # bump its counter after this flush.
                                    for f in _CONTENT_FIELDS:
                                        setattr(entry, f, copy.copy(getattr(theirs, f)))
                                    entry.access_count = theirs.access_count + max(
                                        0, entry.access_count - previous.access_count
                                    )
                                merged[key] = entry
                    payload = {
                        "version": 3,
                        "entries": {k: e.to_dict() for k, e in merged.items()},
                    }
                    # Write-then-rename: a crash or a concurrent reader must
                    # never observe a half-written memory.json. ``write_text``
                    # truncates first, so a failure mid-write used to destroy
                    # the store.
                    atomic_write_text(self._path, json.dumps(payload, indent=2))
                    self._entries = merged
                    self._base = {k: copy.copy(e) for k, e in merged.items()}
                    self._index_dirty = True
            except (OSError, LockTimeout):
                log.debug("Failed to persist memory store", exc_info=True)

    # ── ranking ────────────────────────────────────────────────────────
    def _rebuild_index(self) -> None:
        index: dict[str, dict[str, int]] = {}
        for key, entry in self._entries.items():
            counts = Counter(_content_tokens(entry.search_text()))
            for tok, tf in counts.items():
                index.setdefault(tok, {})[key] = tf
        self._index = index
        self._index_dirty = False

    def _ensure_index(self) -> None:
        if self._index_dirty:
            self._rebuild_index()

    def _relevance_scores(self, query: str) -> dict[str, float]:
        """TF-IDF relevance of every entry to *query* (only scores > 0)."""
        if not self._entries:
            return {}
        self._ensure_index()
        q_tokens = _content_tokens(query)
        if not q_tokens:
            return {}
        n_docs = len(self._entries)
        scores: dict[str, float] = {}
        for tok, qtf in Counter(q_tokens).items():
            postings = self._index.get(tok)
            if not postings:
                continue
            idf = math.log((n_docs + 1) / (len(postings) + 0.5)) + 1.0
            qw = (1.0 + math.log(qtf)) * idf
            for key, tf in postings.items():
                scores[key] = scores.get(key, 0.0) + qw * (1.0 + math.log(tf)) * idf
        return scores

    def _salience(self, entry: MemoryEntry, now: datetime | None = None) -> float:
        """Time-/usage-aware base importance independent of any query."""
        now = now or datetime.now(timezone.utc)
        kind_w = _KIND_WEIGHT.get(entry.kind, _KIND_WEIGHT[_DEFAULT_KIND])
        recency = math.pow(0.5, entry.age_days(now) / _RECENCY_HALFLIFE_DAYS)
        freq = _FREQ_WEIGHT * math.log1p(entry.access_count)
        score = kind_w * (0.55 + 0.45 * recency) * (0.5 + 0.5 * entry.confidence) + freq
        if entry.pinned:
            score += _PIN_BOOST
        return score

    def _touch(self, entries: Iterable[MemoryEntry]) -> None:
        with self._lock:
            touched = False
            for e in entries:
                e.access_count += 1
                e.ts_accessed = _now_iso()
                touched = True
            if touched:
                self._flush()

    # ── writes ─────────────────────────────────────────────────────────
    def set(
        self,
        key: str,
        data: str,
        *,
        summary: str | None = None,
        kind: str | None = None,
        tags: Iterable[str] | None = None,
        confidence: float | None = None,
        source: str | None = None,
        pinned: bool | None = None,
    ) -> str:
        """Create or update an entry. Unspecified fields preserve prior values.

        On update with new *data* but no *summary*, the previous summary is
        kept only if the data is unchanged; otherwise it is re-derived so the
        summary never describes stale content.
        """
        with self._lock:
            return self._set_locked(key, data, summary, kind, tags, confidence, source, pinned)

    def _set_locked(self, key, data, summary, kind, tags, confidence, source, pinned) -> str:
        existing = self._entries.get(key)
        norm_kind = (kind or (existing.kind if existing else _DEFAULT_KIND)).lower()
        if norm_kind not in _VALID_KINDS:
            norm_kind = _DEFAULT_KIND
        if summary is None and existing is not None and existing.data == data:
            summary = existing.summary
        entry = MemoryEntry(
            key=key,
            summary=_clean_summary(summary, data),
            data=data,
            kind=norm_kind,
            tags=list(tags) if tags is not None else (existing.tags if existing else []),
            confidence=(confidence if confidence is not None else (existing.confidence if existing else 0.9)),
            source=source or (existing.source if existing else "agent"),
            pinned=pinned if pinned is not None else (existing.pinned if existing else False),
            ts_created=existing.ts_created if existing else _now_iso(),
            ts_accessed=_now_iso(),
            access_count=existing.access_count if existing else 0,
        )
        self._entries[key] = entry
        self._index_dirty = True
        self._flush()
        verb = "updated" if existing else "saved"
        return f"Memory {verb} [{entry.kind}] {key}: {entry.summary}  ({len(data):,} chars)"

    def delete(self, key: str) -> str:
        with self._lock:
            if key not in self._entries:
                return f"Memory key {key!r} not found."
            del self._entries[key]
            self._index_dirty = True
            self._flush()
        return f"Memory key {key!r} deleted."

    def pin(self, key: str, pinned: bool = True) -> str:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return f"Memory key {key!r} not found."
            entry.pinned = pinned
            self._flush()
        return f"Memory key {key!r} {'pinned (listed first)' if pinned else 'unpinned'}."

    def clear(self) -> str:
        """Delete every memory, in memory and on disk.

        The previous file is first copied to ``memory.backup-<UTC ts>.json``
        next to it, so an accidental clear is recoverable.
        """
        count = len(self._entries)
        if count == 0 and not self._path.exists():
            return "Memory is already empty."
        backup = None
        if self._path.exists():
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = self._path.with_name(f"memory.backup-{ts}.json")
            try:
                backup.write_bytes(self._path.read_bytes())
            except OSError:
                log.debug("memory backup before clear failed", exc_info=True)
                backup = None
        self._entries.clear()
        self._index_dirty = True
        # A merging flush would re-adopt everything still on disk, including
        # keys siblings wrote since we loaded.
        self._flush(replace=True)
        note = f" Backup: {backup}" if backup else ""
        return f"Memory cleared — {count} entr{'y' if count == 1 else 'ies'} deleted.{note}"

    # ── reads ──────────────────────────────────────────────────────────
    def get(self, key: str, *, record_access: bool = True) -> str:
        """Full record for *key*: summary, metadata, and complete data."""
        entry = self._entries.get(key)
        if entry is None:
            hits = self.rank(key, limit=3)
            if hits:
                sugg = ", ".join(e.key for e in hits)
                return f"Memory key {key!r} not found. Did you mean: {sugg}?"
            return f"Memory key {key!r} not found."
        if record_access:
            self._touch([entry])
        meta = [entry.kind, f"conf={entry.confidence:.2f}"]
        if entry.pinned:
            meta.append("pinned")
        if entry.tags:
            meta.append("tags=" + ",".join(entry.tags))
        meta.append(f"created {entry.ts_created[:10]}")
        meta.append(f"used {entry.access_count}x")
        return f"## {key}\nsummary: {entry.summary}\nmeta: {' | '.join(meta)}\n\n{entry.data}"

    def get_many(self, keys: Iterable[str]) -> str:
        return "\n\n---\n\n".join(self.get(k) for k in keys)

    def rank(
        self,
        query: str | None = None,
        *,
        kind: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
    ) -> list[MemoryEntry]:
        """Filtered entries ordered by salience, or by relevance+salience when
        *query* is given (non-matching entries are dropped in that case)."""
        entries = self._filtered(kind=kind, tag=tag)
        now = datetime.now(timezone.utc)
        scored: list[tuple[Any, MemoryEntry]]
        if query:
            rel = self._relevance_scores(query)
            if not rel:
                return []
            max_rel = max(rel.values()) or 1.0
            scored = [
                (0.7 * rel[e.key] / max_rel + 0.3 * min(1.0, self._salience(e, now)), e)
                for e in entries
                if e.key in rel
            ]
        else:
            # Pinned entries always lead the unqueried index, regardless of score.
            scored = [((1 if e.pinned else 0, self._salience(e, now)), e) for e in entries]
        scored.sort(key=lambda x: x[0], reverse=True)
        out = [e for _, e in scored]
        return out[:limit] if limit else out

    def index(
        self,
        query: str | None = None,
        *,
        kind: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
    ) -> str:
        """``key — summary`` lines for browsing. Never includes data."""
        total = len(self._entries)
        hits = self.rank(query, kind=kind, tag=tag, limit=limit)
        scope = []
        if query:
            scope.append(f"query {query!r}")
        if kind:
            scope.append(f"kind={kind}")
        if tag:
            scope.append(f"tag={tag}")
        scope_s = f" matching {', '.join(scope)}" if scope else ""
        if not hits:
            return f"No memories{scope_s} ({total} stored)." if total else "Memory is empty."
        lines = [f"Memory index — {len(hits)} of {total}{scope_s}. Fetch full data with memory_get."]
        for e in hits:
            pin = "📌 " if e.pinned else ""
            tag_s = f"  #{','.join(e.tags)}" if e.tags else ""
            lines.append(f"- {pin}[{e.kind}] {e.key} — {e.summary}{tag_s}")
        return "\n".join(lines)

    # Back-compat aliases for callers that predate the index/get split.
    def list_all(self, *, kind: str | None = None, tag: str | None = None) -> str:
        return self.index(kind=kind, tag=tag)

    def search(self, query: str, *, limit: int = 8) -> str:
        return self.index(query, limit=limit)

    def _filtered(self, *, kind: str | None = None, tag: str | None = None) -> list[MemoryEntry]:
        out = list(self._entries.values())
        if kind:
            k = kind.lower()
            out = [e for e in out if e.kind == k]
        if tag:
            t = tag.lower()
            out = [e for e in out if any(t == x.lower() for x in e.tags)]
        return out

    # ── maintenance ────────────────────────────────────────────────────
    def consolidate(self, *, similarity: float = 0.85) -> int:
        """Merge near-duplicate entries (Jaccard over content tokens).

        Keeps the higher-confidence / more-accessed entry, unions tags, and
        sums access counts. Returns the number of entries removed.
        """
        keys = list(self._entries)
        token_sets = {k: set(_content_tokens(self._entries[k].data + " " + self._entries[k].summary)) for k in keys}
        dropped: set[str] = set()
        for i, ka in enumerate(keys):
            if ka in dropped:
                continue
            for kb in keys[i + 1 :]:
                if kb in dropped:
                    continue
                sa, sb = token_sets[ka], token_sets[kb]
                if not sa or not sb or len(sa & sb) / len(sa | sb) < similarity:
                    continue
                ea, eb = self._entries[ka], self._entries[kb]
                keep, drop = (
                    (ea, eb) if (ea.confidence, ea.access_count) >= (eb.confidence, eb.access_count) else (eb, ea)
                )
                keep.tags = list(dict.fromkeys([*keep.tags, *drop.tags]))
                keep.access_count += drop.access_count
                keep.pinned = keep.pinned or drop.pinned
                dropped.add(drop.key)
                if drop.key == ka:
                    break
        for k in dropped:
            self._entries.pop(k, None)
        if dropped:
            self._index_dirty = True
            self._flush()
        return len(dropped)

    def capture(
        self,
        data: str,
        *,
        summary: str | None = None,
        kind: str = "summary",
        tags: Iterable[str] | None = None,
        source: str = "consolidation",
        confidence: float = 0.7,
        key: str | None = None,
    ) -> str:
        """Store an automatically generated memory (e.g. a compaction summary).

        Auto-generates a stable content-hash key when none is given so repeated
        captures of the same insight dedupe naturally.
        """
        if key is None:
            import hashlib

            digest = hashlib.sha1(data.strip().lower().encode()).hexdigest()[:8]
            key = f"{kind}:{digest}"
        return self.set(key, data, summary=summary, kind=kind, tags=tags, confidence=confidence, source=source)

    def __len__(self) -> int:
        return len(self._entries)

    def entry(self, key: str) -> MemoryEntry | None:
        return self._entries.get(key)


class MemoryHub:
    """Two memory tiers behind the interface tools and ``/memory`` already use.

    Knowledge splits into two kinds, and conflating them is why a shared store
    is wrong: "this repo's auth uses signed cookies" is only true inside one
    project, while "the user prefers terse answers" or "docker on this machine
    needs --platform=linux/amd64" is true everywhere.  A single store puts the
    second kind in whichever project happened to be open, and a project's
    private notes into every other project.

    So writes carry a scope:

    ``project`` (default)
        ``<project>/.ryu/memory.json`` — the bulk of what an agent learns.
    ``global``
        ``~/.ryu/memory.json`` — cross-cutting facts worth carrying between
        projects.

    Reads search *both*, project first.  Without that, a global preference is
    invisible from every project except the one that created it, which defeats
    the point of having a global tier at all.

    The interface deliberately mirrors :class:`MemoryStore` (``set``, ``get``,
    ``index``, ``delete``, ``pin`` …) so ``ToolExecutor`` and ``/memory`` call
    it unchanged.  Only ``set``/``capture`` gain a ``scope`` argument.

    Keys are not namespaced: a global entry and a project entry may share a
    key, and the project one shadows the global on read so a project can
    override a general preference without editing the global store.
    """

    #: Scope names accepted on writes. ``None`` means the default.
    SCOPES = ("project", "global")

    def __init__(self, project: MemoryStore, global_store: MemoryStore | None = None) -> None:
        self.project = project
        self.global_store = global_store

    # ── routing ────────────────────────────────────────────────────────
    def _store_for(self, scope: str | None) -> MemoryStore:
        """Pick the store for a write, refusing a global write with no global tier."""
        name = (scope or "project").strip().lower()
        if name not in self.SCOPES:
            raise ValueError(f"unknown memory scope {scope!r}; use 'project' or 'global'")
        if name == "global":
            if self.global_store is None:
                raise ValueError("no global memory store is configured")
            return self.global_store
        return self.project

    def _all(self) -> list[MemoryStore]:
        stores = [self.project]
        if self.global_store is not None:
            stores.append(self.global_store)
        return stores

    def where(self, key: str) -> str:
        """Which tier holds *key* (``project``, ``global``, or ``""``)."""
        if self.project.entry(key) is not None:
            return "project"
        if self.global_store is not None and self.global_store.entry(key) is not None:
            return "global"
        return ""

    # ── writes ─────────────────────────────────────────────────────────
    def set(self, key: str, data: str, *, scope: str | None = None, **kwargs: Any) -> str:
        store = self._store_for(scope)
        message = store.set(key, data, **kwargs)
        if store is self.global_store:
            return message + "  [global — visible from every project]"
        return message

    def capture(self, data: str, *, scope: str | None = None, **kwargs: Any) -> str:
        return self._store_for(scope).capture(data, **kwargs)

    def delete(self, key: str, *, scope: str | None = None) -> str:
        """Delete from the tier that holds *key*, or from *scope* when given."""
        if scope is not None:
            return self._store_for(scope).delete(key)
        tier = self.where(key)
        if not tier:
            return f"Memory key {key!r} not found."
        store = self.global_store if tier == "global" else self.project
        assert store is not None
        return store.delete(key)

    def pin(self, key: str, pinned: bool = True, *, scope: str | None = None) -> str:
        if scope is not None:
            return self._store_for(scope).pin(key, pinned=pinned)
        tier = self.where(key)
        if not tier:
            return f"Memory key {key!r} not found."
        store = self.global_store if tier == "global" else self.project
        assert store is not None
        return store.pin(key, pinned=pinned)

    def clear(self, *, scope: str | None = None) -> str:
        """Clear one tier. Defaults to the project tier only.

        Never clears both silently: wiping cross-project knowledge because
        somebody typed ``/memory clear`` in one project would be a surprise
        with no undo across projects.
        """
        if scope is None:
            return self.project.clear() + "  [project scope only — /memory clear global]"
        return self._store_for(scope).clear()

    def consolidate(self, *, scope: str | None = None, similarity: float = 0.85) -> int:
        if scope is not None:
            return self._store_for(scope).consolidate(similarity=similarity)
        removed = self.project.consolidate(similarity=similarity)
        if self.global_store is not None:
            removed += self.global_store.consolidate(similarity=similarity)
        return removed

    # ── reads (project first, then global) ─────────────────────────────
    def entry(self, key: str) -> MemoryEntry | None:
        local = self.project.entry(key)
        if local is not None:
            return local
        return self.global_store.entry(key) if self.global_store is not None else None

    def get(self, key: str, *, record_access: bool = True) -> str:
        local = self.project.entry(key)
        if local is not None:
            return self.project.get(key, record_access=record_access)
        if self.global_store is not None and self.global_store.entry(key) is not None:
            return self.global_store.get(key, record_access=record_access) + "\n\n(global memory — from ~/.ryu)"
        if self.global_store is not None:
            return self.project.get(key, record_access=record_access)
        return self.project.get(key, record_access=record_access)

    def get_many(self, keys: Iterable[str]) -> str:
        return "\n\n---\n\n".join(self.get(k) for k in keys)

    def rank(self, query: str | None = None, *, kind: str | None = None, tag: str | None = None,
             limit: int | None = None) -> list[MemoryEntry]:
        """Merged ranking, project entries shadowing same-key global ones.

        Ranking each store separately and concatenating would compare scores
        that mean different things (salience is relative to each store's size
        and history), so the shadowing is resolved first and the merged set is
        then scored by the project store's ranker.
        """
        local = {e.key: e for e in self.project.rank(query, kind=kind, tag=tag, limit=None)}
        if self.global_store is not None:
            for e in self.global_store.rank(query, kind=kind, tag=tag, limit=None):
                local.setdefault(e.key, e)
        if not query:
            now = datetime.now(timezone.utc)
            ordered = sorted(
                local.values(),
                key=lambda e: ((1 if e.pinned else 0), self.project._salience(e, now)),
                reverse=True,
            )
        else:
            ordered = sorted(local.values(), key=lambda e: e.key)
        return ordered[:limit] if limit else ordered

    def index(self, query: str | None = None, *, kind: str | None = None, tag: str | None = None,
              limit: int | None = None) -> str:
        hits = self.rank(query, kind=kind, tag=tag, limit=limit)
        local_total = len(self.project)
        global_total = len(self.global_store) if self.global_store is not None else 0
        if not hits:
            if not local_total and not global_total:
                return "Memory is empty."
            return f"No memories matching that ({local_total} project, {global_total} global)."
        scope = []
        if query:
            scope.append(f"query {query!r}")
        if kind:
            scope.append(f"kind={kind}")
        if tag:
            scope.append(f"tag={tag}")
        scope_s = f" matching {', '.join(scope)}" if scope else ""
        lines = [
            f"Memory index — {len(hits)}{scope_s} "
            f"({local_total} project, {global_total} global). Fetch full data with memory_get."
        ]
        for e in hits:
            pin = "📌 " if e.pinned else ""
            tag_s = f"  #{','.join(e.tags)}" if e.tags else ""
            tier = ""
            if self.global_store is not None and self.project.entry(e.key) is None:
                tier = "  ⟨global⟩"
            lines.append(f"- {pin}[{e.kind}] {e.key} — {e.summary}{tag_s}{tier}")
        return "\n".join(lines)

    def list_all(self, *, kind: str | None = None, tag: str | None = None) -> str:
        return self.index(kind=kind, tag=tag)

    def search(self, query: str, *, limit: int = 8) -> str:
        return self.index(query, limit=limit)

    def __len__(self) -> int:
        return len(self.project) + (len(self.global_store) if self.global_store is not None else 0)
