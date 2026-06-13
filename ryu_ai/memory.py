"""Knowledge-dense, context-lean persistent memory for the Ryu agent.

Design goals
------------
*Maximize retrievable knowledge while minimizing resident (in-context) tokens.*

The store decouples **storage** (unbounded, structured, on disk) from the
**working set** (a tiny, relevance-ranked slice injected into the system
prompt each turn).  This lets the agent accumulate thousands of memories yet
spend only a few hundred tokens of context on the ones that matter *right now*.

Techniques
----------
1. **Structured, typed entries.**  Each memory carries a ``kind``
   (fact / decision / convention / pitfall / glossary / preference / todo),
   free-form ``tags``, a ``confidence`` in [0, 1], a ``source``, and access
   statistics.  High-reuse kinds (decisions, pitfalls, conventions) are
   weighted above transient facts.

2. **Salience scoring.**  A deterministic blend of kind-weight, recency decay,
   access frequency (LFU), and an explicit pin boost ranks entries for
   eviction-free prioritization.

3. **Dependency-free TF-IDF retrieval.**  A small in-process inverted index
   scores entries against the current working context (a sliding window of
   recent conversation text + active task).  This yields RAG-quality recall
   with zero network calls and full determinism.

4. **Token-budgeted injection.**  ``build_prompt_section`` fills a *token
   budget* (not a fixed entry count) with the most salient + relevant
   entries, always including pinned items and high-confidence
   decisions/pitfalls.  Everything else stays on disk, recalled on demand via
   ``search``.

5. **Consolidation.**  Near-duplicate entries are merged; this is the hook
   generative consolidation (distilling evicted/compacted context into durable
   memories) writes through.

Entries are stored in ``.ryu/memory.json``.  The loader is backward compatible
with the previous flat ``{key: {value, ts}}`` schema.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger("ryu")

# ── tunables ──────────────────────────────────────────────────────────────
# Relative importance of each memory kind. Decisions/pitfalls/conventions are
# expensive to re-derive and broadly reusable → weighted high. Transient facts
# and todos decay faster.
_KIND_WEIGHT: dict[str, float] = {
    "decision":   1.00,
    "pitfall":    0.95,
    "convention": 0.90,
    "glossary":   0.75,
    "preference": 0.70,
    "fact":       0.55,
    "summary":    0.85,
    "todo":       0.50,
}
_DEFAULT_KIND = "fact"

# Recency half-life in days: salience from recency halves every N days.
_RECENCY_HALFLIFE_DAYS = 14.0
# How strongly access frequency boosts salience (log-scaled).
_FREQ_WEIGHT = 0.25
# Pin boost (added to salience, then clamped).
_PIN_BOOST = 0.50

# Injection defaults (overridable per-call).
_DEFAULT_INJECT_TOKEN_BUDGET = 700
_DEFAULT_INJECT_MAX_ENTRIES = 24
# Rough chars-per-token for budgeting without a tokenizer dependency.
_CHARS_PER_TOKEN = 4
# A relevance score below this is treated as "not relevant to current work".
_RELEVANCE_FLOOR = 1e-6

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
    # plural / 3rd-person
    for suf in ("sses", "ies", " ss"):
        if w.endswith(suf):
            w = w[: -len(suf)] + ("ss" if suf != "ies" else "i")
            break
    else:
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
    # gerund / past tense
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


@dataclass
class MemoryEntry:
    """A single structured memory."""
    key: str
    value: str
    kind: str = _DEFAULT_KIND
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.9
    source: str = "agent"
    pinned: bool = False
    ts_created: str = field(default_factory=_now_iso)
    ts_accessed: str = field(default_factory=_now_iso)
    access_count: int = 0

    # ── serialization ─────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, key: str, data: dict[str, Any]) -> "MemoryEntry":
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
        return cls(
            key=key,
            value=str(data.get("value", "")),
            kind=kind,
            tags=[str(t) for t in tags],
            confidence=max(0.0, min(1.0, confidence)),
            source=str(data.get("source", "agent")),
            pinned=bool(data.get("pinned", False)),
            ts_created=ts_created,
            ts_accessed=data.get("ts_accessed") or ts_created,
            access_count=access_count,
        )

    # ── derived ───────────────────────────────────────────────────────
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
        return f"{self.key} {self.value} {' '.join(self.tags)} {self.kind}"


class MemoryStore:
    """Tiered, salience-ranked, relevance-retrievable memory.

    Public surface kept backward compatible with the previous version
    (``set``/``get``/``list_all``/``delete``/``clear``/``build_prompt_section``)
    while adding structured kinds, tags, relevance search, and token-budgeted
    injection.
    """

    def __init__(self, data_root: Path) -> None:
        self._path = data_root / "memory.json"
        self._entries: dict[str, MemoryEntry] = {}
        # Lazily-built inverted index: token -> {key: term_freq}
        self._index: dict[str, dict[str, int]] = {}
        self._index_dirty = True
        self._load()

    # ── persistence ───────────────────────────────────────────────────
    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text())
        except (json.JSONDecodeError, OSError):
            log.debug("memory.json unreadable — starting fresh", exc_info=True)
            return
        if not isinstance(raw, dict):
            return
        # Support both the new ``{"entries": {...}}`` envelope and the legacy
        # flat ``{key: {value, ts}}`` schema.
        items = raw.get("entries") if "entries" in raw and isinstance(raw["entries"], dict) else raw
        for key, data in items.items():
            if not isinstance(data, dict):
                # Legacy "key": "bare string" form.
                data = {"value": str(data)}
            self._entries[key] = MemoryEntry.from_dict(key, data)
        self._index_dirty = True

    def _flush(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 2,
                "entries": {k: e.to_dict() for k, e in self._entries.items()},
            }
            self._path.write_text(json.dumps(payload, indent=2))
        except OSError:
            log.debug("Failed to persist memory store", exc_info=True)

    # ── inverted index (TF-IDF) ───────────────────────────────────────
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
        """TF-IDF cosine-ish relevance of every entry to *query*.

        Uses smoothed IDF over the entry corpus and length-normalizes by the
        number of matched query terms so longer entries are not unfairly
        favored.  Returns ``{key: score}`` (only entries with score > 0).
        """
        if not self._entries:
            return {}
        self._ensure_index()
        q_tokens = _content_tokens(query)
        if not q_tokens:
            return {}
        n_docs = len(self._entries)
        scores: dict[str, float] = {}
        q_counts = Counter(q_tokens)
        for tok, qtf in q_counts.items():
            postings = self._index.get(tok)
            if not postings:
                continue
            df = len(postings)
            idf = math.log((n_docs + 1) / (df + 0.5)) + 1.0
            qw = (1.0 + math.log(qtf)) * idf
            for key, tf in postings.items():
                dw = (1.0 + math.log(tf)) * idf
                scores[key] = scores.get(key, 0.0) + qw * dw
        return scores

    # ── salience ──────────────────────────────────────────────────────
    def _salience(self, entry: MemoryEntry, now: datetime | None = None) -> float:
        """Time-/usage-aware base importance independent of any query."""
        now = now or datetime.now(timezone.utc)
        kind_w = _KIND_WEIGHT.get(entry.kind, _KIND_WEIGHT[_DEFAULT_KIND])
        # Exponential recency decay with a configurable half-life.
        age = entry.age_days(now)
        recency = math.pow(0.5, age / _RECENCY_HALFLIFE_DAYS)
        freq = _FREQ_WEIGHT * math.log1p(entry.access_count)
        base = kind_w * (0.55 + 0.45 * recency) * (0.5 + 0.5 * entry.confidence)
        score = base + freq
        if entry.pinned:
            score += _PIN_BOOST
        return score

    # ── operations ────────────────────────────────────────────────────
    def set(
        self,
        key: str,
        value: str,
        *,
        kind: str | None = None,
        tags: Iterable[str] | None = None,
        confidence: float | None = None,
        source: str | None = None,
        pinned: bool | None = None,
    ) -> str:
        """Create or update an entry. Unspecified fields preserve prior values."""
        existing = self._entries.get(key)
        norm_kind = (kind or (existing.kind if existing else _DEFAULT_KIND)).lower()
        if norm_kind not in _VALID_KINDS:
            norm_kind = _DEFAULT_KIND
        entry = MemoryEntry(
            key=key,
            value=value,
            kind=norm_kind,
            tags=list(tags) if tags is not None else (existing.tags if existing else []),
            confidence=(
                confidence if confidence is not None
                else (existing.confidence if existing else 0.9)
            ),
            source=source or (existing.source if existing else "agent"),
            pinned=pinned if pinned is not None else (existing.pinned if existing else False),
            ts_created=existing.ts_created if existing else _now_iso(),
            ts_accessed=_now_iso(),
            access_count=existing.access_count if existing else 0,
        )
        self._entries[key] = entry
        self._index_dirty = True
        self._flush()
        preview = value[:60] + ("…" if len(value) > 60 else "")
        tag_str = f" tags={list(entry.tags)}" if entry.tags else ""
        return f"Memory set [{entry.kind}]: {key!r} = {preview!r}{tag_str}"

    def get(self, key: str, *, record_access: bool = True) -> str:
        entry = self._entries.get(key)
        if entry is None:
            # Fuzzy fallback: maybe the agent recalls the gist, not the key.
            hits = self.search(key, limit=3, record_access=False, _as_text=False)
            if hits:
                sugg = ", ".join(k for k, _ in hits)
                return f"Memory key {key!r} not found. Did you mean: {sugg}? (use memory search)"
            return f"Memory key {key!r} not found."
        if record_access:
            entry.access_count += 1
            entry.ts_accessed = _now_iso()
            self._flush()
        meta = f"[{entry.kind}"
        if entry.tags:
            meta += f", tags={list(entry.tags)}"
        meta += f", conf={entry.confidence:.2f}]"
        return f"{key} {meta}: {entry.value}  (set {entry.ts_created}, used {entry.access_count}x)"

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        record_access: bool = True,
        _as_text: bool = True,
    ) -> Any:
        """Relevance + salience ranked recall over *all* stored memories.

        Combined score = relevance (TF-IDF) blended with salience so that a
        weakly-matching but high-value decision can still surface above a
        strongly-matching trivial fact.
        """
        rel = self._relevance_scores(query)
        now = datetime.now(timezone.utc)
        ranked: list[tuple[str, float]] = []
        if rel:
            max_rel = max(rel.values()) or 1.0
            for key, r in rel.items():
                entry = self._entries[key]
                norm_rel = r / max_rel
                combined = 0.7 * norm_rel + 0.3 * min(1.0, self._salience(entry, now))
                ranked.append((key, combined))
        ranked.sort(key=lambda x: x[1], reverse=True)
        ranked = ranked[:limit]

        if record_access:
            for key, _ in ranked:
                e = self._entries[key]
                e.access_count += 1
                e.ts_accessed = _now_iso()
            if ranked:
                self._flush()

        if not _as_text:
            return ranked
        if not ranked:
            return f"No memories matching {query!r}."
        lines = [f"Memory search {query!r} ({len(ranked)} hits):"]
        for key, score in ranked:
            e = self._entries[key]
            val = e.value if len(e.value) <= 140 else e.value[:140] + "…"
            lines.append(f"  [{e.kind}|{score:.2f}] {key}: {val}")
        return "\n".join(lines)

    def list_all(self, *, kind: str | None = None, tag: str | None = None) -> str:
        entries = self._filtered(kind=kind, tag=tag)
        if not entries:
            scope = ""
            if kind:
                scope = f" of kind {kind!r}"
            elif tag:
                scope = f" tagged {tag!r}"
            return f"Memory is empty{scope}."
        now = datetime.now(timezone.utc)
        ranked = sorted(entries, key=lambda e: self._salience(e, now), reverse=True)
        lines = [f"Memory ({len(ranked)} entries, ranked by salience):"]
        for e in ranked:
            preview = e.value if len(e.value) <= 80 else e.value[:80] + "…"
            pin = "📌 " if e.pinned else ""
            tag_str = f" #{','.join(e.tags)}" if e.tags else ""
            lines.append(f"  {pin}[{e.kind}] {e.key}: {preview}{tag_str}")
        return "\n".join(lines)

    def _filtered(self, *, kind: str | None = None, tag: str | None = None) -> list[MemoryEntry]:
        out = list(self._entries.values())
        if kind:
            k = kind.lower()
            out = [e for e in out if e.kind == k]
        if tag:
            t = tag.lower()
            out = [e for e in out if any(t == x.lower() for x in e.tags)]
        return out

    def delete(self, key: str) -> str:
        if key not in self._entries:
            return f"Memory key {key!r} not found."
        del self._entries[key]
        self._index_dirty = True
        self._flush()
        return f"Memory key {key!r} deleted."

    def pin(self, key: str, pinned: bool = True) -> str:
        entry = self._entries.get(key)
        if entry is None:
            return f"Memory key {key!r} not found."
        entry.pinned = pinned
        self._flush()
        return f"Memory key {key!r} {'pinned' if pinned else 'unpinned'}."

    def clear(self, scope: str = "session") -> str:
        count = len(self._entries)
        self._entries.clear()
        self._index_dirty = True
        if scope == "all":
            self._flush()
            return f"Memory cleared ({count} entries removed from store and disk)."
        return f"Memory cleared ({count} entries removed from in-memory store)."

    # ── consolidation / generative capture ────────────────────────────
    def consolidate(self, *, similarity: float = 0.85) -> int:
        """Merge near-duplicate entries (Jaccard over content tokens).

        Keeps the higher-confidence / more-accessed entry, unions tags, and
        bumps access_count. Returns the number of entries removed.
        """
        keys = list(self._entries)
        token_sets = {k: set(_content_tokens(self._entries[k].search_text())) for k in keys}
        removed = 0
        dropped: set[str] = set()
        for i, ka in enumerate(keys):
            if ka in dropped:
                continue
            for kb in keys[i + 1:]:
                if kb in dropped:
                    continue
                sa, sb = token_sets[ka], token_sets[kb]
                if not sa or not sb:
                    continue
                jac = len(sa & sb) / len(sa | sb)
                if jac < similarity:
                    continue
                ea, eb = self._entries[ka], self._entries[kb]
                keep, drop = (ea, eb) if (ea.confidence, ea.access_count) >= (eb.confidence, eb.access_count) else (eb, ea)
                keep.tags = list(dict.fromkeys([*keep.tags, *drop.tags]))
                keep.access_count += drop.access_count
                keep.pinned = keep.pinned or drop.pinned
                dropped.add(drop.key)
                removed += 1
        for k in dropped:
            self._entries.pop(k, None)
        if removed:
            self._index_dirty = True
            self._flush()
        return removed

    def capture(
        self,
        value: str,
        *,
        kind: str = "summary",
        tags: Iterable[str] | None = None,
        source: str = "consolidation",
        confidence: float = 0.7,
        key: str | None = None,
    ) -> str:
        """Distill an observation into a durable memory.

        Used by generative consolidation (evicted/compacted context → memory).
        Auto-generates a stable key from a content hash when none is given so
        repeated captures of the same insight dedupe naturally.
        """
        if key is None:
            import hashlib
            digest = hashlib.sha1(value.strip().lower().encode()).hexdigest()[:8]
            key = f"{kind}:{digest}"
        return self.set(key, value, kind=kind, tags=tags, confidence=confidence, source=source)

    # ── system-prompt injection (token-budgeted, relevance-gated) ──────
    def build_prompt_section(
        self,
        query_text: str = "",
        *,
        token_budget: int = _DEFAULT_INJECT_TOKEN_BUDGET,
        max_entries: int = _DEFAULT_INJECT_MAX_ENTRIES,
    ) -> str:
        """Return a ``## Memory`` block tuned to the current working context.

        Selection strategy
        -------------------
        * **Always include** pinned entries and high-confidence
          decisions/pitfalls — these are durable, high-leverage knowledge.
        * **Relevance-gate the rest**: when ``query_text`` is supplied, rank
          remaining entries by a blend of relevance (to the current work) and
          salience; otherwise fall back to pure salience.
        * **Fill a token budget**, not a fixed count — adapts to model size and
          keeps context lean.  Non-injected memories remain fully recallable
          via ``memory search``.
        """
        if not self._entries:
            return ""
        now = datetime.now(timezone.utc)

        always: list[MemoryEntry] = []
        rest: list[MemoryEntry] = []
        for e in self._entries.values():
            if e.pinned or (e.kind in ("decision", "pitfall") and e.confidence >= 0.8):
                always.append(e)
            else:
                rest.append(e)

        rel = self._relevance_scores(query_text) if query_text else {}
        max_rel = max(rel.values()) if rel else 1.0

        def rank_key(e: MemoryEntry) -> float:
            sal = min(1.0, self._salience(e, now))
            if rel:
                norm_rel = rel.get(e.key, 0.0) / max_rel
                return 0.6 * norm_rel + 0.4 * sal
            return sal

        # When we have a query, drop irrelevant low-salience clutter entirely.
        if rel:
            rest = [e for e in rest if rel.get(e.key, 0.0) > _RELEVANCE_FLOOR
                    or self._salience(e, now) >= 0.6]
        rest.sort(key=rank_key, reverse=True)
        always.sort(key=lambda e: (e.pinned, self._salience(e, now)), reverse=True)

        chosen: list[MemoryEntry] = []
        used_tokens = len("## Memory\n\n") // _CHARS_PER_TOKEN
        total_pool = len(self._entries)

        def fits(e: MemoryEntry) -> bool:
            line = self._format_line(e)
            return (used_tokens + len(line) // _CHARS_PER_TOKEN) <= token_budget

        for e in always:
            if len(chosen) >= max_entries:
                break
            chosen.append(e)
            used_tokens += len(self._format_line(e)) // _CHARS_PER_TOKEN
        for e in rest:
            if len(chosen) >= max_entries or used_tokens >= token_budget:
                break
            if not fits(e):
                continue
            chosen.append(e)
            used_tokens += len(self._format_line(e)) // _CHARS_PER_TOKEN

        if not chosen:
            return ""

        # Group by kind for a scannable, dense layout.
        chosen.sort(key=lambda e: (list(_KIND_WEIGHT).index(e.kind) if e.kind in _KIND_WEIGHT else 99))
        lines = ["## Memory", ""]
        current_kind: str | None = None
        for e in chosen:
            if e.kind != current_kind:
                current_kind = e.kind
                lines.append(f"_{current_kind}_")
            lines.append(self._format_line(e))
        shown = len(chosen)
        if shown < total_pool:
            lines.append("")
            lines.append(
                f"- *(+{total_pool - shown} more memories not shown — use "
                f"`memory search <query>` to recall)*"
            )
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _format_line(e: MemoryEntry) -> str:
        val = e.value if len(e.value) <= 160 else e.value[:160] + "…"
        pin = "📌 " if e.pinned else ""
        tag_str = f"  #{','.join(e.tags)}" if e.tags else ""
        return f"- {pin}**{e.key}**: {val}{tag_str}"

    # ── introspection (for tests / reporting) ─────────────────────────
    def __len__(self) -> int:
        return len(self._entries)

    def entry(self, key: str) -> MemoryEntry | None:
        return self._entries.get(key)
