"""Smart context management with priority-based eviction."""

from __future__ import annotations

import json
import logging
import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import Backend
from .config import Config

log = logging.getLogger("ryu")


@dataclass
class ConversationTurn:
    """Metadata for a single user→assistant exchange including tool loops."""
    turn_id: int
    start_idx: int
    end_idx: int
    token_cost: int
    category: str
    tool_names: list[str]
    summary: str
    file_paths: list[str] = field(default_factory=list)
    evicted: bool = False


@dataclass
class EffortBlock:
    """A named, bounded span of work whose file context is scoped to it.

    The metaphor: while an *effort* is open, every file the agent reads in
    service of it is *pinned* — protected from eviction so the agent always
    has what it needs to succeed.  When the effort is closed, those pins are
    released and the file-read turns that belong only to this effort are
    eagerly evicted — **unless** the context still depends on them (a later
    open effort needs the same file, or the read lives in the protected tail).

    Fields
    ------
    name:        human label for the effort (task id, feature name, …).
    start_msg_idx:
                 message index where the effort opened.  Used to bound which
                 turns "belong" to the effort at close time.
    pinned_files:
                 absolute paths the agent explicitly marked as required for
                 this effort.  These are protected while the effort is open.
    auto_track:  when True, any file read inside the effort's span is treated
                 as pinned without an explicit mark (the "something sweet"
                 default — zero bookkeeping for the agent).
    active:      False once the effort has been completed/closed.
    """
    name: str
    start_msg_idx: int
    pinned_files: set[str] = field(default_factory=set)
    auto_track: bool = True
    active: bool = True


class ContextManager:
    """Priority-based context eviction manager.

    Indexes conversation into logical *turns* (user instruction + all
    assistant/tool exchanges until the next user instruction). Each turn
    gets a priority score; the lowest-scoring turns are evicted first,
    replaced with compact placeholders that preserve conversation flow.
    """

    SOFT_THRESHOLD = 0.65
    HARD_THRESHOLD = 0.80
    PROTECTED_TAIL = 4

    # ── cache-aware auto-eviction ─────────────────────────────────────────
    # Auto-eviction rewrites the message list, which invalidates the provider
    # prompt cache from the first rewritten position onward. To make that
    # rewrite *worth it* we (a) only trigger near the hard ceiling rather than
    # at the soft threshold, and (b) when we do fire, free down to a lower
    # target in one shot so the cache is busted infrequently and freed tokens
    # are meaningful — instead of nibbling a few hundred tokens every turn
    # (the worst case: tiny savings, full cache invalidation, every turn).
    AUTO_EVICT_TRIGGER = 0.78   # fraction of available context to start at
    AUTO_EVICT_TARGET = 0.55    # free down to this fraction once triggered
    AUTO_EVICT_MIN_FREE = 8_000  # don't bother evicting for less than this

    def __init__(self, config: Config, backend: Backend):
        self.config = config
        self.backend = backend
        self.turns: list[ConversationTurn] = []
        # Cache for accurate backend token counts.  Keyed by a structural
        # hash of the message list (adler32 of the JSON bytes) so we only
        # hit the provider counting API when the conversation actually changes.
        # adler32 is ~10x faster than md5 and collision probability at our
        # message sizes is negligible.
        self._count_cache_sig: int | None = None
        self._count_cache_val: int | None = None

        # ── effort blocks ─────────────────────────────────────────────
        # A stack of in-flight efforts; closing pops the matching one. Kept
        # as a list (not dict) to preserve nesting order for span bounding.
        self._efforts: list[EffortBlock] = []
        # Set of absolute file paths pinned by *some* active effort. Recomputed
        # whenever efforts change so score_turn() stays O(1) per turn.
        self._pinned_files: set[str] = set()

    # ── effort block lifecycle ────────────────────────────────────────
    @staticmethod
    def _norm_path(path: str) -> str:
        try:
            return str(Path(path).expanduser().resolve())
        except Exception:
            return path

    def _recompute_pins(self) -> None:
        """Rebuild the flat pinned-file set from all active efforts (O(efforts))."""
        pins: set[str] = set()
        for e in self._efforts:
            if e.active:
                pins |= e.pinned_files
        self._pinned_files = pins

    def begin_effort(
        self,
        name: str,
        messages: list[dict[str, Any]] | None = None,
        files: list[str] | None = None,
        auto_track: bool = True,
    ) -> EffortBlock:
        """Open a new effort block.

        ``messages`` (if given) fixes the effort's start index at the current
        end of the conversation so close-time span bounding is precise.
        ``files`` pre-pins paths known up front; ``auto_track`` (default) also
        pins anything read while the effort is open.
        """
        start_idx = len(messages) if messages is not None else 0
        effort = EffortBlock(
            name=name,
            start_msg_idx=start_idx,
            pinned_files={self._norm_path(f) for f in (files or [])},
            auto_track=auto_track,
        )
        self._efforts.append(effort)
        self._recompute_pins()
        return effort

    def pin_files(self, names_or_paths: list[str], name: str | None = None) -> int:
        """Pin additional files to an effort (the named one, else the newest).

        Returns the number of newly-pinned paths. No-op if no effort is open.
        """
        effort = self._get_effort(name)
        if effort is None:
            return 0
        before = len(effort.pinned_files)
        effort.pinned_files |= {self._norm_path(f) for f in names_or_paths}
        self._recompute_pins()
        return len(effort.pinned_files) - before

    def _get_effort(self, name: str | None) -> EffortBlock | None:
        if name is None:
            # newest active effort (top of stack)
            for e in reversed(self._efforts):
                if e.active:
                    return e
            return None
        for e in reversed(self._efforts):
            if e.active and e.name == name:
                return e
        return None

    def active_efforts(self) -> list[EffortBlock]:
        return [e for e in self._efforts if e.active]

    def _absorb_reads_into_efforts(self, messages: list[dict[str, Any]]) -> None:
        """Auto-track: pin files read within each active, auto_track effort's span.

        Called from index_turns so the pin set always reflects reads that have
        happened since the effort opened. O(turns) and idempotent.
        """
        if not self._efforts:
            return
        changed = False
        for effort in self._efforts:
            if not (effort.active and effort.auto_track):
                continue
            for turn in self.turns:
                if turn.start_idx < effort.start_msg_idx:
                    continue
                for p in turn.file_paths:
                    if p not in effort.pinned_files:
                        effort.pinned_files.add(p)
                        changed = True
        if changed:
            self._recompute_pins()

    def complete_effort(
        self,
        messages: list[dict[str, Any]],
        name: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Close an effort and evict file context that is no longer needed.

        A file-read turn inside the closing effort's span is evicted only when
        **every** file it touched is now *releasable* — i.e. not pinned by any
        still-active effort and not in the protected tail. This guarantees we
        never drop context the ongoing conversation still depends on.

        Returns (messages, freed_tokens).
        """
        effort = self._get_effort(name)
        if effort is None:
            return messages, 0

        effort.active = False
        # Files this effort pinned that no *other* active effort still needs.
        still_needed: set[str] = set()
        for other in self._efforts:
            if other.active:
                still_needed |= other.pinned_files
        releasable = effort.pinned_files - still_needed
        self._recompute_pins()

        if not releasable:
            return messages, 0

        self.index_turns(messages)
        evict_ids: list[int] = []
        for turn in self.turns:
            if turn.evicted or turn.start_idx < effort.start_msg_idx:
                continue
            # protected tail / pinned turns are never evicted (score == 1.0)
            if self.score_turn(turn) >= 1.0:
                continue
            if turn.category != "file_read":
                continue
            if not turn.file_paths:
                continue
            # Evict only if ALL of this turn's files are releasable.
            if all(p in releasable for p in turn.file_paths):
                evict_ids.append(turn.turn_id)

        if not evict_ids:
            return messages, 0
        freed = sum(t.token_cost for t in self.turns if t.turn_id in evict_ids)
        log.info(
            "Effort '%s' closed — evicting %d scoped file-read turn(s), freeing ~%d tokens",
            effort.name, len(evict_ids), freed,
        )
        return self._do_evict(messages, evict_ids), freed

    @staticmethod
    def _messages_signature(messages: list[dict[str, Any]]) -> int:
        """Fast structural hash of the message list using adler32.

        adler32 is ~10x faster than md5/sha for this workload and has
        negligible collision probability at conversation sizes.  We hash
        the full JSON bytes so any append, edit, or eviction is detected.
        """
        return zlib.adler32(json.dumps(messages, separators=(",", ":")).encode())

    def count_tokens(self, messages: list[dict[str, Any]], system: str | None = None) -> int:
        """Best-available token count for the whole conversation.

        Prefers the backend's accurate provider-side counter (cached on an
        adler32 hash of the full message JSON to avoid repeated API latency);
        falls back to the character-based estimate when no accurate counter is
        available or the cached signature still matches.
        """
        sig = self._messages_signature(messages)
        if sig == self._count_cache_sig and self._count_cache_val is not None:
            return self._count_cache_val

        accurate = self.backend.count_tokens(messages, system=system)
        value = accurate if accurate is not None else self.backend.count_tokens_estimate(messages)

        self._count_cache_sig = sig
        self._count_cache_val = value
        return value

    # ── turn indexing ─────────────────────────────────────────────────
    def index_turns(self, messages: list[dict[str, Any]]) -> list[ConversationTurn]:
        self.turns = []
        if not messages:
            return self.turns

        turn_id = 0
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "")
            content = msg.get("content", [])

            if role == "user" and self._has_text(content):
                start = i
                j = i + 1
                while j < len(messages):
                    nxt = messages[j]
                    if nxt.get("role") == "user" and self._has_text(nxt.get("content", [])):
                        break
                    j += 1
                end = j

                turn_msgs = messages[start:end]
                token_cost = self.backend.count_tokens_estimate(turn_msgs)
                tool_names = self._extract_tool_names(turn_msgs)
                category = self._categorize(turn_msgs, tool_names)
                summary = self._make_summary(turn_msgs, tool_names)
                file_paths = self._extract_file_paths(turn_msgs)

                self.turns.append(ConversationTurn(
                    turn_id=turn_id,
                    start_idx=start,
                    end_idx=end,
                    token_cost=token_cost,
                    category=category,
                    tool_names=tool_names,
                    summary=summary,
                    file_paths=file_paths,
                ))
                turn_id += 1
                i = end
            else:
                i += 1

        # Auto-track reads into any open effort so pins reflect the latest state.
        self._absorb_reads_into_efforts(messages)
        return self.turns

    # ── priority scoring ──────────────────────────────────────────────
    def score_turn(self, turn: ConversationTurn) -> float:
        total = len(self.turns)
        if turn.turn_id == 0 or turn.turn_id >= total - self.PROTECTED_TAIL:
            return 1.0
        if turn.evicted:
            return 1.0

        # Effort pins: a turn that touches any file pinned by a still-active
        # effort is protected — the agent has declared it needs that context to
        # succeed, so it stays until the effort completes.
        if self._pinned_files and turn.file_paths:
            if any(p in self._pinned_files for p in turn.file_paths):
                return 1.0

        # Extended category table — planning/config turns preserved longer
        # than generic instructions; error turns are cheap to re-derive.
        _CATEGORY_BASE: dict[str, float] = {
            "compaction":  0.90,
            "planning":    0.75,  # task decomposition, architectural decisions
            "config":      0.70,  # slash-command effects, backend/model changes
            "instruction": 0.60,
            "tool_chain":  0.40,
            "file_read":   0.25,
            "error":       0.15,
        }
        base = _CATEGORY_BASE.get(turn.category, 0.40)

        # Exponential recency: turns just before the protected tail score much
        # higher than mid-conversation turns, creating a smooth gradient that
        # preserves recent work without a cliff at the PROTECTED_TAIL boundary.
        # Formula: recency = 0.30 * exp(-k * (1 - position)) where k=4 gives
        # ~0.30 at position=1.0 and ~0.005 at position=0 (oldest evictable turn).
        if total > 1:
            position = turn.turn_id / (total - 1)  # 0.0 (oldest) → 1.0 (newest)
            k = 4.0
            recency = 0.30 * math.exp(-k * (1.0 - position))
        else:
            recency = 0.15

        size_penalty = min(0.10, turn.token_cost / 50_000)
        return max(0.0, min(1.0, base + recency - size_penalty))

    def get_eviction_candidates(self) -> list[tuple[ConversationTurn, float]]:
        scored = []
        for turn in self.turns:
            if turn.evicted:
                continue
            score = self.score_turn(turn)
            if score < 1.0:
                scored.append((turn, score))
        scored.sort(key=lambda x: x[1])
        return scored

    # ── eviction logic ────────────────────────────────────────────────
    def _available_tokens(self) -> int:
        return self.config.max_context_token_count - self.config.max_response_token_count

    def should_evict(self, messages: list[dict[str, Any]]) -> bool:
        current = self.count_tokens(messages)
        return current > self._available_tokens() * self.SOFT_THRESHOLD

    def auto_evict(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Cache-aware automatic eviction.

        Eviction rewrites the message list and therefore busts the provider
        prompt cache from the first rewritten turn onward. To keep that cost
        rare and worthwhile we:

        1. **Trigger late** — only when usage crosses ``AUTO_EVICT_TRIGGER``
           (near the hard ceiling), or when we're within one compaction budget
           of the hard limit. Below that we leave the conversation untouched so
           the cache keeps paying off turn after turn.
        2. **Free a big contiguous chunk** — down to ``AUTO_EVICT_TARGET`` in
           one shot, preferring the *oldest contiguous run* of evictable turns.
           Evicting the oldest prefix span (rather than scattered mid-stream
           turns) moves the cache breakpoint forward cleanly and only once,
           instead of fragmenting the prefix and re-invalidating every turn.
        3. **Skip trivial evictions** — if we can't free at least
           ``AUTO_EVICT_MIN_FREE`` tokens, do nothing (a few-hundred-token
           rewrite would cost more in lost cache than it saves).
        """
        self.index_turns(messages)
        current = self.count_tokens(messages)
        avail = self._available_tokens()

        # Trigger near the hard ceiling, or within one compaction budget of it.
        compaction_headroom = getattr(self.config, "max_compaction_token_count", 0)
        headroom_threshold = avail - compaction_headroom
        near_limit = compaction_headroom > 0 and current > headroom_threshold
        if current <= avail * self.AUTO_EVICT_TRIGGER and not near_limit:
            return messages, 0

        target = int(avail * self.AUTO_EVICT_TARGET)
        to_free = current - target
        if to_free <= 0:
            return messages, 0

        evict_ids, freed = self._select_oldest_contiguous(to_free)
        if not evict_ids or freed < self.AUTO_EVICT_MIN_FREE:
            return messages, 0

        log.info(
            "Auto-evicting %d turn(s) (oldest contiguous span) to free ~%d tokens "
            "[usage %d/%d]", len(evict_ids), freed, current, avail,
        )
        return self._do_evict(messages, evict_ids), freed

    def _select_oldest_contiguous(self, to_free: int) -> tuple[list[int], int]:
        """Pick the oldest contiguous run of evictable turns summing to
        ``to_free`` tokens.

        Walking oldest→newest and stopping at the first protected/pinned turn
        keeps the evicted region a single prefix block. This is the
        cache-friendly choice: the surviving suffix stays byte-identical, so
        the moving cache breakpoint simply advances past the collapsed prefix
        instead of the prefix being riddled with placeholder holes.
        """
        total = len(self.turns)
        tail_start = total - self.PROTECTED_TAIL
        evict_ids: list[int] = []
        freed = 0
        for turn in self.turns:  # already oldest→newest
            if freed >= to_free:
                break
            # Stop once we reach the protected recency tail — never fragment it.
            if turn.turn_id >= tail_start:
                break
            if turn.evicted:
                # already-collapsed turn — part of the prefix, keep walking
                continue
            # Skip leading always-protected turns (turn 0) or pinned-by-effort
            # turns without aborting: they stay, the span resumes after them.
            if self.score_turn(turn) >= 1.0:
                continue
            evict_ids.append(turn.turn_id)
            freed += turn.token_cost
        return evict_ids, freed

    def evict_specific(self, messages: list[dict[str, Any]], turn_ids: list[int]) -> tuple[list[dict[str, Any]], int]:
        self.index_turns(messages)
        valid: list[int] = []
        for tid in turn_ids:
            turn = next((t for t in self.turns if t.turn_id == tid), None)
            if turn and not turn.evicted and self.score_turn(turn) < 1.0:
                valid.append(tid)
        if not valid:
            return messages, 0
        freed = sum(t.token_cost for t in self.turns if t.turn_id in valid)
        return self._do_evict(messages, valid), freed

    def evict_auto_target(self, messages: list[dict[str, Any]], target_pct: float = 0.55) -> tuple[list[dict[str, Any]], int]:
        self.index_turns(messages)
        current = self.count_tokens(messages)
        avail = self._available_tokens()
        target = int(avail * target_pct)
        to_free = current - target
        if to_free <= 0:
            return messages, 0
        candidates = self.get_eviction_candidates()
        evict_ids: list[int] = []
        freed = 0
        for turn, _score in candidates:
            if freed >= to_free:
                break
            evict_ids.append(turn.turn_id)
            freed += turn.token_cost
        if not evict_ids:
            return messages, 0
        return self._do_evict(messages, evict_ids), freed

    def _do_evict(self, messages: list[dict[str, Any]], turn_ids: list[int]) -> list[dict[str, Any]]:
        evictions: dict[int, ConversationTurn] = {}
        for tid in turn_ids:
            turn = next((t for t in self.turns if t.turn_id == tid), None)
            if turn:
                evictions[tid] = turn
                turn.evicted = True
        if not evictions:
            return messages

        new_msgs: list[dict[str, Any]] = []
        skip_until = -1

        for i, msg in enumerate(messages):
            if i < skip_until:
                continue

            evicted_turn = None
            for turn in evictions.values():
                if turn.start_idx == i:
                    evicted_turn = turn
                    break

            if evicted_turn:
                tools_str = ", ".join(dict.fromkeys(evicted_turn.tool_names)) if evicted_turn.tool_names else "none"
                summary = evicted_turn.summary[:200]
                placeholder = (
                    f"[context evicted — turn {evicted_turn.turn_id}: {summary} | "
                    f"tools: {tools_str} | freed ~{evicted_turn.token_cost} tokens]"
                )
                new_msgs.append({"role": "user", "content": [{"type": "text", "text": placeholder}]})
                new_msgs.append({"role": "assistant", "content": [{"type": "text", "text": "[acknowledged — context evicted]"}]})
                skip_until = evicted_turn.end_idx
            else:
                new_msgs.append(msg)

        # Enforce tool_use → tool_result pairing invariant after eviction.
        # Eviction boundaries can orphan tool_use blocks (assistant turn kept,
        # its paired tool_result user turn evicted, or vice-versa). Strip any
        # such orphans so the message list stays protocol-valid.
        return self._sanitize_tool_pairs(new_msgs)

    @staticmethod
    def _sanitize_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enforce the tool_use ↔ tool_result pairing constraint.

        Bedrock (and Anthropic) require that every ``tool_use`` block in an
        assistant turn is matched by a ``tool_result`` block with the same ID
        in the immediately-following user turn, and vice-versa.  Eviction and
        compaction can break this in two ways:

        1. An assistant turn whose ``tool_use`` IDs have no matching
           ``tool_result`` in the next message → drop both the assistant turn
           *and* whatever follows it (which is now a dangling result turn).
        2. A user turn that contains ``tool_result`` blocks with no preceding
           ``tool_use`` → strip the orphaned ``tool_result`` blocks (keep any
           plain text content).
        """
        if not messages:
            return messages

        sanitized: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "")
            content = msg.get("content", [])
            if not isinstance(content, list):
                sanitized.append(msg)
                i += 1
                continue

            if role == "assistant":
                tool_use_ids = [
                    b["id"] for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id")
                ]
                if tool_use_ids:
                    # Peek at next message for matching tool_results
                    next_msg = messages[i + 1] if i + 1 < len(messages) else None
                    next_content = next_msg.get("content", []) if next_msg else []
                    if not isinstance(next_content, list):
                        next_content = []
                    result_ids = {
                        b.get("tool_use_id")
                        for b in next_content
                        if isinstance(b, dict) and b.get("type") == "tool_result"
                    }
                    missing = [tid for tid in tool_use_ids if tid not in result_ids]
                    if missing:
                        log.warning(
                            "_sanitize_tool_pairs: dropping assistant turn with %d orphaned "
                            "tool_use id(s) (%s) — no matching tool_result in next message",
                            len(missing), ", ".join(missing),
                        )
                        # Drop this assistant turn and skip the next user turn
                        # (it may be a partial/mismatched result block that would
                        # also violate protocol if left without its tool_use).
                        i += 2 if next_msg and next_msg.get("role") == "user" else 1
                        continue

            elif role == "user":
                # Strip tool_result blocks that have no matching tool_use in the
                # immediately-preceding assistant turn.
                prev_msg = sanitized[-1] if sanitized else None
                prev_content = prev_msg.get("content", []) if prev_msg else []
                if not isinstance(prev_content, list):
                    prev_content = []
                live_use_ids = {
                    b.get("id")
                    for b in prev_content
                    if isinstance(b, dict) and b.get("type") == "tool_use"
                } if prev_msg and prev_msg.get("role") == "assistant" else set()

                orphaned = [
                    b for b in content
                    if isinstance(b, dict)
                    and b.get("type") == "tool_result"
                    and b.get("tool_use_id") not in live_use_ids
                ]
                if orphaned:
                    orphan_ids = [b.get("tool_use_id") for b in orphaned]
                    log.warning(
                        "_sanitize_tool_pairs: stripping %d orphaned tool_result block(s) "
                        "(%s) from user turn — no matching tool_use in preceding assistant turn",
                        len(orphaned), ", ".join(str(x) for x in orphan_ids),
                    )
                    clean_content = [b for b in content if b not in orphaned]
                    if not clean_content:
                        # Entire user turn was orphaned tool_results — drop it
                        i += 1
                        continue
                    msg = {"role": "user", "content": clean_content}

            sanitized.append(msg)
            i += 1

        return sanitized

    # ── file-content eviction ─────────────────────────────────────────
    def evict_file(self, messages: list[dict[str, Any]], file_path: str) -> tuple[list[dict[str, Any]], int]:
        self.index_turns(messages)
        try:
            norm = str(Path(file_path).expanduser().resolve())
        except Exception:
            norm = file_path
        evict_ids: list[int] = []
        for turn in self.turns:
            if turn.evicted:
                continue
            if self.score_turn(turn) >= 1.0:
                continue
            if norm in turn.file_paths:
                evict_ids.append(turn.turn_id)
        if not evict_ids:
            return messages, 0
        freed = sum(t.token_cost for t in self.turns if t.turn_id in evict_ids)
        return self._do_evict(messages, evict_ids), freed

    # ── reporting ─────────────────────────────────────────────────────
    def get_context_report(self, messages: list[dict[str, Any]]) -> str:
        self.index_turns(messages)
        current = self.count_tokens(messages)
        avail = self._available_tokens()
        pct = (current / avail * 100) if avail > 0 else 0

        lines = [
            f"Context: {current:,} / {avail:,} tokens ({pct:.1f}%)",
            f"Turns: {len(self.turns)} ({sum(1 for t in self.turns if t.evicted)} evicted)",
        ]
        active = self.active_efforts()
        if active:
            lines.append(
                "Efforts: "
                + ", ".join(
                    f"{e.name}({len(e.pinned_files)} files pinned)" for e in active
                )
            )
        lines += [
            "",
            f"{'':2s}{'ID':>3}  {'Tokens':>8}  {'Score':>5}  {'Cat':<12}  {'Files':<20}  Summary",
            f"{'':2s}{'':->3}  {'':->8}  {'':->5}  {'':->12}  {'':->20}  {'':->40}",
        ]
        for turn in self.turns:
            score = self.score_turn(turn)
            flag = "x " if turn.evicted else ("P " if score >= 1.0 else "  ")
            files_str = ", ".join(Path(f).name for f in turn.file_paths[:3]) if turn.file_paths else ""
            if len(turn.file_paths) > 3:
                files_str += f" +{len(turn.file_paths) - 3}"
            lines.append(
                f"{flag}{turn.turn_id:>3}  {turn.token_cost:>8,}  {score:>5.2f}  {turn.category:<12}  "
                f"{files_str:<20}  {turn.summary[:50]}"
            )

        # ── Improvement #8: category bar chart ──────────────────────────
        cat_tokens: dict[str, int] = {}
        for turn in self.turns:
            if not turn.evicted:
                cat_tokens[turn.category] = cat_tokens.get(turn.category, 0) + turn.token_cost
        if cat_tokens and current > 0:
            lines.append("")
            lines.append("Token distribution by category:")
            bar_width = 30
            for cat, tok in sorted(cat_tokens.items(), key=lambda x: x[1], reverse=True):
                filled = int(bar_width * tok / current)
                bar = "█" * filled + "░" * (bar_width - filled)
                lines.append(f"  {cat:<14} [{bar}] {tok:>8,}  ({tok / current * 100:.1f}%)")

        # ── Improvement #8: per-tool token breakdown ─────────────────────
        tool_tokens: dict[str, int] = {}
        for turn in self.turns:
            if not turn.evicted:
                for tname in turn.tool_names:
                    tool_tokens[tname] = tool_tokens.get(tname, 0) + turn.token_cost
        if tool_tokens:
            lines.append("")
            lines.append("Top tools by associated token cost:")
            top_tools = sorted(tool_tokens.items(), key=lambda x: x[1], reverse=True)[:8]
            for tname, tok in top_tools:
                lines.append(f"  {tname:<28} {tok:>8,} tokens")

        return "\n".join(lines)

    # ── helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _has_text(content: Any) -> bool:
        if isinstance(content, str):
            return True
        if isinstance(content, list):
            return any(b.get("type") == "text" for b in content)
        return False

    @staticmethod
    def _extract_tool_names(messages: list[dict[str, Any]]) -> list[str]:
        names: list[str] = []
        for msg in messages:
            for block in (msg.get("content") or []):
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    names.append(block.get("name", "unknown"))
        return names

    @staticmethod
    def _categorize(messages: list[dict[str, Any]], tool_names: list[str]) -> str:
        first_content = messages[0].get("content", [])
        first_text = ""
        if isinstance(first_content, list):
            for b in first_content:
                if b.get("type") == "text":
                    first_text = b.get("text", "")
                    break
        elif isinstance(first_content, str):
            first_text = first_content

        # ── High-value preserved categories ──────────────────────────────
        if first_text.startswith("[COMPACTION CONTEXT]") or first_text.startswith("[CRASHOVER"):
            return "compaction"

        # Task focus reset: contains architectural intent worth preserving
        if first_text.startswith("[FOCUS TASK]"):
            return "planning"

        # Planning/architectural instruction with no tool calls
        _PLANNING_KEYWORDS = (
            "task_expand", "task_create", "task_update", "focus_task",
            "set_system", "update_metadata", "compact",
        )
        if not tool_names:
            # Detect configuration-changing slash-command effects (assistant text only)
            first_lower = first_text.lower()
            if any(kw in first_lower for kw in ("backend", "model", "package", "provider", "geo", "region")):
                return "config"
            return "instruction"

        # Config-changing tool calls
        _CONFIG_TOOLS = {"update_metadata", "set_system", "memory"}
        if any(t in _CONFIG_TOOLS for t in tool_names):
            return "config"

        # Task planning turns
        _PLANNING_TOOLS = {"task_create", "task_expand", "task_update", "focus_task", "compact"}
        if any(t in _PLANNING_TOOLS for t in tool_names):
            return "planning"

        has_error = False
        for msg in messages:
            for block in (msg.get("content") or []):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    txt = block.get("content", "")
                    if isinstance(txt, str) and txt.startswith("Error"):
                        has_error = True

        read_tools = {"str_replace_based_edit_tool", "multi_file_read", "file_overview", "search_files"}
        if all(t in read_tools for t in tool_names):
            view_only = True
            for msg in messages:
                for block in (msg.get("content") or []):
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        if block.get("name") == "str_replace_based_edit_tool":
                            if block.get("input", {}).get("command") != "view":
                                view_only = False
            if view_only:
                return "file_read"

        if has_error and len(tool_names) <= 2:
            return "error"

        return "tool_chain"

    @staticmethod
    def _extract_file_paths(messages: list[dict[str, Any]]) -> list[str]:
        paths: list[str] = []
        for msg in messages:
            for block in (msg.get("content") or []):
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                inp = block.get("input", {}) or {}
                if name == "str_replace_based_edit_tool":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "multi_file_read":
                    for f in (inp.get("files") or []):
                        if not isinstance(f, dict):
                            continue
                        p = f.get("path", "")
                        if p:
                            paths.append(p)
                elif name == "multi_file_edit":
                    for e in (inp.get("edits") or []):
                        if not isinstance(e, dict):
                            continue
                        p = e.get("path", "")
                        if p:
                            paths.append(p)
                elif name == "file_overview":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "evict_file":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "search_files":
                    p = inp.get("path", "")
                    if p and p != ".":
                        paths.append(p)
                elif name == "diff_files":
                    for key in ("path_a", "path_b"):
                        p = inp.get(key, "")
                        if p:
                            paths.append(p)
        # Normalize to absolute paths at storage time so evict_file matching works
        # regardless of whether relative or absolute paths were passed to tools
        normalized: list[str] = []
        for p in paths:
            try:
                normalized.append(str(Path(p).expanduser().resolve()))
            except Exception:
                normalized.append(p)
        return list(dict.fromkeys(normalized))

    @staticmethod
    def _make_summary(messages: list[dict[str, Any]], tool_names: list[str]) -> str:
        first_text = ""
        content = messages[0].get("content", [])
        if isinstance(content, list):
            for b in content:
                if b.get("type") == "text":
                    first_text = b.get("text", "")[:120]
                    break
        elif isinstance(content, str):
            first_text = content[:120]
        if tool_names:
            tools_str = ", ".join(dict.fromkeys(tool_names))
            return f"{first_text.strip()} [tools: {tools_str}]"
        return first_text.strip()
