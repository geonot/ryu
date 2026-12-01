"""Context accounting, budget-triggered compaction and guarded eviction.

INVARIANT: between compactions history is append-only. The only legal
operations on the message list are *append* and *total reset* (compaction:
summarise, snapshot, restart from the ``[COMPACTION CONTEXT]`` pair). Every
in-place rewrite moves the provider's cache prefix back to the edit point and
rebills everything after it at full price, and each placeholder it leaves
behind is permanent. Trace session_20261127T184910Z (jinn, 479 calls): 39
evictions at a median gap of 2 calls, 10 of which *raised* the next prompt;
the 3 calls after an eviction cost ~3.7% more than the 3 before it.

Eviction survives in a reduced role only: an explicit ``context_evict`` that
clears :meth:`ContextManager.eviction_cost`'s break-even, and an emergency
fallback when the compaction summary call fails.
"""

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
from .ir import sanitize_tool_pairs

log = logging.getLogger("ryu")


_ENCODER: Any = None
_ENCODER_FAILED = False


def _text_tokens(text: str) -> int:
    """Token count for a fixed string (system body, tool schema).

    Mirrors :meth:`ryu_ai.backends.Backend._get_tiktoken_encoder` -- tiktoken's
    ``cl100k_base`` when the optional extra is installed, otherwise the
    chars/4 heuristic. The failure is cached: without that flag a missing
    package would cost an ImportError on every context snapshot.

    These are *approximations* for every non-OpenAI model, which is fine here:
    the value sizes a budget guard, and erring high is the safe direction.
    """
    global _ENCODER, _ENCODER_FAILED
    if not text:
        return 0
    if _ENCODER is None and not _ENCODER_FAILED:
        try:
            import tiktoken

            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER_FAILED = True
    if _ENCODER is not None:
        try:
            return len(_ENCODER.encode(text))
        except Exception:
            log.debug("tiktoken encode failed; using char heuristic", exc_info=True)
    return len(text) // 4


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
    idle_turns:  consecutive turns since a file was last read/written under
                 this effort. Counted by :meth:`ContextManager.sweep_efforts`;
                 reaching the timeout closes the effort so a forgotten `end`
                 cannot pin files for the rest of the session.
    auto_closed: True when the effort was closed by the idle sweep rather than
                 by an explicit ``end`` — the model is told either way.
    """

    name: str
    start_msg_idx: int
    pinned_files: set[str] = field(default_factory=set)
    auto_track: bool = True
    active: bool = True
    idle_turns: int = 0
    auto_closed: bool = False

    def touch(self) -> None:
        """Record file activity, restarting the idle countdown."""
        self.idle_turns = 0


@dataclass(frozen=True)
class EffortAutoClose:
    """One effort closed by the idle sweep, with the notice to show the model.

    Returned (rather than logged and forgotten) because the point of the sweep
    is that the model learns its pins were released: a silent close would trade
    one failure mode (pins nobody remembers) for another (context vanishing
    without explanation).
    """

    name: str
    released: list[str]
    notice: str


@dataclass(frozen=True)
class ContextUsage:
    """Canonical, single-source context-usage snapshot.

    Every surface that reports context size -- the per-turn status tail, the
    ``/status`` and ``/context budget`` commands, and eviction feedback --
    renders *this* object. One counter, one
    denominator, so the numbers can never disagree about what they measure.

    ``usable`` is the window minus the output reservation: the same figure the
    eviction machinery budgets against (:meth:`ContextManager._available_tokens`).
    Reporting against ``window`` instead was the original defect -- it made the
    model believe it had ~47% more headroom than eviction would actually allow.

    ``counter`` records provenance: ``"exact"`` (provider-side token count),
    ``"provider"`` (last response's reported prompt plus a calibrated estimate
    of what was appended since), ``"calibrated"`` (char estimate scaled by the
    ratio observed against provider counts) or ``"est"`` (raw local estimate),
    so a figure is never silently mislabelled.

    ``used`` is *conversation* tokens only -- the per-turn rows and category
    bars reconcile against it. ``fixed`` is the part of the request that is
    not the message list but is still sent on every turn: the tool schemas and
    the stable system body. It is counted separately because the two have
    different lifetimes, but :attr:`total` (the figure that actually decides
    whether a request overflows) includes both.

    Why ``fixed`` is not folded into ``used``: the token accountant used to
    count ``messages`` alone. With 48 tool schemas plus a system prompt, that
    hid ~8.5k tokens of fixed overhead on every turn -- the model was told it
    had 25% headroom while the request was already at ~34%, and eviction fired
    at ~84% of the window instead of the 78% it advertises. Understating usage
    is the unsafe direction, because the failure mode is a provider-side
    overflow, not an early eviction.
    """

    used: int
    usable: int
    window: int
    reserved: int
    compaction: int
    counter: str = "est"
    #: Tool schemas + stable system body, counted once per turn.
    fixed: int = 0

    @classmethod
    def from_config(
        cls, config: Config, used: int, counter: str = "est", fixed: int = 0
    ) -> ContextUsage:
        window = int(getattr(config, "max_context_token_count", 0) or 0)
        reserved = int(getattr(config, "max_response_token_count", 0) or 0)
        # The reply can never exceed the max_tokens we request, so reserving
        # more than that is window the conversation can never use.
        requested = getattr(config, "max_tokens", 0)
        if isinstance(requested, int) and not isinstance(requested, bool) and 0 < requested < reserved:
            reserved = requested
        compaction = int(getattr(config, "max_compaction_token_count", 0) or 0)
        return cls(
            used=int(used),
            usable=max(0, window - reserved),
            window=window,
            reserved=reserved,
            compaction=compaction,
            counter=counter,
            fixed=max(0, int(fixed)),
        )

    @property
    def total(self) -> int:
        """Every token the request carries: conversation plus fixed prefix."""
        return self.used + self.fixed

    @property
    def pct(self) -> float:
        return (self.total / self.usable * 100) if self.usable > 0 else 0.0

    @property
    def source_note(self) -> str:
        return "" if self.counter == "exact" else f", {self.counter}"

    def short(self) -> str:
        """One-line ``total / usable (pct, source)`` -- the canonical figure."""
        note = f"{self.source_note}; {self.fixed:,} fixed prefix" if self.fixed else self.source_note
        return f"{self.total:,} / {self.usable:,} tokens ({self.pct:.1f}%{note})"

    def live(self) -> str:
        """Status-tail variant: leads with usable, exposes the reservation."""
        prefix = f"; {self.fixed:,} fixed prefix (tools + system)" if self.fixed else ""
        return (
            f"~{self.total:,} / {self.usable:,} usable "
            f"({self.pct:.0f}%{self.source_note}; {self.reserved:,} reserved for output, "
            f"{self.window:,} hard limit{prefix})"
        )


@dataclass(frozen=True)
class EvictionCost:
    """Break-even of one proposed eviction, in fresh-input token units.

    Evicting turns starting at message index *k* turns every surviving token
    after *k* from a cache read into a fresh write once (``rebilled * (1 -
    cache_read_price)``), and saves ``freed * effective_price`` on each of the
    ``horizon`` calls until compaction would fire anyway. ``floor`` is the
    smallest ``freed`` that pays that back (never below ``AUTO_EVICT_MIN_FREE``).
    """

    freed: int
    rebilled: int
    floor: int
    horizon: int

    @property
    def ok(self) -> bool:
        return self.freed > 0 and self.freed >= self.floor

    def refusal(self) -> str:
        return (
            f"Not evicted: frees ~{self.freed:,} tokens but rebills ~{self.rebilled:,} cached tokens after the "
            f"edit; break-even needs ≥ ~{self.floor:,} freed over the ~{self.horizon} call(s) before "
            "auto-compaction. Pass force=true only to drop content that is wrong or misleading."
        )


class ContextManager:
    """Context accountant: usage, the compaction trigger, guarded eviction.

    Indexes conversation into logical *turns* (user instruction + all
    assistant/tool exchanges until the next user instruction) so a guarded
    eviction can name what it drops and price what it rebills.
    """

    PROTECTED_TAIL = 4

    #: THE pressure threshold, as a fraction of the *usable* window
    #: (max_context - reserved output). Auto-compaction fires here, Live Status
    #: lists evictable turns from here, and an unforced ``context_evict`` is
    #: refused below here. The three used to be separate constants that each
    #: quoted 0.78; one name means they cannot drift apart again. Overridable
    #: per config (``auto_compact_at``); read it through :attr:`pressure_at`.
    #:
    #: Why 0.25 and not 0.80: replay of
    #: ``/home/rome/Mosaic/jinn/.ryu/trace/session_20261127T184910Z.jsonl``
    #: (479 calls, 39 ``context_evict`` calls, 10,462,656 billed units actual)
    #: through ``scripts/replay_context_trace.py --reserve 16000 --at N
    #: --rederive F``. % below actual billed units:
    #:
    #:     trigger   F=0.00   F=0.25   F=0.50   F=0.75
    #:     0.15      76.7     70.1     57.2      8.6
    #:     0.20      76.6     70.3     59.2     24.0
    #:     0.25      75.7     69.1     58.9     28.5
    #:     0.30      73.8     67.1     56.9     29.2
    #:     0.50      65.5     57.8     47.7     22.9
    #:     0.80      50.8     42.8     30.8      6.8
    #:
    #: The dominant cost is carrying a large cached prompt on every call
    #: (0.1 x prompt x calls), not the one rebill a compaction causes, so a
    #: high ceiling is the worst point at every re-derive rate. F is the
    #: fraction of discarded history the model re-reads after a compaction.
    #: The F=0 column charges nothing for that and inverts the shape at the
    #: bottom: it says 0.15. With re-reads charged, 0.15 needs 241 compactions
    #: on 479 calls at F=0.75, because the re-read is what fills the window
    #: and forces the next compaction -- the same read/evict feedback loop
    #: incremental eviction had. The optimum is 0.20 (F<=0.50) drifting to
    #: 0.30 (F=0.75); 0.25 is robust across that range. The simulator
    #: compounds F, so F=0.75 is pessimistic; real sessions sit near F=0-0.25.
    #: Never tune this from the F=0 column alone.
    COMPACT_AT = 0.25
    AUTO_EVICT_TRIGGER = COMPACT_AT
    EVICT_HINT_AT = COMPACT_AT
    MANUAL_EVICT_FLOOR = COMPACT_AT
    #: Emergency eviction (summary call failed) drops to here in one shot,
    #: capped at half the trigger so it never lands above it.
    AUTO_EVICT_TARGET = 0.10
    #: No eviction smaller than this is worth an edit, whatever the arithmetic.
    AUTO_EVICT_MIN_FREE = 8_000

    #: Price of a cache-read token relative to a fresh input token. Anthropic,
    #: OpenAI and Gemini all bill cached prefix reads at ~10% of input.
    CACHE_READ_PRICE = 0.10
    #: Cache hit share assumed before any provider usage has been observed.
    DEFAULT_HIT_SHARE = 0.90
    #: Conversation growth per API call assumed before any has been observed.
    DEFAULT_GROWTH_PER_CALL = 2_000
    #: Upper bound on the payback horizon: savings beyond this many calls are
    #: speculative (sessions end, compaction resets everything).
    MAX_PAYBACK_CALLS = 50
    #: Calibration ratio bounds and smoothing (EMA weight of the newest sample).
    CALIBRATION_BOUNDS = (0.5, 4.0)
    CALIBRATION_ALPHA = 0.5

    #: Turns an effort may go without reading/writing one of its files before
    #: it is auto-closed. Overridable per config (``effort_idle_turns``); 0
    #: disables the sweep. The pin machinery is only as good as the `end` call
    #: the model remembers to make, so the default is short — a forgotten
    #: effort costs a few turns of protection, not the rest of the session.
    EFFORT_IDLE_TURNS = 3

    def __init__(self, config: Config, backend: Backend):
        self.config = config
        self.backend = backend
        self.turns: list[ConversationTurn] = []
        self._count_cache_sig: int | None = None
        self._count_cache_val: int | None = None
        self._count_cache_source: str | None = None
        self._schema_tokens_cache: tuple[tuple[int, tuple[Any, ...]], int] | None = None
        self._system_prompt_tokens: int = 0

        self._efforts: list[EffortBlock] = []
        self._pinned_files: set[str] = set()

        #: Provider-observed ground truth (see :meth:`observe_usage`).
        self.calibration: float | None = None
        self._anchor: tuple[int, int, int] | None = None
        self._hit_share: float | None = None
        self._growth: float | None = None
        self._last_prompt: int | None = None
        self.last_eviction_cost: EvictionCost | None = None

    @property
    def pressure_at(self) -> float:
        """The single pressure fraction (config ``auto_compact_at`` or default)."""
        raw = getattr(self.config, "auto_compact_at", None)
        try:
            val = float(raw) if raw is not None else self.COMPACT_AT
        except (TypeError, ValueError):
            val = self.COMPACT_AT
        return val if 0.0 < val <= 1.0 else self.COMPACT_AT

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
            idle_turns=0,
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
        effort.touch()
        self._recompute_pins()
        return len(effort.pinned_files) - before

    def _get_effort(self, name: str | None) -> EffortBlock | None:
        if name is None:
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

    @staticmethod
    def _efforts_addressed_by(turn: ConversationTurn | None, messages: list[dict[str, Any]]) -> set[str]:
        """Effort/task names the agent addressed on *turn*.

        A turn that updates or inspects a task/effort without touching a pinned
        file is still work on it, so naming it counts as use. Only the turn's
        own messages are scanned -- an older call must not keep it alive.
        """
        if turn is None:
            return set()
        names: set[str] = set()
        for msg in messages[turn.start_idx : turn.end_idx]:
            for block in msg.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                tname = block.get("name")
                inp = block.get("input") or {}
                if tname == "effort":
                    name = inp.get("name")
                    if isinstance(name, str) and name:
                        names.add(name)
                elif tname in ("task_create", "task_update", "task_get"):
                    tid = inp.get("task_id")
                    if isinstance(tid, str) and tid and "auto" not in tid:
                        names.add(f"task:{tid}")
        return names

    def sweep_efforts(self, messages: list[dict[str, Any]]) -> list[EffortAutoClose]:
        """Auto-close efforts that have gone idle for too many turns.

        Call once per user turn, *before* the new prompt is appended, so the
        newest indexed turn is the work that just finished. An effort is *in
        use* when that turn read or wrote one of the files the effort already
        held pinned, or explicitly addressed it with the ``effort`` tool;
        anything else ages it by one turn, and at ``effort_idle_turns`` it is
        closed and its pins released.

        The comparison is against the pin set as it stood *before* this turn,
        deliberately. ``auto_track`` pins every file read while an effort is
        open, so asking "did this turn read a pinned file?" after absorption
        answers yes for any turn that read anything at all — which is the bug
        the sweep exists to fix, wearing a different hat.

        Returns the closures that happened, each carrying the notice the caller
        is expected to surface to the model.
        """
        if not any(e.active for e in self._efforts):
            return []
        timeout = int(getattr(self.config, "effort_idle_turns", self.EFFORT_IDLE_TURNS) or 0)
        if timeout <= 0:
            return []

        prior_pins = {id(e): set(e.pinned_files) for e in self._efforts if e.active}
        self.index_turns(messages)
        newest = self.turns[-1] if self.turns else None
        addressed = self._efforts_addressed_by(newest, messages)

        closed: list[EffortAutoClose] = []
        for effort in self._efforts:
            if not effort.active:
                continue
            held = prior_pins.get(id(effort), set())
            # Overlap, not "starts after": ``begin`` records the message index
            # it was called at, which is mid-turn, so the opening turn itself
            # never starts after its own start index. Requiring that made every
            # fresh effort burn one idle tick before any work had happened.
            touched = bool(
                newest is not None
                and newest.end_idx > effort.start_msg_idx
                and (
                    any(p in held for p in newest.file_paths)
                    or effort.name in addressed
                )
            )
            if touched:
                effort.touch()
                continue
            effort.idle_turns += 1
            if effort.idle_turns < timeout:
                continue
            effort.active = False
            effort.auto_closed = True
            released = sorted(effort.pinned_files)
            names = ", ".join(Path(p).name for p in released[:5]) or "none"
            more = f" +{len(released) - 5}" if len(released) > 5 else ""
            reopen_hint = (
                f'Reopen with `task_update(task_id="{effort.name[5:]}", pin_files=[...])` if you still need them.'
                if effort.name.startswith("task:")
                else "Reopen with `effort begin` if you still need them."
            )
            closed.append(
                EffortAutoClose(
                    name=effort.name,
                    released=released,
                    notice=(
                        f"[effort] '{effort.name}' auto-closed after {timeout} idle turns "
                        f"without touching its files. Released {len(released)} pinned "
                        f"file(s) [{names}{more}] — they are evictable again and may be "
                        f"summarised away. {reopen_hint}"
                    ),
                )
            )

        if closed:
            self._recompute_pins()
            log.info(
                "Auto-closed %d idle effort(s): %s",
                len(closed),
                ", ".join(c.name for c in closed),
            )
        return closed

    def complete_effort(self, name: str | None = None) -> set[str]:
        """Close an effort and release its pins; returns the released files.

        Nothing is evicted here. Evicting on every close rewrote mid-history
        with no budget pressure (trace session_20261130T025847Z seq 177:
        cache_read 104,763 -> 13,691). Released turns simply become eligible
        for a guarded eviction, or vanish at the next compaction.
        """
        effort = self._get_effort(name)
        if effort is None:
            return set()
        effort.active = False
        still_needed: set[str] = set()
        for other in self._efforts:
            if other.active:
                still_needed |= other.pinned_files
        self._recompute_pins()
        return effort.pinned_files - still_needed

    @staticmethod
    def _messages_signature(messages: list[dict[str, Any]]) -> int:
        """Fast structural hash of the message list using adler32.

        adler32 is ~10x faster than md5/sha for this workload and has
        negligible collision probability at conversation sizes.  We hash
        the full JSON bytes so any append, edit, or eviction is detected.
        """
        return zlib.adler32(json.dumps(messages, separators=(",", ":")).encode())

    def count_tokens_with_source(
        self, messages: list[dict[str, Any]], system: str | None = None
    ) -> tuple[int, str]:
        """``(value, source)`` where *source* is ``"exact"`` or ``"est"``.

        Same selection and signature-cache as :meth:`count_tokens`, but it also
        reports *which* counter produced the number, so callers can label the
        figure honestly instead of silently mixing a provider-side count with a
        local estimate across surfaces.
        """
        sig = self._messages_signature(messages)
        if sig == self._count_cache_sig and self._count_cache_val is not None:
            return self._count_cache_val, self._count_cache_source or "est"

        accurate = self.backend.count_tokens(messages, system=system)
        anchor = self._anchor
        if accurate is not None:
            value, source = int(accurate), "exact"
        elif anchor is not None and len(messages) >= anchor[0]:
            base = max(0, anchor[2] - self.fixed_overhead())
            delta = int(self.backend.count_tokens_estimate(messages)) - anchor[1]
            value, source = max(0, base + int(delta * (self.calibration or 1.0))), "provider"
        elif self.calibration is not None:
            value, source = self._est(messages), "calibrated"
        else:
            value, source = int(self.backend.count_tokens_estimate(messages)), "est"

        self._count_cache_sig = sig
        self._count_cache_val = value
        self._count_cache_source = source
        return value, source

    def _est(self, messages: list[dict[str, Any]]) -> int:
        """Char estimate scaled by the calibration ratio (1.0 until observed)."""
        if not messages:
            return 0
        raw = self.backend.count_tokens_estimate(messages)
        return int(raw * self.calibration) if self.calibration is not None else int(raw)

    def observe_usage(
        self,
        prompt_tokens: int,
        messages: list[dict[str, Any]],
        *,
        cache_read: int = 0,
        sent: list[dict[str, Any]] | None = None,
    ) -> None:
        """Feed one provider-reported prompt size back into the accountant.

        *prompt_tokens* is the whole billed prompt of the request that carried
        *sent* (uncached input + cache read + cache write). It becomes the
        anchor for *messages* -- the history as it stood at send time -- so the
        next count is ``provider figure + calibrated estimate of the change
        since`` (appends add, result stubs subtract). The ratio ``prompt / local estimate`` calibrates the
        char estimator (bounded EMA), so ``est`` converges on the provider
        instead of drifting ~2x on JSON-heavy histories. Hit share and growth
        per call feed :meth:`eviction_cost`.
        """
        prompt = int(prompt_tokens or 0)
        if prompt <= 0:
            return
        local = int(self.backend.count_tokens_estimate(sent if sent is not None else messages)) + self.fixed_overhead()
        if local > 0:
            lo, hi = self.CALIBRATION_BOUNDS
            sample = min(hi, max(lo, prompt / local))
            a = self.CALIBRATION_ALPHA
            self.calibration = sample if self.calibration is None else a * sample + (1 - a) * self.calibration
        share = min(1.0, max(0.0, cache_read / prompt))
        self._hit_share = share if self._hit_share is None else 0.3 * share + 0.7 * self._hit_share
        if self._last_prompt is not None and prompt > self._last_prompt:
            delta = prompt - self._last_prompt
            self._growth = delta if self._growth is None else 0.3 * delta + 0.7 * self._growth
        self._last_prompt = prompt
        self._anchor = (len(messages), int(self.backend.count_tokens_estimate(messages)), prompt)
        self._count_cache_sig = None

    def reset_anchor(self) -> None:
        """Forget the provider anchor (history was reset); calibration survives."""
        self._anchor = None
        self._last_prompt = None
        self._count_cache_sig = None

    def count_tokens(self, messages: list[dict[str, Any]], system: str | None = None) -> int:
        """Best-available token count for the whole conversation.

        Prefers the backend's accurate provider-side counter (cached on an
        adler32 hash of the full message JSON to avoid repeated API latency);
        falls back to the character-based estimate when no accurate counter is
        available or the cached signature still matches.
        """
        return self.count_tokens_with_source(messages, system=system)[0]

    def context_usage(self, messages: list[dict[str, Any]]) -> ContextUsage:
        """The canonical usage snapshot every reporting surface renders.

        Single source of truth for "how full is the context": one counter
        (provider-side when available) and one denominator (the usable window,
        ``max_context - reserved output`` -- the same figure eviction budgets
        against). Callers must not recompute this locally.
        """
        used, source = self.count_tokens_with_source(messages)
        return ContextUsage.from_config(self.config, used, source, fixed=self.fixed_overhead())

    #: Marker text on evicted-turn placeholders and acknowledgements.
    _EVICTED_PREFIX = "[context evicted"
    _EVICTED_ACK = "[acknowledged — context evicted]"

    @classmethod
    def _is_evicted_placeholder_msg(cls, msg: Any) -> bool:
        if not isinstance(msg, dict):
            return False
        content = msg.get("content")
        if isinstance(content, str):
            return content.startswith(cls._EVICTED_PREFIX)
        if isinstance(content, list) and content:
            first = content[0]
            return isinstance(first, dict) and first.get("type") == "text" and str(
                first.get("text", "")
            ).startswith(cls._EVICTED_PREFIX)
        return False

    @classmethod
    def _is_evicted_ack_msg(cls, msg: Any) -> bool:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            return False
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip() == cls._EVICTED_ACK
        if isinstance(content, list) and content:
            first = content[0]
            return (
                isinstance(first, dict)
                and first.get("type") == "text"
                and str(first.get("text", "")).strip() == cls._EVICTED_ACK
            )
        return False

    @classmethod
    def _is_round_pair(cls, messages: list[dict[str, Any]], idx: int, end: int) -> bool:
        """True if ``messages[idx:idx+2]`` is a self-contained assistant/user tool round
        or an already-evicted round placeholder pair."""
        if idx + 1 >= end:
            return False
        m0, m1 = messages[idx], messages[idx + 1]
        if not isinstance(m0, dict) or not isinstance(m1, dict):
            return False
        if m0.get("role") != "assistant" or m1.get("role") != "user":
            return False
        if cls._is_evicted_placeholder_msg(m0) and cls._is_evicted_ack_msg(m1):
            return True
        c0 = m0.get("content", [])
        has_use = isinstance(c0, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_use" for b in c0
        )
        return has_use and cls._has_tool_result(m1.get("content", []))

    def _build_turn(
        self,
        turn_id: int,
        messages: list[dict[str, Any]],
        start: int,
        end: int,
        *,
        evicted: bool = False,
    ) -> ConversationTurn:
        turn_msgs = messages[start:end]
        token_cost = self._est(turn_msgs)
        tool_names = self._extract_tool_names(turn_msgs)
        category = self._categorize(turn_msgs, tool_names)
        summary = self._make_summary(turn_msgs, tool_names)
        file_paths = self._extract_file_paths(turn_msgs)
        if not evicted and turn_msgs and self._is_evicted_placeholder_msg(turn_msgs[0]):
            evicted = True
        return ConversationTurn(
            turn_id=turn_id,
            start_idx=start,
            end_idx=end,
            token_cost=token_cost,
            category=category,
            tool_names=tool_names,
            summary=summary,
            file_paths=file_paths,
            evicted=evicted,
        )

    def index_turns(self, messages: list[dict[str, Any]]) -> list[ConversationTurn]:
        self.turns = []
        if not messages:
            return self.turns

        turn_id = 0
        i = 0
        while i < len(messages):
            msg = messages[i]

            if self._is_turn_start(msg):
                start = i
                j = i + 1
                while j < len(messages):
                    nxt = messages[j]
                    if self._is_turn_start(nxt):
                        break
                    j += 1
                end = j

                # Count self-contained (assistant, user) tool rounds inside this
                # user turn. Single-round turns stay atomic; multi-round autonomous
                # loops split per round so old tool exchanges can be evicted while
                # keeping turn 0 (the user prompt) intact.
                pair_starts: list[int] = []
                k = start + 1
                while k < end:
                    if self._is_round_pair(messages, k, end):
                        pair_starts.append(k)
                        k += 2
                    else:
                        k += 1

                if len(pair_starts) >= 2:
                    cursor = start
                    for ps in pair_starts:
                        if cursor < ps:
                            self.turns.append(self._build_turn(turn_id, messages, cursor, ps))
                            turn_id += 1
                        is_ev = self._is_evicted_placeholder_msg(messages[ps])
                        self.turns.append(self._build_turn(turn_id, messages, ps, ps + 2, evicted=is_ev))
                        turn_id += 1
                        cursor = ps + 2
                    if cursor < end:
                        self.turns.append(self._build_turn(turn_id, messages, cursor, end))
                        turn_id += 1
                else:
                    self.turns.append(self._build_turn(turn_id, messages, start, end))
                    turn_id += 1
                i = end
            else:
                i += 1

        self._absorb_reads_into_efforts(messages)
        return self.turns

    def score_turn(self, turn: ConversationTurn) -> float:
        total = len(self.turns)
        if turn.turn_id == 0 or turn.turn_id >= total - self.PROTECTED_TAIL:
            return 1.0
        if turn.evicted:
            return 1.0

        if self._pinned_files and turn.file_paths:
            if any(p in self._pinned_files for p in turn.file_paths):
                return 1.0

        _CATEGORY_BASE: dict[str, float] = {
            "compaction": 0.90,
            "planning": 0.75,
            "config": 0.70,
            "instruction": 0.60,
            "tool_chain": 0.40,
            "file_read": 0.25,
            "error": 0.15,
        }
        base = _CATEGORY_BASE.get(turn.category, 0.40)

        if total > 1:
            position = turn.turn_id / (total - 1)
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

    def _available_tokens(self) -> int:
        return ContextUsage.from_config(self.config, 0).usable

    def set_system_prompt(self, text: str) -> None:
        """Record the stable system body so the accountant can count it.

        The system prompt is built by :class:`ryu_ai.core.Ryu`, not here, so it
        is pushed in rather than recomputed -- duplicating prompt assembly in
        the accountant would let the two drift, which is the exact class of bug
        this split exists to remove. Only the *stable* body belongs here; the
        per-turn status tail is message-sized and already counted.
        """
        self._system_prompt_tokens = _text_tokens(text)

    def _tool_schema_tokens(self) -> int:
        """Tokens of the tool schemas sent on every turn.

        Cached on the *identity* of the active set (count plus names), not just
        the count: switching between two sets with equal membership size would
        otherwise return the previous set's figure.
        """
        tools = list(getattr(self.config, "tools", None) or [])
        key = (len(tools), tuple(t.get("name") for t in tools))
        if self._schema_tokens_cache is not None and self._schema_tokens_cache[0] == key:
            return self._schema_tokens_cache[1]
        total = 0
        for tool in tools:
            total += _text_tokens(json.dumps(tool))
        self._schema_tokens_cache = (key, total)
        return total

    def fixed_overhead(self) -> int:
        """Tokens carried by every request that are not the message list.

        Tool schemas plus the stable system body. This is the figure the old
        accountant silently omitted, which is why a conversation could read
        25% while the request was already at a third of the window.
        """
        return self._tool_schema_tokens() + self._system_prompt_tokens

    def should_compact(self, messages: list[dict[str, Any]]) -> bool:
        """True once usage crosses :attr:`pressure_at` of the usable window.

        The default trigger is deliberately low; see :attr:`COMPACT_AT` for the
        measured sweep that rules out 0.80 and 0.15.

        Also true when the request is within one compaction budget of the
        usable limit, so a small ``auto_compact_at`` override cannot leave the
        summary call itself without room.
        """
        avail = self._available_tokens()
        if avail <= 0:
            return bool(messages)
        current = self.count_tokens(messages) + self.fixed_overhead()
        headroom = int(getattr(self.config, "max_compaction_token_count", 0) or 0)
        return current > avail * self.pressure_at or (headroom > 0 and current > avail - headroom)

    should_evict = should_compact

    def eviction_cost(self, messages: list[dict[str, Any]], turn_ids: list[int]) -> EvictionCost:
        """Price evicting *turn_ids* against what it rebills (see :class:`EvictionCost`).

        ``rebilled`` is every surviving token after the first evicted turn.
        ``horizon`` is the calls left before auto-compaction resets history
        anyway: ``(trigger - usage_after) / growth_per_call``, bounded to
        ``[1, MAX_PAYBACK_CALLS]``. Each freed token would otherwise have been
        billed at the effective prompt price ``hit*read + (1-hit)``, so::

            floor = rebilled * (1 - read) / (horizon * effective_price)

        Expects :meth:`index_turns` to have run on *messages*.
        """
        chosen = [t for t in self.turns if t.turn_id in set(turn_ids) and not t.evicted]
        freed = sum(t.token_cost for t in chosen)
        if not chosen:
            return EvictionCost(0, 0, self.AUTO_EVICT_MIN_FREE, 0)
        first = min(t.start_idx for t in chosen)
        ids = {t.turn_id for t in chosen}
        rebilled = sum(t.token_cost for t in self.turns if t.start_idx > first and t.turn_id not in ids and not t.evicted)
        read = self.CACHE_READ_PRICE
        hit = self._hit_share if self._hit_share is not None else self.DEFAULT_HIT_SHARE
        price = hit * read + (1 - hit)
        growth = max(1.0, self._growth if self._growth is not None else float(self.DEFAULT_GROWTH_PER_CALL))
        avail = self._available_tokens()
        after = self.count_tokens(messages) + self.fixed_overhead() - freed
        room = avail * self.pressure_at - after
        horizon = int(min(self.MAX_PAYBACK_CALLS, max(1.0, room / growth)))
        floor = int(math.ceil(rebilled * (1 - read) / (horizon * price)))
        return EvictionCost(freed, rebilled, max(self.AUTO_EVICT_MIN_FREE, floor), horizon)

    def _guarded_evict(
        self, messages: list[dict[str, Any]], turn_ids: list[int], force: bool
    ) -> tuple[list[dict[str, Any]], int]:
        """The one path every eviction takes: price it, refuse if it cannot pay back.

        The verdict is left on :attr:`last_eviction_cost` so the caller can
        quote both figures to the model. *force* skips the check (wrong or
        misleading content must be droppable whatever it costs).
        """
        cost = self.eviction_cost(messages, turn_ids)
        self.last_eviction_cost = cost
        if cost.freed <= 0 or (not force and not cost.ok):
            return messages, 0
        return self._do_evict(messages, turn_ids), cost.freed

    def auto_evict(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Emergency eviction: only when compaction is unavailable or failed.

        Not on the normal turn path (see the module invariant). Callers: the
        leader loop when the summary call returns nothing, and subagent loops,
        which carry no compaction machinery of their own.

        1. **Trigger late** — only when :meth:`should_compact` is true.
           Below that the conversation is untouched.
        2. **Free a big chunk once** — down to ``AUTO_EVICT_TARGET`` in one
           shot, oldest evictable turns first. Any eviction rebills every
           message after the first evicted turn, whichever turns are picked;
           what keeps the cost down is evicting rarely, so each eviction
           frees enough that the next one is far away.
        3. **Skip trivial evictions** — if we can't free at least
           ``AUTO_EVICT_MIN_FREE`` tokens, do nothing (a few-hundred-token
           rewrite would cost more in lost cache than it saves).
        """
        self.index_turns(messages)
        if not self.should_compact(messages):
            return messages, 0
        current = self.count_tokens(messages) + self.fixed_overhead()
        avail = self._available_tokens()

        target = int(avail * min(self.AUTO_EVICT_TARGET, self.pressure_at / 2))
        to_free = current - target
        if to_free <= 0:
            return messages, 0

        evict_ids, freed = self._select_oldest_contiguous(to_free)
        if not evict_ids or freed < self.AUTO_EVICT_MIN_FREE:
            return messages, 0

        log.info(
            "Auto-evicting %d turn(s) (oldest contiguous span) to free ~%d tokens [usage %d/%d]",
            len(evict_ids),
            freed,
            current,
            avail,
        )
        return self._do_evict(messages, evict_ids), freed

    def _select_oldest_contiguous(self, to_free: int) -> tuple[list[int], int]:
        """Pick the oldest evictable turns (skipping pinned ones, stopping at
        the protected tail) until ``to_free`` tokens are covered.

        Old turns are the least likely to be needed again. This does not save
        cache: the history after the first evicted turn is rebilled anyway.
        """
        total = len(self.turns)
        tail_start = total - self.PROTECTED_TAIL
        evict_ids: list[int] = []
        freed = 0
        for turn in self.turns:
            if freed >= to_free:
                break
            if turn.turn_id >= tail_start:
                break
            if turn.evicted:
                continue
            if self.score_turn(turn) >= 1.0:
                continue
            evict_ids.append(turn.turn_id)
            freed += turn.token_cost
        return evict_ids, freed

    def evict_specific(
        self, messages: list[dict[str, Any]], turn_ids: list[int], *, force: bool = False
    ) -> tuple[list[dict[str, Any]], int]:
        self.index_turns(messages)
        self.last_eviction_cost = None
        valid: list[int] = []
        for tid in turn_ids:
            turn = next((t for t in self.turns if t.turn_id == tid), None)
            if turn and not turn.evicted and self.score_turn(turn) < 1.0:
                valid.append(tid)
        if not valid:
            return messages, 0
        return self._guarded_evict(messages, valid, force)

    def evict_auto_target(
        self, messages: list[dict[str, Any]], target_pct: float = AUTO_EVICT_TARGET, *, force: bool = False
    ) -> tuple[list[dict[str, Any]], int]:
        self.index_turns(messages)
        self.last_eviction_cost = None
        current = self.count_tokens(messages) + self.fixed_overhead()
        avail = self._available_tokens()
        target = int(avail * target_pct)
        to_free = current - target
        if to_free <= 0:
            return messages, 0
        evict_ids, _freed = self._select_oldest_contiguous(to_free)
        if not evict_ids:
            return messages, 0
        return self._guarded_evict(messages, evict_ids, force)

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
                first_role = messages[evicted_turn.start_idx].get("role", "user")
                last_role = messages[evicted_turn.end_idx - 1].get("role", "assistant")
                if first_role == "assistant" and last_role == "user":
                    new_msgs.append({"role": "assistant", "content": [{"type": "text", "text": placeholder}]})
                    # Preserve any mid-run user steering or job notices carried
                    # alongside tool_result in the evicted user message.
                    ack_blocks: list[dict[str, Any]] = [{"type": "text", "text": self._EVICTED_ACK}]
                    for m in messages[evicted_turn.start_idx : evicted_turn.end_idx]:
                        if m.get("role") != "user":
                            continue
                        mc = m.get("content")
                        if isinstance(mc, list):
                            for b in mc:
                                if (
                                    isinstance(b, dict)
                                    and b.get("type") == "text"
                                    and str(b.get("text", "")).strip() not in ("", self._EVICTED_ACK)
                                ):
                                    ack_blocks.append(b)
                    new_msgs.append({"role": "user", "content": ack_blocks})
                elif first_role == last_role:
                    new_msgs.append({"role": first_role, "content": [{"type": "text", "text": placeholder}]})
                else:
                    new_msgs.append({"role": "user", "content": [{"type": "text", "text": placeholder}]})
                    new_msgs.append(
                        {"role": "assistant", "content": [{"type": "text", "text": self._EVICTED_ACK}]}
                    )
                skip_until = evicted_turn.end_idx
            else:
                new_msgs.append(msg)

        return self._sanitize_tool_pairs(new_msgs, preserve_trailing_tool_use=True)

    @staticmethod
    def _sanitize_tool_pairs(
        messages: list[dict[str, Any]],
        *,
        preserve_trailing_tool_use: bool = False,
    ) -> list[dict[str, Any]]:
        """Enforce the tool_use ↔ tool_result pairing constraint.

        Delegates to :func:`ryu_ai.ir.sanitize_tool_pairs` so eviction,
        turn loops, and backend dialects share one implementation.
        """
        return sanitize_tool_pairs(messages, preserve_trailing_tool_use=preserve_trailing_tool_use)

    def evict_file(self, messages: list[dict[str, Any]], file_path: str) -> tuple[list[dict[str, Any]], int]:
        return self.evict_files(messages, [file_path])

    def evict_files(
        self, messages: list[dict[str, Any]], file_paths: list[str], *, force: bool = False
    ) -> tuple[list[dict[str, Any]], int]:
        self.index_turns(messages)
        self.last_eviction_cost = None
        targets: set[str] = set()
        for fp in file_paths:
            if not fp:
                continue
            try:
                targets.add(str(Path(fp).expanduser().resolve()))
            except Exception:
                targets.add(fp)
        if not targets:
            return messages, 0
        evict_ids: list[int] = []
        for turn in self.turns:
            if turn.evicted:
                continue
            if self.score_turn(turn) >= 1.0:
                continue
            if any(t in turn.file_paths for t in targets):
                evict_ids.append(turn.turn_id)
        if not evict_ids:
            return messages, 0
        return self._guarded_evict(messages, evict_ids, force)

    def live_status_lines(
        self,
        messages: list[dict[str, Any]],
        usage: ContextUsage | None = None,
        active_tools: set[str] | None = None,
    ) -> list[str]:
        """Compact context details for the Live Status block.

        Always reports active task/effort pins; when context usage is at or
        above ``EVICT_HINT_AT`` of the usable window (and ``context_evict`` is
        available), also lists the top evictable turns so the model can pass
        ``turn_ids`` or ``files`` to ``context_evict``.
        """
        lines: list[str] = []
        active = self.active_efforts()
        if active:
            parts: list[str] = []
            for e in active:
                pinned = sorted(e.pinned_files)
                if pinned:
                    preview = ", ".join(Path(p).name for p in pinned[:4])
                    more = f" +{len(pinned) - 4}" if len(pinned) > 4 else ""
                    parts.append(f"{e.name} ({len(pinned)} pinned: {preview}{more})")
                else:
                    parts.append(f"{e.name} (0 pinned)")
            lines.append("Pinned context: " + "; ".join(parts))

        u = usage if usage is not None else self.context_usage(messages)
        if (
            u.usable > 0
            and u.pct >= self.pressure_at * 100
            and (active_tools is None or "context_evict" in active_tools)
        ):
            self.index_turns(messages)
            live = [t for t in self.turns if not t.evicted]
            reconciled = dict(zip((t.turn_id for t in live), self._reconciled_costs(u.used), strict=True))
            evictable = [t for t in live if self.score_turn(t) < 1.0]
            evictable.sort(key=lambda t: reconciled.get(t.turn_id, t.token_cost), reverse=True)
            top = evictable[:5]
            if top:
                items: list[str] = []
                for t in top:
                    tok = reconciled.get(t.turn_id, t.token_cost)
                    fnames = ", ".join(Path(f).name for f in t.file_paths[:2])
                    if len(t.file_paths) > 2:
                        fnames += f" +{len(t.file_paths) - 2}"
                    detail = f"{t.category}: {fnames}" if fnames else t.category
                    items.append(f"#{t.turn_id} ~{tok:,}t [{detail}]")
                trigger = int(self.pressure_at * 100)
                lines.append(
                    "Evictable turns (context_evict turn_ids/files): " + "; ".join(items)
                    + f" — auto-compaction runs at {trigger}%; an eviction is refused unless what it frees "
                    "pays back the history it rebills"
                )
        return lines

    @staticmethod
    def _largest_remainder(values: list[float], target: int) -> list[int]:
        """Round *values* to ints summing to exactly *target* (largest-remainder).

        Keeps displayed breakdowns internally consistent: the parts always add
        up to the headline rather than drifting by a rounding unit.
        """
        out = [int(x) for x in values]
        remainder = target - sum(out)
        if remainder > 0 and values:
            order = sorted(range(len(values)), key=lambda i: values[i] - out[i], reverse=True)
            for i in order[:remainder]:
                out[i] += 1
        return out

    def _reconciled_costs(self, total: int) -> list[int]:
        """Per-turn token costs scaled so they sum *exactly* to ``total``.

        ``token_cost`` is a cheap local estimate used for eviction ordering; the
        headline total may come from a provider-side counter. Normalizing the
        displayed breakdown to the headline keeps the report internally
        consistent (rows, category bars and the tool table all sum to the total
        shown) without an API call per turn.
        """
        live = [t for t in self.turns if not t.evicted]
        raw = sum(t.token_cost for t in live)
        if not live or raw <= 0 or total <= 0:
            return [0] * len(live)
        exact = [t.token_cost * total / raw for t in live]
        return self._largest_remainder(exact, total)

    def get_context_report(self, messages: list[dict[str, Any]]) -> str:
        self.index_turns(messages)
        usage = self.context_usage(messages)
        current = usage.used
        live = [t for t in self.turns if not t.evicted]
        reconciled = dict(zip((t.turn_id for t in live), self._reconciled_costs(current), strict=True))

        lines = [
            f"Context: {usage.short()}",
            f"  usable {usage.usable:,} · reserved output {usage.reserved:,} · hard limit "
            f"{usage.window:,} · compaction budget {usage.compaction:,}",
            f"Turns: {len(self.turns)} ({len(self.turns) - len(live)} evicted)",
        ]
        active = self.active_efforts()
        if active:
            lines.append("Efforts: " + ", ".join(f"{e.name}({len(e.pinned_files)} files pinned)" for e in active))
        lines += [
            "",
            f"{'':2s}{'ID':>3}  {'Tokens':>8}  {'Score':>5}  {'Cat':<12}  {'Files':<20}  Summary",
            f"{'':2s}{'':->3}  {'':->8}  {'':->5}  {'':->12}  {'':->20}  {'':->40}",
        ]
        for turn in self.turns:
            score = self.score_turn(turn)
            flag = "x " if turn.evicted else ("P " if score >= 1.0 else "  ")
            tok = turn.token_cost if turn.evicted else reconciled.get(turn.turn_id, 0)
            files_str = ", ".join(Path(f).name for f in turn.file_paths[:3]) if turn.file_paths else ""
            if len(turn.file_paths) > 3:
                files_str += f" +{len(turn.file_paths) - 3}"
            lines.append(
                f"{flag}{turn.turn_id:>3}  {tok:>8,}  {score:>5.2f}  {turn.category:<12}  "
                f"{files_str:<20}  {turn.summary[:50]}"
            )

        if live and current > 0:
            cat_tokens: dict[str, int] = {}
            for turn in live:
                cat_tokens[turn.category] = cat_tokens.get(turn.category, 0) + reconciled.get(turn.turn_id, 0)
            lines.append("")
            lines.append("Token distribution by category:")
            bar_width = 30
            for cat, tok in sorted(cat_tokens.items(), key=lambda x: x[1], reverse=True):
                filled = int(bar_width * tok / current)
                bar = "█" * filled + "░" * (bar_width - filled)
                lines.append(f"  {cat:<14} [{bar}] {tok:>8,}  ({tok / current * 100:.1f}%)")

            tool_shares: list[tuple[str, float]] = []
            for turn in live:
                names = list(dict.fromkeys(turn.tool_names))
                if not names:
                    continue
                share = reconciled.get(turn.turn_id, 0) / len(names)
                tool_shares.extend((tname, share) for tname in names)
            if tool_shares:
                # Round the shares so the table sums to the same total as the
                # rows (never exceeding it); a per-tool round() could drift up.
                share_total = min(current, int(round(sum(s for _, s in tool_shares))))
                ints = self._largest_remainder([s for _, s in tool_shares], share_total)
                tool_tokens: dict[str, int] = {}
                for (tname, _), val in zip(tool_shares, ints, strict=True):
                    tool_tokens[tname] = tool_tokens.get(tname, 0) + val
                lines.append("")
                lines.append("Top tools by associated token cost (each turn split across its tools):")
                top_tools = sorted(tool_tokens.items(), key=lambda x: x[1], reverse=True)[:8]
                for tname, tok in top_tools:
                    lines.append(f"  {tname:<28} {tok:>8,} tokens")

        if usage.counter != "exact":
            lines.append("")
            lines.append(
                "Note: total is a local estimate (no provider-side counter); per-turn and "
                "per-tool figures are normalized to that total."
            )
        return "\n".join(lines)

    @staticmethod
    def _has_text(content: Any) -> bool:
        if isinstance(content, str):
            return True
        if isinstance(content, list):
            return any(isinstance(b, dict) and b.get("type") == "text" for b in content)
        return False

    @staticmethod
    def _has_tool_result(content: Any) -> bool:
        if isinstance(content, list):
            return any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
        return False

    @classmethod
    def _is_turn_start(cls, msg: Any) -> bool:
        """True for a new user instruction, never a tool_result continuation.

        Mid-run user steering and background job notices append a ``text`` block
        alongside ``tool_result`` blocks in the same user message. Treating that
        message as a new turn boundary splits the preceding ``assistant(tool_use)``
        from its ``tool_result`` across two turns, so evicting either half breaks
        pairing.
        """
        if not isinstance(msg, dict) or msg.get("role") != "user":
            return False
        if cls._is_evicted_ack_msg(msg):
            return False
        content = msg.get("content", [])
        return cls._has_text(content) and not cls._has_tool_result(content)

    @staticmethod
    def _extract_tool_names(messages: list[dict[str, Any]]) -> list[str]:
        names: list[str] = []
        for msg in messages:
            for block in msg.get("content") or []:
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

        if first_text.startswith(("[COMPACTION CONTEXT]", "[CRASHOVER")):
            return "compaction"

        if first_text.startswith("[FOCUS TASK]"):
            return "planning"

        if not tool_names:
            first_lower = first_text.lower()
            if any(kw in first_lower for kw in ("backend", "model", "package", "provider", "geo", "region")):
                return "config"
            return "instruction"

        _CONFIG_TOOLS = {"set_system", "memory"}
        if any(t in _CONFIG_TOOLS for t in tool_names):
            return "config"

        _PLANNING_TOOLS = {"task_create", "task_update", "compact"}
        if any(t in _PLANNING_TOOLS for t in tool_names):
            return "planning"

        has_error = False
        for msg in messages:
            for block in msg.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    txt = block.get("content", "")
                    if isinstance(txt, str) and txt.startswith("Error"):
                        has_error = True

        read_tools = {"str_replace_based_edit_tool", "multi_file_read", "file_overview", "search_files"}
        if all(t in read_tools for t in tool_names):
            view_only = True
            for msg in messages:
                for block in msg.get("content") or []:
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
            for block in msg.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                inp = block.get("input", {}) or {}
                if name == "str_replace_based_edit_tool":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "multi_file_read":
                    for f in inp.get("files") or []:
                        if not isinstance(f, dict):
                            continue
                        p = f.get("path", "")
                        if p:
                            paths.append(p)
                elif name == "multi_file_edit":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                    for e in inp.get("edits") or []:
                        if not isinstance(e, dict):
                            continue
                        ep = e.get("path", "")
                        if ep:
                            paths.append(ep)
                elif name == "file_overview":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "evict_file":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "context_evict":
                    for fp in inp.get("files") or []:
                        if isinstance(fp, str) and fp:
                            paths.append(fp)
                elif name == "search_files":
                    p = inp.get("path", "")
                    if p and p != ".":
                        paths.append(p)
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
            head = first_text.strip()
            return f"{head} [tools: {tools_str}]" if head else f"[tools: {tools_str}]"
        return first_text.strip()
