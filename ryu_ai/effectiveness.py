"""Measure how effective the model is *under this harness*, in numbers.

The question this answers is deliberately narrow. Not "is the model good" —
that is a benchmark question, and ryu has n=1 evidence for it. This answers
"is the harness getting good work out of the model it has", which is the only
question a harness can act on.

Why the existing instruments are not enough
-------------------------------------------
``toolstats`` measures tool *selection* (bypass, composition, regret).
``evalcli`` measures whether the loop still *functions* (7 pass/fail
scenarios). Neither says whether a session produced useful work, and neither
can be compared across harness versions because neither emits a stable number.

What is measured here
---------------------
Every metric is a ratio or a rate over an explicit window, computed from two
artifacts that already exist:

* ``.ryu/audit.log`` — one record per tool call (which tool, error or not,
  which capabilities the tool set offered);
* ``.ryu/trace/*.jsonl`` — one record per API call (tokens, cache tokens,
  duration, stop reason, cost), joined to the audit log by session id.

The metrics, and why each one is here
-------------------------------------
``cache_hit_rate``
    ``cache_read / (cache_read + input)``. This is the harness's headline
    health number: contiguous-prefix eviction, stable system prompts and
    per-project bundles all exist to keep the prompt prefix byte-identical
    between calls. A cache hit is the difference between paying for the whole
    conversation every turn and paying for the delta. Nothing else in the
    codebase measures whether that is actually working.

``tool_error_rate``
    Failed tool calls over total. Harness friction the model did not cause:
    unknown tools, bad argument shapes, permission denials, sandbox refusals.

``bypass_rate``
    Reuse of ``toolstats``' segment classifier: of the calls that had a
    specialist available, how many went through ``bash`` anyway. A harness
    that offers ``search_files`` and is answered with ``grep`` is paying for a
    tool the model ignores.

``tokens_per_tool_call``
    Context cost of getting one thing done. Rises when the model re-reads,
    re-explores or narrates; falls when it converges.

``tool_calls_per_turn``
    How much work one API round-trip buys. Low means the model is thinking
    out loud a turn at a time.

``truncation_rate``
    Share of calls that stopped on ``max_tokens``. Any value above zero is a
    harness defect — the reply budget is too small for the model's output.

``context_pressure``
    Peak prompt size against the session's advertised window. Near 1.0 means
    eviction was doing heavy lifting; sustained 1.0 means the model was
    working from a truncated view.

``cost`` and ``latency``
    From trace, when the backend reports them. Reported but never scored:
    they are dominated by provider pricing, not by the harness.

The composite
-------------
:func:`composite` is a weighted sum of the five ratios above, with the weights
exported as :data:`WEIGHTS` and printed in every report. It exists to rank two
harness configurations, not to be quoted as a grade. A component that could
not be measured is excluded from the sum and the remaining weights are
renormalised rather than defaulting to zero — an unmeasurable axis must not be
scored as a failure.

When the loop closes, and when it cannot
---------------------------------------
This measures behaviour that has already been *logged*. A harness change
therefore shows up in the score only after sessions have run against it, so
the loop is: change, use the harness, re-measure, diff. It cannot score a
change in the same breath as making it, and a same-day diff over an unchanged
window will read flat — that is the tool working, not the tool failing.

For a change that must be scored *before* spending real sessions on it, use
``bench/harness_ab.py`` instead: it replays a pinned instance set across
harness configurations with the model fixed, which costs live model calls.
The two answer the same question at different prices — this one from history,
that one from an experiment.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .toolstats import Record, Window, bypass_table, filter_origin, load_records, make_window

__all__ = [
    "WEIGHTS",
    "Effectiveness",
    "collect",
    "composite",
    "render",
    "main",
]

#: Composite weights. Positive = higher is better. Exported so a report can
#: state its own formula rather than hiding it in a function body.
WEIGHTS: dict[str, float] = {
    "cache_hit_rate": 0.30,
    "success_rate": 0.25,
    "specialist_rate": 0.20,
    "convergence": 0.15,
    "headroom": 0.10,
}


@dataclass
class SessionMetrics:
    """One trace file's worth of API-call behaviour."""

    session: str
    backend: str = ""
    model: str = ""
    max_context: int = 0
    api_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float = 0.0
    durations: list[float] = field(default_factory=list)
    stop_reasons: dict[str, int] = field(default_factory=dict)
    peak_prompt: int = 0
    #: Calls whose prompt exceeded the advertised window. Impossible as a real
    #: request, so it means either a stale ``max_context`` in the trace or a
    #: backend that reports cumulative rather than per-request input. Counted
    #: rather than silently inflating the pressure ratio.
    over_window_calls: int = 0
    #: ``miss_cause`` counts from api_call records (see :mod:`cache_attrib`).
    miss_causes: dict[str, int] = field(default_factory=dict)
    #: Rounds (tool_call runs between api_calls) and those with exactly one
    #: call, by tool: each single-call round re-bills the whole window.
    tool_rounds: int = 0
    single_call_rounds: dict[str, int] = field(default_factory=dict)
    first_ts: str = ""
    last_ts: str = ""

    @property
    def prompt_tokens(self) -> int:
        """Everything sent: uncached input plus both cache directions."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        if self.prompt_tokens <= 0:
            return None
        return self.cache_read_tokens / self.prompt_tokens

    @property
    def context_pressure(self) -> float | None:
        """Peak prompt as a fraction of the window, clamped to [0, 1].

        Clamped because the ratio is a fraction of a window it cannot exceed:
        a value above 1.0 can only come from a stale ``max_context`` or from a
        backend reporting cumulative input (Anthropic's own protocol reports
        per-request, but a compat shim need not). Those calls are counted in
        :attr:`over_window_calls` instead of being allowed to inflate this.
        """
        if self.max_context <= 0 or self.peak_prompt <= 0:
            return None
        return min(1.0, self.peak_prompt / self.max_context)

    @property
    def truncation_rate(self) -> float | None:
        if not self.api_calls:
            return None
        return self.stop_reasons.get("max_tokens", 0) / self.api_calls


def _int(v: Any) -> int:
    """``int(v)``, or 0 for a missing or malformed trace field."""
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _load_trace(path: Path) -> SessionMetrics | None:
    """Parse one trace file. Returns None for an empty/unreadable file."""
    if not path.exists():
        return None
    m = SessionMetrics(session=path.stem.removeprefix("session_"))
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    run: list[str] = []

    def _close_round() -> None:
        if run:
            m.tool_rounds += 1
            if len(run) == 1:
                m.single_call_rounds[run[0]] = m.single_call_rounds.get(run[0], 0) + 1
            run.clear()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        kind = rec.get("kind")
        if kind == "tool_call":
            run.append(str(rec.get("name") or "?"))
            continue
        if kind == "api_call":
            _close_round()
        if kind == "session_start":
            m.backend = str(rec.get("backend") or m.backend)
            m.model = str(rec.get("model") or m.model)
            m.max_context = _int(rec.get("max_context")) or m.max_context
        elif kind == "api_call":
            ts = str(rec.get("ts") or "")
            if ts:
                m.first_ts = m.first_ts or ts
                m.last_ts = ts
            m.api_calls += 1
            m.input_tokens += _int(rec.get("input_tokens"))
            m.output_tokens += _int(rec.get("output_tokens"))
            m.cache_read_tokens += _int(rec.get("cache_read_tokens"))
            m.cache_write_tokens += _int(rec.get("cache_write_tokens"))
            try:
                m.cost += float(rec.get("cost") or 0.0)
            except (TypeError, ValueError):
                pass
            dur = rec.get("duration_s")
            if isinstance(dur, (int, float)):
                m.durations.append(float(dur))
            stop = str(rec.get("stop_reason") or "unknown")
            m.stop_reasons[stop] = m.stop_reasons.get(stop, 0) + 1
            cause = rec.get("miss_cause")
            if cause:
                m.miss_causes[str(cause)] = m.miss_causes.get(str(cause), 0) + 1
            prompt = (
                _int(rec.get("input_tokens"))
                + _int(rec.get("cache_read_tokens"))
                + _int(rec.get("cache_write_tokens"))
            )
            if m.max_context > 0 and prompt > m.max_context:
                m.over_window_calls += 1
            else:
                m.peak_prompt = max(m.peak_prompt, prompt)
    _close_round()
    return m if m.api_calls else None


@dataclass
class Recovery:
    """Tallies of the failure/recovery trace kinds, counted straight from fields.

    Kept apart from :class:`SessionMetrics` so the existing per-session numbers
    (and therefore the composite) cannot move, and windowed per record by its
    own ``ts``: a session whose every request failed has no ``api_call`` record
    at all, and is exactly the session a soak needs counted.
    """

    api_errors: int = 0
    api_errors_by_status: dict[str, int] = field(default_factory=dict)
    api_errors_transient: int = 0
    api_retries: int = 0
    retry_wait_s: float = 0.0
    free_failovers: int = 0
    failovers_by_outcome: dict[str, int] = field(default_factory=dict)
    free_model_cooldowns: int = 0
    cooldowns_by_model: dict[str, int] = field(default_factory=dict)
    free_exhausted_wait: int = 0
    free_exhausted_stop: int = 0

    def add(self, rec: dict[str, Any]) -> None:
        kind = rec.get("kind")
        if kind == "api_error":
            self.api_errors += 1
            status = rec.get("status_code")
            key = "none" if status is None else str(status)
            self.api_errors_by_status[key] = self.api_errors_by_status.get(key, 0) + 1
            if rec.get("transient") is True:
                self.api_errors_transient += 1
        elif kind == "api_retry":
            self.api_retries += 1
            wait = rec.get("wait_s")
            if isinstance(wait, (int, float)):
                self.retry_wait_s += float(wait)
        elif kind == "free_failover":
            self.free_failovers += 1
            outcome = str(rec.get("outcome") or "unknown")
            self.failovers_by_outcome[outcome] = self.failovers_by_outcome.get(outcome, 0) + 1
        elif kind == "free_model_cooldown":
            self.free_model_cooldowns += 1
            model = str(rec.get("model") or "unknown")
            self.cooldowns_by_model[model] = self.cooldowns_by_model.get(model, 0) + 1
        elif kind == "free_exhausted":
            if rec.get("action") == "wait":
                self.free_exhausted_wait += 1
            elif rec.get("action") == "stop":
                self.free_exhausted_stop += 1

    def as_dict(self, api_calls: int) -> dict[str, Any]:
        requests = api_calls + self.api_errors
        return {
            "api_errors": self.api_errors,
            "api_error_rate": self.api_errors / requests if requests else None,
            "api_errors_by_status": dict(sorted(self.api_errors_by_status.items())),
            "api_errors_transient": self.api_errors_transient,
            "api_retries": self.api_retries,
            "retry_wait_s": round(self.retry_wait_s, 3),
            "free_failovers": self.free_failovers,
            "failovers_by_outcome": dict(sorted(self.failovers_by_outcome.items())),
            "free_model_cooldowns": self.free_model_cooldowns,
            "cooldowns_by_model": dict(sorted(self.cooldowns_by_model.items())),
            "free_exhausted_wait": self.free_exhausted_wait,
            "free_exhausted_stop": self.free_exhausted_stop,
        }


_RECOVERY_KINDS = frozenset({"api_error", "api_retry", "free_failover", "free_model_cooldown", "free_exhausted"})


def _load_recovery(path: Path, window: Window | None, into: Recovery) -> None:
    """Add one trace file's in-window recovery records to *into*."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return
    windowed = window is not None and (window.start is not None or window.end is not None)
    for line in lines:
        if '"kind"' not in line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict) or rec.get("kind") not in _RECOVERY_KINDS:
            continue
        if windowed:
            try:
                at = datetime.fromisoformat(str(rec.get("ts") or ""))
            except ValueError:
                at = None
            if at is not None and at.tzinfo is None:
                at = at.replace(tzinfo=timezone.utc)
            # Undated records are kept, matching the session rule above.
            if at is not None and window is not None and not window.contains(at):
                continue
        into.add(rec)


def _session_in_window(m: SessionMetrics, window: Window) -> bool:
    """True when a trace session's call times overlap *window*."""
    stamps = [ts for ts in (m.first_ts, m.last_ts) if ts]
    if not stamps:
        return True
    lo = window.start.timestamp() if window.start else None
    hi = window.end.timestamp() if window.end else None
    for ts in stamps:
        try:
            at = datetime.fromisoformat(ts).timestamp()
        except ValueError:
            return True
        if (lo is None or at >= lo) and (hi is None or at <= hi):
            return True
    return False


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


@dataclass
class Effectiveness:
    """Everything :func:`composite` and :func:`render` need, already measured."""

    window_label: str = ""
    sessions: list[SessionMetrics] = field(default_factory=list)
    #: One BypassRow per capability, from toolstats' segment classifier.
    bypass_rows: list = field(default_factory=list)
    window: Window | None = None
    # Counted, not inferred, so a missing artifact is visible in the report.
    trace_files_seen: int = 0
    audit_records: int = 0
    audit_corrupt: int = 0
    recovery: Recovery = field(default_factory=Recovery)

    @property
    def miss_causes(self) -> dict[str, int]:
        """Cache-miss counts by cause, history offsets folded together."""
        out: dict[str, int] = {}
        for s in self.sessions:
            for cause, n in s.miss_causes.items():
                key = cause.split("@", 1)[0]
                out[key] = out.get(key, 0) + n
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))

    @property
    def single_call_round_rate(self) -> float | None:
        rounds = sum(s.tool_rounds for s in self.sessions)
        if not rounds:
            return None
        return sum(sum(s.single_call_rounds.values()) for s in self.sessions) / rounds

    @property
    def single_call_rounds(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.sessions:
            for tool, n in s.single_call_rounds.items():
                out[tool] = out.get(tool, 0) + n
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))

    # -- halves ---------------------------------------------------------

    @property
    def api_calls(self) -> int:
        return sum(s.api_calls for s in self.sessions)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.sessions)

    @property
    def prompt_tokens(self) -> int:
        return sum(s.prompt_tokens for s in self.sessions)

    @property
    def cost(self) -> float | None:
        """Reported spend, or ``None`` when the backend never priced a call."""
        if not any(s.cost for s in self.sessions):
            return None
        return sum(s.cost for s in self.sessions)

    def _rate(self, num: float, den: float) -> float | None:
        return (num / den) if den else None

    @property
    def cache_hit_rate(self) -> float | None:
        """Share of prompt tokens served from cache, or ``None`` when unknown.

        ``None`` rather than 0.0 when no session recorded a cache token in
        either direction: several backends and compat shims never populate
        these fields, and reporting an unmeasured axis as a 0% hit rate would
        read as a catastrophic regression that no code change could fix.
        """
        if not any(s.cache_read_tokens or s.cache_write_tokens for s in self.sessions):
            return None
        total = self.prompt_tokens
        return self._rate(sum(s.cache_read_tokens for s in self.sessions), total)

    @property
    def truncation_rate(self) -> float | None:
        calls = self.api_calls
        trunc = sum(s.stop_reasons.get("max_tokens", 0) for s in self.sessions)
        return self._rate(trunc, calls)

    @property
    def tool_error_rate(self) -> float | None:
        errors = sum(1 for r in self._audit_records if r.error)
        return self._rate(errors, len(self._audit_records))

    @property
    def bypass_rate(self) -> float | None:
        """Share of specialist-capable segments that went through bash anyway."""
        bash = sum(r.bypass_segments for r in self.bypass_rows)
        total = sum(r.total for r in self.bypass_rows)
        return self._rate(bash, total)

    @property
    def tokens_per_tool_call(self) -> float | None:
        """Median prompt tokens per tool call, over sessions present in BOTH.

        Per session, then median. A pooled total divides one long session's
        tokens by another session's call count — a ratio of two different
        things — and it is dominated by whichever session happened to be
        largest (it read 91k while the median session was an order of
        magnitude cheaper). Dividing within a session is a real per-action
        cost; taking the median keeps one giant session from defining it.
        """
        rates = []
        for sess in self.joined_sessions:
            calls = sum(1 for r in self._audit_records if r.session == sess.session)
            if calls and sess.prompt_tokens:
                rates.append(sess.prompt_tokens / calls)
        if not rates:
            return None
        return _median(rates)

    @property
    def tool_calls_per_turn(self) -> float | None:
        calls = len(self.joined_audit)
        turns = sum(s.api_calls for s in self.joined_sessions)
        return self._rate(calls, turns)

    @property
    def joined_sessions(self) -> list[SessionMetrics]:
        """Trace sessions that also have audit records in this window."""
        return [s for s in self.sessions if s.session in self._joined_ids]

    @property
    def joined_audit(self) -> list[Record]:
        return [r for r in self._audit_records if r.session in self._joined_ids]

    @property
    def joined_prompt_tokens(self) -> int:
        return sum(s.prompt_tokens for s in self.joined_sessions)

    @property
    def context_pressure(self) -> float | None:
        """Median peak prompt pressure across sessions.

        Median, not max: one pathological session (a compaction test, a
        deliberately huge read) pins a single session at 1.0 while the median
        sits near 0.26. Aggregating with max made this component 0.000 for
        every configuration ever measured, which is a constant, not a metric.
        """
        vals = [s.context_pressure for s in self.sessions if s.context_pressure is not None]
        if not vals:
            return None
        return _median(vals)

    @property
    def worst_context_pressure(self) -> float | None:
        vals = [s.context_pressure for s in self.sessions if s.context_pressure is not None]
        return max(vals) if vals else None

    @property
    def p50_latency(self) -> float | None:
        return _percentile([d for s in self.sessions for d in s.durations], 0.5)

    @property
    def p95_latency(self) -> float | None:
        return _percentile([d for s in self.sessions for d in s.durations], 0.95)

    @property
    def models(self) -> list[str]:
        seen: dict[str, None] = {}
        for s in self.sessions:
            if s.model:
                seen.setdefault(f"{s.backend}/{s.model}", None)
        return list(seen)

    #: Raw audit records for the window, set by :func:`collect`. Kept out of
    #: the public fields because nothing downstream should iterate them twice.
    _audit_records: list[Record] = field(default_factory=list, repr=False)
    #: Session ids present in BOTH artifacts. Set by :func:`collect`; derived
    #: metrics that mix tokens and tool calls must use only these.
    _joined_ids: set[str] = field(default_factory=set, repr=False)

    # -- derived ratios used by the composite ----------------------------

    @property
    def success_rate(self) -> float | None:
        rate = self.tool_error_rate
        return None if rate is None else 1.0 - rate

    @property
    def specialist_rate(self) -> float | None:
        rate = self.bypass_rate
        return None if rate is None else 1.0 - rate

    @property
    def convergence(self) -> float | None:
        """Context cost per action, on a smooth decay rather than a cliff.

        ``exp(-cost/50k)``: 1.0 at zero cost, ~0.37 at the 50k reference,
        ~0.14 at 100k. A linear ``1 - cost/50k`` clamped at zero turned every
        configuration above 50k into exactly 0.0 -- the measurements sat at
        51.7k and 88k and both scored the same, so the component could not
        distinguish the good half of the range. It never reaches 0, so a
        regression is always visible as a smaller number.
        """
        cost = self.tokens_per_tool_call
        if cost is None:
            return None
        return math.exp(-cost / 50_000)

    @property
    def headroom(self) -> float | None:
        """1.0 when prompts stayed well inside the window, 0.0 when pinned."""
        pressure = self.context_pressure
        return None if pressure is None else max(0.0, min(1.0, 1.0 - pressure))


def composite(e: Effectiveness) -> tuple[float, dict[str, float | None]]:
    """Weighted score in [0, 1] plus the components it was built from.

    Components that could not be measured are dropped and the remaining
    weights renormalised. Scoring a missing axis as zero would make every
    harness change look like a regression the first time a trace file went
    missing.
    """
    parts = {
        "cache_hit_rate": e.cache_hit_rate,
        "success_rate": e.success_rate,
        "specialist_rate": e.specialist_rate,
        "convergence": e.convergence,
        "headroom": e.headroom,
    }
    used = {k: v for k, v in parts.items() if v is not None}
    total_w = sum(WEIGHTS[k] for k in used)
    if not used or total_w <= 0:
        return 0.0, parts
    score = sum(WEIGHTS[k] * v for k, v in used.items()) / total_w
    return round(score, 4), parts


def collect(
    *,
    audit_path: str | Path | None = None,
    trace_dir: str | Path | None = None,
    days: int | None = 7,
    origin: str | None = "live",
) -> Effectiveness:
    """Measure the harness over an explicit window of existing artifacts.

    ``origin`` defaults to ``live`` because the audit log commingles real
    sessions with test fixtures, and a rate that includes fixtures is not a
    measurement of the model.
    """
    root = Path.cwd() / ".ryu"
    audit_path = Path(audit_path) if audit_path else root / "audit.log"
    trace_dir = Path(trace_dir) if trace_dir else root / "trace"

    records, report = load_records(audit_path)
    records, _dropped = filter_origin(records, origin)
    window = make_window(days, records)
    in_window = [r for r in records if window.contains(r.ts)]

    sessions: list[SessionMetrics] = []
    recovery = Recovery()
    seen = 0
    if trace_dir.is_dir():
        for path in sorted(trace_dir.glob("session_*.jsonl")):
            seen += 1
            m = _load_trace(path)
            if m is not None:
                sessions.append(m)
            _load_recovery(path, window, recovery)
    sessions.sort(key=lambda s: s.session)

    # Align the two halves. Trace files accumulate for months while the audit
    # window is days, so loading every trace file measures a different period
    # from the tool-call metrics and makes per-call token figures meaningless.
    # A session belongs to the window when its calls fall inside it; sessions
    # with no timestamps are kept, since excluding them would silently drop a
    # whole backend's data.
    if window.start is not None or window.end is not None:
        sessions = [s for s in sessions if _session_in_window(s, window)]

    e = Effectiveness(
        window_label=window.label,
        sessions=sessions,
        window=window,
        trace_files_seen=seen,
        audit_records=len(in_window),
        audit_corrupt=report.corrupt,
        recovery=recovery,
    )
    e._audit_records = in_window
    trace_ids = {s.session for s in sessions}
    # Either side may be missing a session (a trace that never wrote an audit
    # record, or the reverse); only the intersection supports a ratio.
    e._joined_ids = trace_ids & {r.session for r in in_window if r.session}
    try:
        e.bypass_rows = bypass_table(in_window, window)
    except Exception:
        e.bypass_rows = []
    return e


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render(e: Effectiveness) -> str:
    """Human report. Every line states its own unit and window."""
    score, parts = composite(e)
    out: list[str] = []
    out.append(f"# harness effectiveness — window: {e.window_label}")
    out.append(
        f"  audit: {e.audit_records:,} live tool calls"
        + (f" ({e.audit_corrupt} corrupt line(s) skipped)" if e.audit_corrupt else "")
    )
    out.append(f"  trace: {len(e.sessions)} session(s) with API calls, {e.trace_files_seen} file(s) seen")
    out.append(f"  model: {', '.join(e.models) or 'n/a'}")
    out.append("")
    out.append("## headline")
    out.append(
        f"  composite           {score:.3f}   (weights: " + ", ".join(f"{k}={v}" for k, v in WEIGHTS.items()) + ")"
    )
    out.append("")
    out.append("## components")
    rows = [
        ("cache_hit_rate", e.cache_hit_rate, _pct),
        ("success_rate", e.success_rate, _pct),
        ("specialist_rate", e.specialist_rate, _pct),
        ("convergence", e.convergence, lambda v: _fmt(v)),
        ("headroom", e.headroom, lambda v: _fmt(v)),
    ]
    for name, value, fmt in rows:
        out.append(f"  {name:18} {fmt(value):>8}")
    out.append("")
    out.append("## raw")
    raw = [
        ("api calls", f"{e.api_calls:,}"),
        ("tool calls", f"{len(e._audit_records):,}"),
        ("tool error rate", _pct(e.tool_error_rate)),
        ("bypass rate", _pct(e.bypass_rate)),
        ("tool calls / turn", _fmt(e.tool_calls_per_turn, 2)),
        ("single-call rounds", _pct(e.single_call_round_rate)),
        ("  by tool", ", ".join(f"{k}={v}" for k, v in list(e.single_call_rounds.items())[:5]) or "-"),
        ("prompt tok / tool call", _fmt(e.tokens_per_tool_call, 0)),
        ("prompt tokens", f"{e.prompt_tokens:,}"),
        ("output tokens", f"{e.output_tokens:,}"),
        ("truncation rate", _pct(e.truncation_rate)),
        ("context pressure (median)", _fmt(e.context_pressure)),
        ("context pressure (worst)", _fmt(e.worst_context_pressure)),
        ("latency p50 / p95", f"{_fmt(e.p50_latency, 2)}s / {_fmt(e.p95_latency, 2)}s"),
        ("cost", "n/a" if e.cost is None else f"${e.cost:,.4f}"),
    ]
    for label, cell in raw:
        out.append(f"  {label:24} {cell:>10}")
    out.extend(_render_recovery(e))
    out.extend(_render_cache_misses(e))
    out.extend(_advice(e))
    return "\n".join(out)


def _render_cache_misses(e: Effectiveness) -> list[str]:
    causes = e.miss_causes
    if not causes:
        return []
    out = ["", f"## cache misses ({sum(causes.values()):,} calls read <50% from cache)"]
    for cause, n in causes.items():
        out.append(f"  {cause:24} {n:>10,}")
    return out


def _render_recovery(e: Effectiveness) -> list[str]:
    r = e.recovery.as_dict(e.api_calls)

    def _breakdown(d: dict[str, int]) -> str:
        return ", ".join(f"{k}={v}" for k, v in d.items()) or "-"

    rows = [
        ("api errors", f"{r['api_errors']:,}"),
        ("api error rate", _pct(r["api_error_rate"]) + " of requests"),
        ("  by status", _breakdown(r["api_errors_by_status"])),
        ("  transient", f"{r['api_errors_transient']:,}"),
        ("retries (backoff)", f"{r['api_retries']:,} ({r['retry_wait_s']:.1f}s waited)"),
        ("free failovers", f"{r['free_failovers']:,}"),
        ("  by outcome", _breakdown(r["failovers_by_outcome"])),
        ("free model cooldowns", f"{r['free_model_cooldowns']:,}"),
        ("  by model", _breakdown(r["cooldowns_by_model"])),
        ("free exhausted", f"wait={r['free_exhausted_wait']} stop={r['free_exhausted_stop']}"),
    ]
    return ["", "## recovery", *(f"  {label:24} {value}" for label, value in rows)]


def _advice(e: Effectiveness) -> list[str]:
    """Concrete next actions, each tied to the number that triggered it.

    This is the loop-closing half: a measurement that does not say what to do
    next just becomes another dashboard nobody reads.
    """
    tips: list[str] = []
    if e.cache_hit_rate is not None and e.cache_hit_rate < 0.5:
        tips.append(
            f"  cache hit {_pct(e.cache_hit_rate)} (< 50%): the prompt prefix is not stable. "
            "Check for per-turn system-prompt churn and that eviction stays contiguous."
        )
    if e.truncation_rate:
        tips.append(
            f"  truncation {_pct(e.truncation_rate)} (> 0): replies are hitting max_tokens. "
            "Raise max_response_token_count or require terser output."
        )
    if e.bypass_rate is not None and e.bypass_rate > 0.5:
        tips.append(
            f"  bypass {_pct(e.bypass_rate)} (> 50%): specialists are offered and ignored. "
            "Run `ryu-toolstats` for the per-capability breakdown."
        )
    if e.tool_error_rate is not None and e.tool_error_rate > 0.1:
        tips.append(
            f"  tool error {_pct(e.tool_error_rate)} (> 10%): argument shapes or tool names are failing. "
            "Inspect `error: true` records in the audit log."
        )
    if e.context_pressure is not None and e.context_pressure > 0.9:
        tips.append(
            f"  context pressure {_fmt(e.context_pressure, 2)} (> 0.90): sessions are running pinned "
            "against the window; eviction is doing the work. Prefer narrower reads."
        )
    cost = e.tokens_per_tool_call
    if cost is not None and cost > 30_000:
        tips.append(
            f"  {cost:,.0f} prompt tokens per tool call (> 30k): each action is paying for a large "
            "context. Check for re-reads and for tool results that should be stubbed."
        )
    if not tips:
        tips.append("  no component is outside its guidance band — record this as a baseline and diff against it.")
    return ["", "## next", *tips]


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="ryu-effectiveness",
        description="Quantitative effectiveness of the model under this harness.",
    )
    parser.add_argument("--days", type=int, default=7, help="window size, anchored at the newest record")
    parser.add_argument("--all-time", action="store_true", help="disable windowing (states so explicitly)")
    parser.add_argument("--audit", default=None, help="path to audit.log")
    parser.add_argument("--trace-dir", default=None, help="path to the trace directory")
    parser.add_argument(
        "--origin",
        default="live",
        choices=("live", "test", "all"),
        help="audit origin filter (default: live, since fixtures are not the model)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output for baselines")
    parser.add_argument("--save-baseline", default=None, help="write the JSON to this path")
    parser.add_argument("--baseline", default=None, help="compare against a saved JSON baseline")
    parser.add_argument(
        "--file-tasks",
        action="store_true",
        help="with --baseline: file one task per regressed component into .ryu/tasks (deduplicated)",
    )
    parser.add_argument(
        "--regression-threshold",
        type=float,
        default=REGRESSION_THRESHOLD,
        help="absolute component drop that counts as a regression",
    )
    parser.add_argument("--project-root", default=None, help="where .ryu/tasks lives (default: cwd)")
    args = parser.parse_args(argv)

    e = collect(
        audit_path=args.audit,
        trace_dir=args.trace_dir,
        days=None if args.all_time else args.days,
        origin=None if args.origin == "all" else args.origin,
    )
    score, parts = composite(e)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": e.window_label,
        "composite": score,
        "components": parts,
        "weights": WEIGHTS,
        "raw": {
            "api_calls": e.api_calls,
            "tool_calls": len(e._audit_records),
            "tool_error_rate": e.tool_error_rate,
            "bypass_rate": e.bypass_rate,
            "truncation_rate": e.truncation_rate,
            "tool_calls_per_turn": e.tool_calls_per_turn,
            "tokens_per_tool_call": e.tokens_per_tool_call,
            "cache_hit_rate": e.cache_hit_rate,
            "context_pressure": e.context_pressure,
            "prompt_tokens": e.prompt_tokens,
            "output_tokens": e.output_tokens,
            "cost": e.cost,
            "recovery": e.recovery.as_dict(e.api_calls),
            "miss_causes": e.miss_causes,
            "single_call_round_rate": e.single_call_round_rate,
            "single_call_rounds": e.single_call_rounds,
        },
        "models": e.models,
    }

    if args.save_baseline:
        Path(args.save_baseline).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"baseline written to {args.save_baseline}")
    if args.baseline:
        try:
            old = json.loads(Path(args.baseline).read_text())
        except Exception as exc:
            print(f"could not read baseline {args.baseline}: {exc}")
            return 2
        print(f"baseline: {args.baseline} ({old.get('generated_at', 'undated')})")
        print(_diff_report(old, payload))
        if args.file_tasks:
            filed = file_regression_tasks(
                old,
                payload,
                _advice(e),
                root=Path(args.project_root) if args.project_root else None,
                threshold=args.regression_threshold,
            )
            for tid, comp in filed:
                print(f"filed task {tid}: {comp} regression")
            if not filed:
                print("no new regression tasks")
        if args.json:
            print(json.dumps(payload, indent=1))
        return 0
    if args.json:
        print(json.dumps(payload, indent=1))
        return 0
    print(render(e))
    return 0


REGRESSION_THRESHOLD = 0.05
_REGRESSION_TITLE = "[Regression] effectiveness: {}"


def regressions(
    old: dict[str, Any], new: dict[str, Any], threshold: float = REGRESSION_THRESHOLD
) -> dict[str, tuple[float, float]]:
    """Components that fell by at least ``threshold`` (all components are higher-is-better)."""
    out: dict[str, tuple[float, float]] = {}
    for key in WEIGHTS:
        a = (old.get("components") or {}).get(key)
        b = (new.get("components") or {}).get(key)
        if a is None or b is None:
            continue
        if a - b >= threshold:
            out[key] = (a, b)
    return out


def file_regression_tasks(
    old: dict[str, Any],
    new: dict[str, Any],
    advice: list[str],
    root: Path | None = None,
    threshold: float = REGRESSION_THRESHOLD,
) -> list[tuple[str, str]]:
    """Write one task per regressed component unless an open one already exists.

    Dedup is by title, so a regression stays one task until someone completes
    it; re-running the nightly check against the same baseline files nothing.
    """
    from .tasks import TaskManager

    found = regressions(old, new, threshold)
    if not found:
        return []
    tm = TaskManager(root)
    open_titles = {t.get("title") for t in tm.get_all_tasks() if t.get("status") != "complete"}
    advice_text = "\n".join(line for line in advice if line.strip())
    filed: list[tuple[str, str]] = []
    for comp, (a, b) in found.items():
        title = _REGRESSION_TITLE.format(comp)
        if title in open_titles:
            continue
        desc = (
            f"ryu-effectiveness: {comp} fell {a:.3f} -> {b:.3f} (threshold {threshold:.3f}).\n"
            f"Baseline {old.get('generated_at', 'undated')} ({old.get('window', '?')}); "
            f"current {new.get('generated_at', '?')} ({new.get('window', '?')}).\n"
            f"Composite {old.get('composite', 0):.3f} -> {new.get('composite', 0):.3f}.\n\n"
            f"{advice_text}\n\n"
            "Done when the component is back within the threshold of the baseline, or the "
            "baseline is re-saved with the cause understood."
        )
        tid, _ = tm.create_task(title, desc, priority="high")
        filed.append((tid, comp))
    return filed


def _diff_report(old: dict[str, Any], new: dict[str, Any]) -> str:
    """Per-metric delta against a stored baseline. Higher-is-better marked.

    A change smaller than the printed precision is reported as ``=`` rather
    than as a movement: two runs over overlapping windows differ in the fourth
    decimal all the time, and flagging that as a regression with a ``!`` trains
    the reader to ignore the marker exactly when it means something.
    """
    epsilon = 5e-4
    out = [f"  composite  {old.get('composite', 0):.3f} -> {new['composite']:.3f}"]
    better_high = {"cache_hit_rate", "success_rate", "specialist_rate", "convergence", "headroom"}
    for key in WEIGHTS:
        a = (old.get("components") or {}).get(key)
        b = (new.get("components") or {}).get(key)
        if a is None or b is None:
            continue
        if abs(b - a) < epsilon:
            out.append(f"  {key:18} {a:.3f} -> {b:.3f}  (=)")
            continue
        arrow = "up" if b > a else "down"
        good = (b > a) == (key in better_high)
        out.append(f"  {key:18} {a:.3f} -> {b:.3f}  ({arrow}){' +' if good else ' !'}")
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
