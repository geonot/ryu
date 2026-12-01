"""Live per-session cost / cache / latency stats for the TUI fleet pane.

The numbers were only available after the fact (``ryu-effectiveness`` over
``.ryu/trace``). This keeps a small in-memory rolling record per session and
subagent, written from whichever thread made the call and read by the UI under
one lock: no disk, no parsing, O(rows) per refresh.

Every mutation bumps ``version``, so the front end repaints only on change.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

IDLE = "idle"
MODEL = "model"
TOOL = "tool"
AGENT = "agent"

#: Tools whose wall time is spent waiting on another agent or project.
AGENT_WAIT_TOOLS = frozenset({"agent_dispatch", "agent_send", "agent_create", "agent_collect", "projects"})

_LATENCY_WINDOW = 20


@dataclass
class _Row:
    key: str
    label: str
    kind: str = "session"
    calls: int = 0
    total_cost: float = 0.0
    turn_cost: float = 0.0
    prev_turn_cost: float = 0.0
    prompt_tokens: int = 0
    cache_read: int = 0
    hit_pct: float | None = None
    last_latency: float = 0.0
    latencies: deque = field(default_factory=lambda: deque(maxlen=_LATENCY_WINDOW))
    phase: str = IDLE
    detail: str = ""
    phase_since: float = field(default_factory=time.monotonic)


def phase_for_tool(name: str) -> str:
    return AGENT if name in AGENT_WAIT_TOOLS else TOOL


def usage_numbers(resp: dict[str, Any]) -> tuple[int, int, int, float]:
    """``(uncached_input, cache_read, cache_write, cost)`` from a backend response.

    OpenAI-dialect usage reports prompt_tokens inclusive of cache reads and
    writes, whereas Anthropic input_tokens is uncached-only; both normalise to
    uncached input so no consumer double-counts either direction.
    """
    usage = resp.get("usage", {}) or {}
    cost = resp.get("cost", {}) or {}
    raw_in = int(usage.get("input_tokens", 0) or 0)
    cache_read = int(
        usage.get("cache_read_input_tokens") or usage.get("cache_read_tokens") or cost.get("cache_read", 0) or 0
    )
    cache_write = int(
        usage.get("cache_creation_input_tokens")
        or usage.get("cache_write_tokens")
        or cost.get("cache_write", 0)
        or 0
    )
    if "cache_read_tokens" in usage and "cache_read_input_tokens" not in usage:
        input_tokens = max(0, raw_in - cache_read - cache_write)
    else:
        input_tokens = raw_in
    return input_tokens, cache_read, cache_write, float(cost.get("total_cost", 0.0) or 0.0)


class FleetStats:
    """Thread-safe rolling stats keyed by session id (or ``agent:<id>``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, _Row] = {}
        self.version = 0

    def _row(self, key: str, label: str | None, kind: str | None) -> _Row:
        row = self._rows.get(key)
        if row is None:
            row = self._rows[key] = _Row(key=key, label=label or key)
        if label:
            row.label = label
        if kind:
            row.kind = kind
        return row

    def _changed(self) -> None:
        self.version += 1

    def record_call(
        self,
        key: str,
        *,
        label: str | None = None,
        kind: str | None = None,
        cost: float = 0.0,
        input_tokens: int = 0,
        cache_read: int = 0,
        cache_write: int = 0,
        duration_s: float = 0.0,
    ) -> None:
        """Fold one API call into *key*'s row. ``input_tokens`` is uncached input."""
        prompt = max(0, int(input_tokens)) + max(0, int(cache_read)) + max(0, int(cache_write))
        with self._lock:
            row = self._row(key, label, kind)
            row.calls += 1
            row.total_cost += float(cost or 0.0)
            row.turn_cost += float(cost or 0.0)
            row.prompt_tokens = prompt
            row.cache_read = int(cache_read)
            row.hit_pct = (100.0 * cache_read / prompt) if prompt else None
            row.last_latency = float(duration_s)
            row.latencies.append(float(duration_s))
        self._changed()

    def set_phase(
        self, key: str, phase: str, detail: str = "", *, label: str | None = None, kind: str | None = None
    ) -> None:
        """Mark what *key* is waiting on. Leaving ``idle`` starts a new turn."""
        with self._lock:
            row = self._row(key, label, kind)
            if row.phase == phase and row.detail == detail:
                return
            if row.phase == IDLE and phase != IDLE:
                row.prev_turn_cost = row.turn_cost
                row.turn_cost = 0.0
            row.phase = phase
            row.detail = detail
            row.phase_since = time.monotonic()
        self._changed()

    def forget(self, key: str) -> None:
        with self._lock:
            if self._rows.pop(key, None) is None:
                return
        self._changed()

    def snapshot(self, now: float | None = None) -> list[dict[str, Any]]:
        """Rows sorted most expensive first."""
        now = time.monotonic() if now is None else now
        with self._lock:
            rows: list[dict[str, Any]] = [
                {
                    "key": r.key,
                    "label": r.label,
                    "kind": r.kind,
                    "calls": r.calls,
                    "total_cost": r.total_cost,
                    "turn_cost": r.turn_cost if r.turn_cost or r.phase == IDLE else r.prev_turn_cost,
                    "prompt_tokens": r.prompt_tokens,
                    "hit_pct": r.hit_pct,
                    "last_latency": r.last_latency,
                    "p95_latency": _p95(r.latencies),
                    "phase": r.phase,
                    "detail": r.detail,
                    "phase_s": max(0.0, now - r.phase_since),
                }
                for r in self._rows.values()
            ]
        rows.sort(key=lambda r: (-r["total_cost"], r["key"]))
        return rows


def _p95(values: deque) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


def _tok(n: int) -> str:
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}k"
    if n < 1_000_000:
        return f"{n // 1000}k"
    return f"{n / 1_000_000:.1f}M"


def _money(x: float) -> str:
    return f"${x:.2f}" if x >= 0.995 or x == 0 else f"${x:.3f}".replace("$0.", "$.")


def _phase_text(row: dict[str, Any]) -> str:
    phase = row["phase"]
    if phase == IDLE:
        return "idle"
    secs = int(row["phase_s"])
    name = {MODEL: "model", TOOL: "tool", AGENT: "wait"}.get(phase, phase)
    detail = f" {row['detail']}" if row["detail"] else ""
    return f"{name}{detail} {secs}s"


def render(rows: list[dict[str, Any]], width: int) -> list[str]:
    """Two lines per row, the most expensive first and marked ``$``.

    Line one: ``label .... total``. Line two: last-turn cost, cache hit %,
    prompt size, p95 latency and what the row is waiting on right now.
    """
    width = max(16, width)
    if not rows:
        return ["no API calls yet"]
    out: list[str] = []
    for i, r in enumerate(rows):
        mark = "$" if i == 0 and r["total_cost"] > 0 and len(rows) > 1 else ("▸" if r["phase"] != IDLE else "·")
        total = _money(r["total_cost"])
        room = max(4, width - len(total) - 3)
        label = r["label"] if len(r["label"]) <= room else r["label"][: room - 1] + "…"
        out.append(f"{mark} {label.ljust(room)} {total}")
        hit = "--" if r["hit_pct"] is None else f"{r['hit_pct']:.0f}%"
        bits = [f"last {_money(r['turn_cost'])}", f"hit {hit}", _tok(r["prompt_tokens"])]
        if r["p95_latency"]:
            bits.append(f"p95 {r['p95_latency']:.0f}s")
        line = "  " + " · ".join(bits)
        phase = _phase_text(r)
        if len(line) + len(phase) + 3 <= width:
            line += " · " + phase
            out.append(line)
        else:
            out.append(line[:width])
            out.append(f"  {phase}"[:width])
    return out
