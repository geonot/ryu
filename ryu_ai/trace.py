"""Structured JSONL session traces.

One file per session under ``.ryu/trace/``, one JSON object per line. Events
carry a monotonically increasing ``seq``, a wall-clock ``ts``, the event
``kind``, and kind-specific fields. Cheap by construction: writes are
append-only, best-effort, and never raise into the harness.

Kinds emitted by the core loop:
  * ``session_start``  — backend/model/config snapshot
  * ``api_call``       — one model round-trip: duration, tokens, cost, stop
  * ``tool_call``      — one tool execution: name, duration, result size, error
  * ``compaction`` / ``crashover`` / ``context_evict`` — lifecycle events

Read back via ``/trace`` (recent events) and ``/stats`` (aggregates).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("ryu")


class SessionTracer:
    """Append-only JSONL tracer. All methods are thread-safe and no-throw."""

    def __init__(self, trace_dir: Path) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._t0 = time.monotonic()
        self.path: Path | None = None
        try:
            trace_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.path = trace_dir / f"session_{ts}.jsonl"
        except Exception:
            log.debug("trace dir unavailable — tracing disabled", exc_info=True)

    def emit(self, kind: str, **fields: Any) -> None:
        if self.path is None:
            return
        try:
            with self._lock:
                self._seq += 1
                rec = {
                    "seq": self._seq,
                    "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "t_rel": round(time.monotonic() - self._t0, 3),
                    "kind": kind,
                    **fields,
                }
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            log.debug("trace emit failed", exc_info=True)

    # ── read-back helpers (for /trace and /stats) ─────────────────────
    def read_events(self, limit: int = 0) -> list[dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return []
        try:
            lines = self.path.read_text().splitlines()
            if limit:
                lines = lines[-limit:]
            out = []
            for ln in lines:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            return out
        except Exception:
            return []

    def format_trace(self, limit: int = 30) -> str:
        events = self.read_events(limit=limit)
        if not events:
            return "No trace events this session."
        lines = [f"Session trace — last {len(events)} events ({self.path}):", ""]
        for e in events:
            kind = e.get("kind", "?")
            t = e.get("t_rel", 0)
            if kind == "api_call":
                lines.append(
                    f"  {t:>8.1f}s  api    {e.get('duration_s', 0):.1f}s  "
                    f"in={e.get('input_tokens', 0):,} out={e.get('output_tokens', 0):,} "
                    f"cache_r={e.get('cache_read_tokens', 0):,} "
                    f"stop={e.get('stop_reason', '?')}"
                )
            elif kind == "tool_call":
                err = " ✗" if e.get("error") else ""
                lines.append(
                    f"  {t:>8.1f}s  tool   {e.get('duration_s', 0):.1f}s  "
                    f"{e.get('name', '?')}{err}  → {e.get('result_len', 0):,}B"
                )
            else:
                extra = e.get("note") or ""
                lines.append(f"  {t:>8.1f}s  {kind:<6} {extra}")
        return "\n".join(lines)

    def format_stats(self) -> str:
        events = self.read_events()
        if not events:
            return "No trace events this session."
        api = [e for e in events if e.get("kind") == "api_call"]
        tools = [e for e in events if e.get("kind") == "tool_call"]
        lines = ["Session stats:", ""]
        if api:
            total_in = sum(e.get("input_tokens", 0) for e in api)
            total_out = sum(e.get("output_tokens", 0) for e in api)
            cache_r = sum(e.get("cache_read_tokens", 0) for e in api)
            cache_w = sum(e.get("cache_write_tokens", 0) for e in api)
            durs = sorted(e.get("duration_s", 0) for e in api)
            p50 = durs[len(durs) // 2]
            p95 = durs[min(len(durs) - 1, int(len(durs) * 0.95))]
            denom = total_in + cache_r
            hit = (cache_r / denom * 100) if denom else 0.0
            lines += [
                f"  API calls     : {len(api)}  (p50 {p50:.1f}s, p95 {p95:.1f}s)",
                f"  Tokens        : in {total_in:,}  out {total_out:,}",
                f"  Prompt cache  : read {cache_r:,}  write {cache_w:,}  hit-rate {hit:.0f}%",
            ]
        if tools:
            errors = sum(1 for e in tools if e.get("error"))
            by_name: dict[str, int] = {}
            by_time: dict[str, float] = {}
            for e in tools:
                n = e.get("name", "?")
                by_name[n] = by_name.get(n, 0) + 1
                by_time[n] = by_time.get(n, 0.0) + e.get("duration_s", 0)
            top = sorted(by_name.items(), key=lambda kv: -kv[1])[:8]
            lines += [
                f"  Tool calls    : {len(tools)}  ({errors} errors)",
                "  Top tools     : " + ", ".join(f"{n}×{c}" for n, c in top),
            ]
            slow = sorted(by_time.items(), key=lambda kv: -kv[1])[:5]
            lines.append(
                "  Time in tools : " + ", ".join(f"{n} {s:.1f}s" for n, s in slow)
            )
        other = [e for e in events if e.get("kind") not in ("api_call", "tool_call", "session_start")]
        if other:
            kinds: dict[str, int] = {}
            for e in other:
                kinds[e.get("kind", "?")] = kinds.get(e.get("kind", "?"), 0) + 1
            lines.append("  Lifecycle     : " + ", ".join(f"{k}×{c}" for k, c in sorted(kinds.items())))
        lines += ["", f"  trace file: {self.path}"]
        return "\n".join(lines)
