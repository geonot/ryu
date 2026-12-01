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

Every backend send records itself through :func:`emit_api_call` /
:func:`emit_api_error` (or the field builders under ``Ryu._trace_api``), so
no model round-trip is missing from trace-derived numbers. Sends outside the
main turn carry a ``source`` field naming the caller.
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


def api_call_fields(resp: dict[str, Any], duration_s: float, source: str | None = None) -> dict[str, Any]:
    """Fields of one ``api_call`` record for backend response *resp*."""
    from .fleet_stats import usage_numbers

    usage = resp.get("usage", {}) or {}
    input_tokens, cache_read, cache_write, total_cost = usage_numbers(resp)
    fields: dict[str, Any] = {
        "duration_s": round(duration_s, 2),
        "input_tokens": input_tokens,
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "stop_reason": resp.get("stop_reason", ""),
        "cost": round(total_cost, 6),
    }
    if source:
        fields["source"] = source
    return fields


def api_error_fields(
    label: str,
    exc: BaseException,
    duration_s: float,
    *,
    backend: str = "",
    model: str = "",
    source: str | None = None,
) -> dict[str, Any]:
    """Fields of one ``api_error`` record for a send that raised *exc*."""
    from .core import Ryu

    fields: dict[str, Any] = {
        "label": label,
        "duration_s": round(duration_s, 2),
        "error_type": type(exc).__name__,
        "error": str(exc)[:500],
        "transient": Ryu._is_transient_error(exc),
        "backend": backend,
        "model": model,
    }
    status = getattr(exc, "status_code", None)
    if status is not None:
        fields["status_code"] = status
    if source:
        fields["source"] = source
    return fields


def emit_api_call(tracer: Any, resp: dict[str, Any], duration_s: float, source: str) -> None:
    """Record one successful send. No-op without a tracer; never raises."""
    if tracer is None:
        return
    try:
        tracer.emit("api_call", **api_call_fields(resp or {}, duration_s, source))
    except Exception:
        log.debug("trace api_call emit failed (%s)", source, exc_info=True)


def emit_api_error(
    tracer: Any, exc: BaseException, duration_s: float, source: str, *, backend: str = "", model: str = ""
) -> None:
    """Record one failed send. No-op without a tracer; never raises."""
    if tracer is None:
        return
    try:
        tracer.emit(
            "api_error",
            **api_error_fields(f"API error ({source})", exc, duration_s, backend=backend, model=model, source=source),
        )
    except Exception:
        log.debug("trace api_error emit failed (%s)", source, exc_info=True)


def traced_send(
    tracer: Any,
    source: str,
    send: Any,
    *args: Any,
    config: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Call ``send(*args, **kwargs)`` and record exactly one api_call or api_error.

    The send itself is untouched: its result is returned and its exception
    re-raised. *config* names the backend/model on an error record.
    """
    t0 = time.monotonic()
    try:
        resp = send(*args, **kwargs)
    except BaseException as exc:
        if isinstance(exc, Exception):
            emit_api_error(tracer, exc, time.monotonic() - t0, source, **config_ids(config))
        raise
    emit_api_call(tracer, resp if isinstance(resp, dict) else {}, time.monotonic() - t0, source)
    return resp


def config_ids(config: Any) -> dict[str, str]:
    """``backend``/``model`` kwargs for :func:`emit_api_error` from a config-like object."""
    return {"backend": str(getattr(config, "backend", "") or ""), "model": str(getattr(config, "model", "") or "")}


def _num(v: Any) -> float:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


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
            path = trace_dir / f"session_{ts}.jsonl"
            n = 1
            while True:
                try:
                    path.open("x").close()
                    break
                except FileExistsError:
                    n += 1
                    path = trace_dir / f"session_{ts}_{n}.jsonl"
            self.path = path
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
                    rec = json.loads(ln)
                except Exception:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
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
            t = _num(e.get("t_rel"))
            if kind == "api_call":
                lines.append(
                    f"  {t:>8.1f}s  api    {_num(e.get('duration_s')):.1f}s  "
                    f"in={_num(e.get('input_tokens')):,} out={_num(e.get('output_tokens')):,} "
                    f"cache_r={_num(e.get('cache_read_tokens')):,} "
                    f"stop={e.get('stop_reason', '?')}"
                )
            elif kind == "tool_call":
                err = " ✗" if e.get("error") else ""
                lines.append(
                    f"  {t:>8.1f}s  tool   {_num(e.get('duration_s')):.1f}s  "
                    f"{e.get('name', '?')}{err}  → {_num(e.get('result_len')):,}B"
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
            total_in = sum(_num(e.get("input_tokens")) for e in api)
            total_out = sum(_num(e.get("output_tokens")) for e in api)
            cache_r = sum(_num(e.get("cache_read_tokens")) for e in api)
            cache_w = sum(_num(e.get("cache_write_tokens")) for e in api)
            durs = sorted(_num(e.get("duration_s")) for e in api)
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
                n = str(e.get("name", "?"))
                by_name[n] = by_name.get(n, 0) + 1
                by_time[n] = by_time.get(n, 0.0) + _num(e.get("duration_s"))
            top = sorted(by_name.items(), key=lambda kv: -kv[1])[:8]
            lines += [
                f"  Tool calls    : {len(tools)}  ({errors} errors)",
                "  Top tools     : " + ", ".join(f"{n}×{c}" for n, c in top),
            ]
            slow = sorted(by_time.items(), key=lambda kv: -kv[1])[:5]
            lines.append("  Time in tools : " + ", ".join(f"{n} {s:.1f}s" for n, s in slow))
        other = [e for e in events if e.get("kind") not in ("api_call", "tool_call", "session_start")]
        if other:
            kinds: dict[str, int] = {}
            for e in other:
                kinds[e.get("kind", "?")] = kinds.get(e.get("kind", "?"), 0) + 1
            lines.append("  Lifecycle     : " + ", ".join(f"{k}×{c}" for k, c in sorted(kinds.items())))
        lines += ["", f"  trace file: {self.path}"]
        return "\n".join(lines)
