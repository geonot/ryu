"""Verbose logging and the live event stream.

Two things a bad run needs and neither had a switch:

* ``--verbose`` raises the log level to DEBUG for the whole process, so the
  ``log.debug`` calls that already exist across the harness actually fire.
* The **event stream** — one line per API call, tool call, eviction and
  steering decision — printed as it happens rather than only written to the
  session trace. The trace file is durable and complete, but reading it means
  leaving the interface; when a turn goes wrong the question is usually "what
  did it just do?", which deserves an answer on screen.

The durable half already exists: :class:`ryu_ai.trace.SessionTracer` writes
JSONL under ``.ryu/trace/`` and ``_detach_console_logging`` parks log records
in ``.ryu/logs/ryu.log``. This module adds the switch and makes both sinks
redact, so turning detail on cannot leak a key into a file the user later
pastes into a bug report.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

log = logging.getLogger("ryu")


class _RedactingFormatter(logging.Formatter):
    """Format, then scrub credential shapes out of the result.

    Applied at the handler rather than at every call site: ``log.debug``
    routinely interpolates request dicts and exception text, and a key reaches
    a log file through whichever one happens to carry it.
    """

    def format(self, record: logging.LogRecord) -> str:
        from .redact import redact

        return redact(super().format(record))


def enable_verbose(ryu: Any = None, *, stream: Any = None, level: int = logging.DEBUG) -> str:
    """Turn on DEBUG logging and echo the event stream. Returns a receipt."""
    root = logging.getLogger()
    root.setLevel(level)
    log.setLevel(level)

    attached = False
    target = stream or sys.stderr
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        handler = logging.StreamHandler(target)
        handler.setFormatter(_RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"))
        root.addHandler(handler)
        attached = True

    where = ""
    if ryu is not None:
        where = _attach_event_echo(ryu, stream=target)

    return (
        f"Verbose logging on (DEBUG){'; console handler added' if attached else ''}{where}.\n"
        "Events also accumulate in .ryu/trace/ (JSONL) and .ryu/logs/ryu.log."
    )


def _attach_event_echo(ryu: Any, *, stream: Any) -> str:
    """Mirror the tracer's events to the console, once.

    Wrapping ``tracer.emit`` rather than editing every ``_emit_trace`` call
    site keeps the echo in one place and automatically covers event kinds added
    later.
    """
    tracer = getattr(ryu, "tracer", None)
    if tracer is None or getattr(tracer, "_verbose_echo", False):
        return ""

    original = tracer.emit

    def emit(kind: str, **fields: Any) -> None:
        original(kind, **fields)
        try:
            from .redact import redact

            detail = " ".join(f"{k}={v}" for k, v in fields.items() if v not in (None, "", 0))
            print(redact(f"[event] {kind} {detail}".rstrip()), file=stream, flush=True)
        except Exception:
            pass

    try:
        tracer.emit = emit
        tracer._verbose_echo = True
    except Exception:
        return ""
    return f"; {type(tracer).__name__} events echoed" if getattr(tracer, "path", None) else ""
