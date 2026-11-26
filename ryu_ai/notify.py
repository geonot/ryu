"""Self-reported completion for shell tasks: a socket and a tiny client.

The problem this solves
-----------------------
A background job is observed from the outside: ryu holds a ``Popen`` and can
only ask the kernel whether the process has exited (``proc.poll()``). That
answers *that it ended*, never *what happened*, and it forces a watcher to
poll — the job monitor woke every 250ms purely because there was no other way
to learn the process was gone.

A shell task, on the other hand, already knows the moment it is done. So let it
say so:

    long_build && ryu-notify --status ok --text "wheel built" \\
      || ryu-notify --status failed --text "see make.log"

``ryu-notify`` writes one JSON frame to the session's notify socket. The job's
completion therefore arrives as a *pushed event*, and the watcher becomes
event-driven: it holds a pidfd (``os.pidfd_open`` + ``select.poll``) and blocks
until the kernel reports the exit, then drains whatever the task posted on its
way out. No interval, no sleep loop, no waiting on a guess.

Design notes
------------
* **Reuses the control channel's wire**, deliberately. :mod:`ryu_ai.ipc`
  already has the length-prefixed framing, the same-uid check and the
  provenance analysis, and that code is hardened. A second protocol would be a
  second place to get framing wrong.
* **Fire-and-forget from the task's side.** A notification must never fail a
  build: if the session is gone, the socket is missing, or ryu is busy, the
  client exits 0 and says nothing. The exit code of the *task* is what matters.
* **The exit code still counts.** A self-report is richer, not authoritative —
  the pidfd still fires, so a task that dies without notifying is reported by
  the monitor exactly as before. Nothing is lost by not calling the util.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

__all__ = [
    "NOTIFY_SOCK_ENV",
    "NOTIFY_JOB_ENV",
    "notify_socket_path",
    "send_notification",
    "main",
]

#: Environment variable naming the session's notify socket. Set on every
#: background job by ``ToolExecutor._spawn_background``.
NOTIFY_SOCK_ENV = "RYU_NOTIFY_SOCK"

#: Environment variable naming the job the task is running as, so a notification
#: can be matched to the ``Popen`` record that spawned it.
NOTIFY_JOB_ENV = "RYU_JOB_ID"

#: Cap on the free-text a task may attach. The point is a status line, not a
#: log — the log is already on disk and the monitor attaches its tail.
MAX_TEXT = 2000


def notify_socket_path(data_root: str | Path) -> Path:
    """The notify socket for a session whose ``.ryu`` directory is *data_root*."""
    return Path(data_root) / "notify.sock"


def send_notification(
    sock_path: str | Path,
    *,
    job_id: str = "",
    status: str = "",
    text: str = "",
    auto: bool = False,
    timeout: float = 2.0,
) -> bool:
    """Post one notification. Returns False instead of raising, always.

    Every failure mode here is expected in normal use — the session exited
    between spawn and completion, the socket file was cleaned up, the receiver
    is momentarily busy — and none of them should surface as a task failure.
    """
    from .ipc import IpcError, request

    payload = {
        "op": "notify",
        "job_id": str(job_id or "")[:64],
        "status": str(status or "")[:32],
        "text": str(text or "")[:MAX_TEXT],
        "auto": bool(auto),
        "pid": os.getpid(),
    }
    try:
        reply = request(sock_path, payload, timeout=timeout)
    except (IpcError, OSError):
        return False
    return bool(reply.get("ok"))


def main(argv: list[str] | None = None) -> int:
    """``ryu-notify`` — report a shell task's outcome to the spawning session.

    Exit status is 0 whenever the task asked to notify, even if delivery
    failed: this runs at the end of someone else's command line, and its job is
    to report, not to fail a build that already succeeded.
    """
    ap = argparse.ArgumentParser(
        prog="ryu-notify",
        description="Push a completion/status line to the ryu session that spawned this task.",
    )
    ap.add_argument(
        "--status",
        default="done",
        help="outcome word: done | ok | failed | blocked | progress (default: done)",
    )
    ap.add_argument("--text", default="", help="one line the agent should see")
    ap.add_argument(
        "--job",
        default="",
        help=f"job id (default: ${NOTIFY_JOB_ENV}, set by ryu for background jobs)",
    )
    ap.add_argument(
        "--sock",
        default="",
        help=f"socket path (default: ${NOTIFY_SOCK_ENV}, set by ryu)",
    )
    ap.add_argument("--quiet", action="store_true", help="never print anything")
    ap.add_argument("--auto", action="store_true", help="mark notification as harness-generated")
    args = ap.parse_args(argv)

    sock = args.sock or os.environ.get(NOTIFY_SOCK_ENV, "")
    if not sock:
        if not args.quiet:
            print(
                f"ryu-notify: ${NOTIFY_SOCK_ENV} is not set — "
                "not running under a ryu background job. Nothing sent.",
                file=sys.stderr,
            )
        return 0
    job = args.job or os.environ.get(NOTIFY_JOB_ENV, "")
    ok = send_notification(sock, job_id=job, status=args.status, text=args.text, auto=args.auto)
    if not args.quiet:
        if ok:
            print(json.dumps({"ok": True, "job": job, "status": args.status}))
        else:
            print(
                f"ryu-notify: could not reach the session at {sock} "
                "(it may have exited). Completion is still reported by exit code.",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
