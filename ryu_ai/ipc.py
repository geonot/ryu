"""Per-project control channel: one JSON request/response over a unix socket.

The user runs one ryu terminal per project.  This module is the wire that lets
a *main* instance ask a sibling what it is doing and hand it work.

Design constraints, each measured rather than assumed (see ``docs/COLLAB.md``):

* **Unix socket, not TCP.**  Same host by definition, so there is no NAT to
  traverse; and ``SO_PEERCRED`` gives the peer's uid for a free same-user
  check.  Reaching another machine stays an ``ssh -L`` problem, not a reason to
  put a listener on a network interface.
* **Length-prefixed JSON, not line-delimited.**  Prompts and tool output carry
  newlines; a protocol that breaks on a newline fails on the first multi-line
  prompt.
* **One request per connection.**  No session state, no framing state machine,
  and a reader that hangs cannot wedge the listener.

Requests are served on their own thread.  Callers must not assume the target's
UI thread is free — anything touching widgets goes through Textual's
``call_from_thread`` on the receiving side.
"""

from __future__ import annotations

import contextvars
import json
import os
import socket
import struct
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["IpcError", "ControlServer", "request", "ping", "probe", "provenance", "describe_peer"]

_HEADER = struct.Struct("!I")
_MAX_PAYLOAD = 1 << 20  # 1 MiB: a prompt, not a file transfer.
_ACCEPT_TIMEOUT = 0.25

#: Processes that exist only to move bytes between transports.  A peer that is
#: one of these is not a client: it is a bridge, and the uid check below is
#: describing the bridge rather than whoever is on the far side of it.
_BYTE_PUMPS = ("socat", "ncat", "netcat", "nc")


class IpcError(Exception):
    """Transport failure. Callers treat it as "instance not reachable"."""


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(_HEADER.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < count:
        chunk = sock.recv(count - got)
        if not chunk:
            raise IpcError("peer closed before the frame was complete")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_frame(sock: socket.socket) -> bytes:
    (length,) = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    if length > _MAX_PAYLOAD:
        raise IpcError(f"payload too large ({length} bytes)")
    return _recv_exact(sock, length)


def request(sock_path: str | Path, payload: dict[str, Any], timeout: float = 2.0) -> dict[str, Any]:
    """Send one request and return the reply.

    Raises :class:`IpcError` for every failure mode — missing socket, refused
    connection, timeout, malformed reply. Callers rely on that uniformity: a
    probe must never distinguish "not running" from "hung" by exception type.
    """
    path = str(sock_path)
    body = json.dumps(payload).encode("utf-8")
    if len(body) > _MAX_PAYLOAD:
        raise IpcError("request too large")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(path)
        _send_frame(sock, body)
        raw = _recv_frame(sock)
    except (OSError, IpcError) as exc:
        raise IpcError(str(exc)) from exc
    finally:
        sock.close()
    try:
        reply = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IpcError(f"malformed reply: {exc}") from exc
    if not isinstance(reply, dict):
        raise IpcError("malformed reply: expected an object")
    return reply


def ping(sock_path: str | Path, timeout: float = 0.4) -> bool:
    """True if something answers on *sock_path* with a successful reply."""
    try:
        return bool(request(sock_path, {"op": "ping"}, timeout=timeout).get("ok"))
    except IpcError:
        return False


def probe(sock_path: str | Path, timeout: float = 0.6) -> dict[str, Any] | None:
    """Live status of the instance behind *sock_path*, or None if silent."""
    try:
        reply = request(sock_path, {"op": "status"}, timeout=timeout)
    except IpcError:
        return None
    return reply if reply.get("ok") else None


def _cmdline(pid: int) -> list[str]:
    """The peer process's argv, or [] when /proc is unavailable."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _is_ryu_argv(argv: list[str]) -> bool:
    """True if *argv* looks like a ryu process.

    Token matching, not substring matching.  The obvious test — ``"ryu" in
    " ".join(argv)`` — is wrong in both directions: it misses ``python -m tui``
    (no ``tui.py`` token) and matches any path that merely contains the letters,
    such as ``/opt/intuitive/bin/x``.  A misclassification here is not cosmetic:
    it decides whether a connection is treated as a local client.
    """
    for i, token in enumerate(argv):
        base = os.path.basename(token).lower()
        if base in ("ryu", "ryu-ai", "tui.py") or base.startswith("ryu-"):
            return True
        if token == "-m" and i + 1 < len(argv):
            module = argv[i + 1].lower()
            if module in ("tui", "ryu", "ryu_ai") or module.startswith("ryu_ai."):
                return True
    return False


def provenance(conn: socket.socket) -> dict[str, Any]:
    """What can be established about the process on the far end of *conn*.

    ``SO_PEERCRED`` describes the process holding the socket, which is only the
    same thing as the *client* when the client connected directly.  With
    ``socat TCP-LISTEN:9000 UNIX-CONNECT:<socket>`` the credentials belong to
    socat — your uid, your pid, valid and worthless: the check passes because
    *you* are the bridge, while the real authority is anyone who can reach port
    9000.  Measured directly, a bridged connection reports socat's pid, not the
    caller's.

    So this returns a ``kind`` as well as the raw credentials:

    ``local``
        Another ryu process of yours — the case the uid check is meant for.
    ``tunnel``
        sshd forwarding a streamlocal socket.  Authorised by SSH's key
        exchange; the uid check is satisfied legitimately by sshd running as
        you.  This is the supported cross-machine path.
    ``forwarded``
        A general-purpose byte pump (socat/ncat).  The uid check is vacuous
        here, which is why :class:`ControlServer` refuses it by default.
    ``unknown`` / ``unavailable``
        Cannot tell, or no credentials on this platform.  Reported honestly
        rather than guessed, because a wrong ``local`` is a security claim.
    """
    out: dict[str, Any] = {"pid": 0, "uid": -1, "exe": "", "kind": "unavailable", "argv": []}
    try:
        creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, _gid = struct.unpack("3i", creds)
    except (AttributeError, OSError):
        return out
    out["pid"] = pid
    out["uid"] = uid
    argv = _cmdline(pid)
    out["argv"] = argv[:8]
    exe = os.path.basename(argv[0]) if argv else ""
    out["exe"] = exe
    low = exe.lower()
    if any(low == pump or low.startswith(pump + ".") for pump in _BYTE_PUMPS):
        out["kind"] = "forwarded"
    elif low.startswith("sshd"):
        out["kind"] = "tunnel"
    elif _is_ryu_argv(argv):
        out["kind"] = "local"
    else:
        out["kind"] = "unknown"
    return out


def describe_peer(info: dict[str, Any]) -> str:
    """One short line for a receipt or a log entry."""
    kind = info.get("kind", "unavailable")
    pid = info.get("pid") or "?"
    exe = info.get("exe") or "?"
    if kind == "forwarded":
        return f"byte-pump forwarder ({exe}, pid {pid}) — uid check is vacuous"
    if kind == "tunnel":
        return f"ssh tunnel ({exe}, pid {pid}) — authorised by the tunnel"
    if kind == "local":
        return f"local ryu ({exe}, pid {pid})"
    if kind == "unknown":
        return f"unknown peer ({exe}, pid {pid})"
    return "peer credentials unavailable on this platform"


class ControlServer:
    """Listen on a unix socket and answer requests with ``handler(payload)``.

    The handler runs on a worker thread and must return a JSON-serialisable
    dict.  It must not block on the UI thread for long; the app's ``status``
    handler only reads attributes, and ``send`` hands off via
    ``call_from_thread`` and returns immediately.
    """

    def __init__(
        self,
        sock_path: str | Path,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        same_user: bool = True,
        allow_forwarders: bool = False,
    ) -> None:
        self.sock_path = Path(sock_path)
        self._handler = handler
        self._same_user = same_user
        #: A byte-pump bridge makes ``same_user`` meaningless (see
        #: :func:`provenance`), and this socket grants prompt execution plus
        #: tool output.  Refusing them by default turns a silent capability
        #: leak into a visible error that names the supported alternative.
        #: sshd's streamlocal forwarding is *not* a byte pump and stays allowed.
        self._allow_forwarders = allow_forwarders
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        #: Provenance of the most recent accepted connection, for receipts.
        self.last_peer: dict[str, Any] = {}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Bind and serve in the background. Idempotent."""
        if self._thread is not None:
            return
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self._clear_stale()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self.sock_path))
            # 0600 before anyone can connect: the socket is an execution channel.
            try:
                os.chmod(self.sock_path, 0o600)
            except OSError:
                pass
            sock.listen(8)
            sock.settimeout(_ACCEPT_TIMEOUT)
        except BaseException:
            sock.close()
            raise
        self._sock = sock
        self._stop.clear()
        ctx = contextvars.copy_context()
        self._thread = threading.Thread(target=ctx.run, args=(self._serve,), name="ryu-ipc", daemon=True)
        self._thread.start()

    def _clear_stale(self) -> None:
        """Remove a socket file left behind by a killed process.

        Only unlink when nothing answers: unlinking a live instance's socket
        would silently orphan it.  The connect-and-ping check is the difference
        between restarting an instance and stealing its channel.
        """
        if not self.sock_path.exists():
            return
        if ping(self.sock_path, timeout=0.2):
            raise IpcError(f"another instance is already listening on {self.sock_path}")
        try:
            self.sock_path.unlink()
        except OSError:
            pass

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            ctx = contextvars.copy_context()
            threading.Thread(target=ctx.run, args=(self._handle, conn), daemon=True, name="ryu-ipc-conn").start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            if self._same_user and not self._peer_is_owner(conn):
                self._reply(conn, {"ok": False, "error": "peer is not the socket owner"})
                return
            info = provenance(conn)
            if not self._allow_forwarders and info.get("kind") == "forwarded":
                # ``same_user`` already passed, and that is the point: it passed
                # on the bridge's credentials, not the caller's.
                self._reply(
                    conn,
                    {
                        "ok": False,
                        "error": (
                            f"refusing {describe_peer(info)}: bridging TCP onto this "
                            "socket bypasses the same-uid check. Forward it with "
                            "`ssh -L <local_sock>:<remote_sock> <host>` instead, or "
                            "start the server with allow_forwarders=True."
                        ),
                    },
                )
                return
            self.last_peer = info
            payload = json.loads(_recv_frame(conn).decode("utf-8"))
            if not isinstance(payload, dict):
                self._reply(conn, {"ok": False, "error": "request must be an object"})
                return
            if payload.get("op") == "ping":
                self._reply(conn, {"ok": True, "op": "ping"})
                return
            try:
                reply = self._handler(payload)
            except Exception as exc:  # noqa: BLE001 - a bad handler must not kill the server
                reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if not isinstance(reply, dict):
                reply = {"ok": False, "error": f"handler returned {type(reply).__name__}, not an object"}
            reply.setdefault("ok", True)
            try:
                body = json.dumps(reply).encode("utf-8")
            except (TypeError, ValueError) as exc:
                body = json.dumps({"ok": False, "error": f"reply not serialisable: {exc}"}).encode("utf-8")
            _send_frame(conn, body)
        except (OSError, IpcError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            try:
                self._reply(conn, {"ok": False, "error": str(exc)})
            except OSError:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _peer_is_owner(self, conn: socket.socket) -> bool:
        """Same-uid check via SO_PEERCRED. Unsupported platforms allow through."""
        try:
            creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        except (AttributeError, OSError):
            return True
        _, uid, _ = struct.unpack("3i", creds)
        return uid == os.getuid()

    @staticmethod
    def _reply(conn: socket.socket, reply: dict[str, Any]) -> None:
        _send_frame(conn, json.dumps(reply).encode("utf-8"))

    def stop(self) -> None:
        """Stop accepting and remove the socket file. Safe to call twice."""
        self._stop.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass
