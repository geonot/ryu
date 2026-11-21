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

import json
import os
import socket
import struct
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["IpcError", "ControlServer", "request", "ping", "probe"]

_HEADER = struct.Struct("!I")
_MAX_PAYLOAD = 1 << 20  # 1 MiB: a prompt, not a file transfer.
_ACCEPT_TIMEOUT = 0.25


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
    ) -> None:
        self.sock_path = Path(sock_path)
        self._handler = handler
        self._same_user = same_user
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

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
        sock.bind(str(self.sock_path))
        # 0600 before anyone can connect: the socket is an execution channel.
        try:
            os.chmod(self.sock_path, 0o600)
        except OSError:
            pass
        sock.listen(8)
        sock.settimeout(_ACCEPT_TIMEOUT)
        self._sock = sock
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, name="ryu-ipc", daemon=True)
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
            threading.Thread(target=self._handle, args=(conn,), daemon=True, name="ryu-ipc-conn").start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            if self._same_user and not self._peer_is_owner(conn):
                self._reply(conn, {"ok": False, "error": "peer is not the socket owner"})
                return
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
            reply.setdefault("ok", True)
            self._reply(conn, reply)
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
