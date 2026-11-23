"""Cross-machine reach — and the check it must not void.

The control socket is an execution channel: ``send`` runs a turn and
``transcript`` returns tool output.  Its only access control is
``SO_PEERCRED`` same-uid, which is sound exactly as long as the credentials
describe the *client*.

That is the whole reason this module exists.  Bridging TCP onto the socket with
``socat`` makes the credentials describe the *bridge* instead: socat runs as
you, so the uid check passes while the real authority is anyone who can reach
the port.  Measured on this host, a bridged connection arrives as socat's pid,
not the caller's.  SSH streamlocal forwarding does not have that property —
sshd connects as the owner and authorisation is the key exchange — so it is the
supported path and stays allowed.

These tests therefore care most about the negative case: a byte-pump bridge
must be refused, and refused for a reason that names the alternative.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import time

import pytest

from ryu_ai import ipc, projects, remote

HAVE_SOCAT = shutil.which("socat") is not None


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(projects, "_root", lambda: tmp_path / ".ryu")
    monkeypatch.delenv("RYU_ALLOW_FORWARDERS", raising=False)
    return tmp_path


def _echo_handler(payload):
    return {"ok": True, "op": payload.get("op")}


def _tcp_request(port: int, payload: dict, timeout: float = 2.0) -> dict:
    """Speak the IPC framing over TCP — what a bridge delivers."""
    body = json.dumps(payload).encode("utf-8")
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        sock.sendall(struct.pack("!I", len(body)) + body)
        (length,) = struct.unpack("!I", sock.recv(4))
        buf = b""
        while len(buf) < length:
            buf += sock.recv(length - len(buf))
        return json.loads(buf)
    finally:
        sock.close()


# ── the guard ────────────────────────────────────────────────────────────
@pytest.mark.skipif(not HAVE_SOCAT, reason="socat not installed")
def test_byte_pump_bridge_is_refused(tmp_path):
    """The regression this whole module is for.

    Before the guard this returned ``ok`` and executed whatever it was asked
    to: ``same_user`` passed on socat's credentials, so the check that is
    supposed to authorise the caller authorised the bridge instead.
    """
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    port = 51000 + os.getpid() % 900
    bridge = subprocess.Popen(
        ["socat", f"TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork", f"UNIX-CONNECT:{sock}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.7)
        reply = _tcp_request(port, {"op": "send", "text": "do something"})
        assert reply["ok"] is False
        assert "byte-pump" in reply["error"]
        # The error must name the supported alternative, not just say no.
        assert "ssh -L" in reply["error"]
    finally:
        bridge.terminate()
        bridge.wait(timeout=10)
        srv.stop()


@pytest.mark.skipif(not HAVE_SOCAT, reason="socat not installed")
def test_direct_connection_still_works_while_the_bridge_is_refused(tmp_path):
    """The guard must not cut off the local path it is protecting."""
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        assert ipc.request(sock, {"op": "status"})["ok"] is True
    finally:
        srv.stop()


@pytest.mark.skipif(not HAVE_SOCAT, reason="socat not installed")
def test_forwarders_can_be_allowed_explicitly(tmp_path):
    """An operator fronting the socket with their own auth can opt in."""
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler, allow_forwarders=True)
    srv.start()
    port = 52000 + os.getpid() % 900
    bridge = subprocess.Popen(
        ["socat", f"TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork", f"UNIX-CONNECT:{sock}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.7)
        assert _tcp_request(port, {"op": "status"})["ok"] is True
    finally:
        bridge.terminate()
        bridge.wait(timeout=10)
        srv.stop()


def test_registry_defaults_to_refusing_forwarders(isolated_home):
    """The shipped default matters more than the constructor default."""
    captured = {}

    class _Spy(ipc.ControlServer):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            raise ipc.IpcError("not actually starting")

    import ryu_ai.projects as proj

    original = proj.ControlServer
    proj.ControlServer = _Spy
    try:
        registry = proj.InstanceRegistry(isolated_home)
        registry.start(lambda p: {"ok": True})
    finally:
        proj.ControlServer = original
    assert captured.get("allow_forwarders") is False


# ── provenance ───────────────────────────────────────────────────────────
def test_provenance_reports_a_local_ryu_process(tmp_path):
    """A direct connection's peer is this process, so its cmdline names pytest."""
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        ipc.request(sock, {"op": "status"})
        assert srv.last_peer["pid"] == os.getpid()
        assert srv.last_peer["uid"] == os.getuid()
    finally:
        srv.stop()


def test_provenance_classifies_known_process_names(monkeypatch):
    """Classification is by peer identity; keep the table honest and explicit."""
    for exe, expected in (
        ("socat", "forwarded"),
        ("ncat", "forwarded"),
        ("sshd", "tunnel"),
        ("python3", "unknown"),
    ):
        monkeypatch.setattr(ipc, "_cmdline", lambda pid, exe=exe: [f"/usr/bin/{exe}", "-x"])
        info = ipc.provenance(_FakeConn())
        assert info["kind"] == expected, (exe, info)
        assert info["exe"] == exe


def test_provenance_recognises_a_ryu_client(monkeypatch):
    monkeypatch.setattr(ipc, "_cmdline", lambda pid: ["python3", "-m", "tui"])
    assert ipc.provenance(_FakeConn())["kind"] == "local"


def test_provenance_degrades_honestly_without_credentials():
    """No SO_PEERCRED must read as ``unavailable``, never as ``local``.

    A wrong "local" is a security claim we cannot back, so the fallback has to
    be the one that grants nothing.
    """

    class _NoCreds:
        def getsockopt(self, *args):
            raise OSError("not supported")

    assert ipc.provenance(_NoCreds())["kind"] == "unavailable"


def test_describe_peer_distinguishes_tunnel_from_byte_pump():
    tunnel = ipc.describe_peer({"kind": "tunnel", "exe": "sshd", "pid": 5})
    pump = ipc.describe_peer({"kind": "forwarded", "exe": "socat", "pid": 6})
    assert "ssh tunnel" in tunnel
    assert "vacuous" in pump


class _FakeConn:
    """Minimal socket stand-in: succeeds on SO_PEERCRED, so cmdline decides."""

    def getsockopt(self, *_args):
        return struct.pack("3i", 4242, os.getuid(), os.getgid())


# ── the supported path ───────────────────────────────────────────────────
def test_forward_command_is_a_real_streamlocal_forward(isolated_home):
    cmd = remote.forward_command(isolated_home, peer_host="laptop.lan", peer_user="rome")
    assert "ssh -N" in cmd
    assert "StreamLocalBindUnlink=yes" in cmd
    assert "ExitOnForwardFailure=yes" in cmd
    assert "remote-" in cmd
    assert "rome@laptop.lan" in cmd
    # -R would invert the direction; the guest must pull, the owner must not push.
    assert " -R " not in cmd


def test_forward_command_omits_user_when_not_given(isolated_home):
    cmd = remote.forward_command(isolated_home, peer_host="laptop.lan")
    assert cmd.rstrip().endswith("laptop.lan")
    assert "@" not in cmd


def test_forward_hint_warns_against_socat(isolated_home):
    hint = remote.forward_hint(isolated_home, peer_host="laptop.lan")
    assert "ssh -N" in hint
    assert "/projects dispatch" in hint
    assert "socat" in hint and "vacuous" in hint


def test_remote_socket_name_is_not_the_local_socket_name(isolated_home):
    """A forwarded socket must never be mistaken for the local instance's own.

    Writing to the wrong one is a silent misdirect: the prompt would look
    delivered locally and arrive remotely, or vice versa.
    """
    assert remote.remote_socket_name(isolated_home) != projects.instance_key(isolated_home)
    assert remote.remote_socket_name(isolated_home).startswith("remote-")


# ── addressing a forwarded socket ────────────────────────────────────────
def test_resolve_accepts_an_absolute_socket_path(tmp_path):
    """A tunneled socket has no presence file; the socket *is* the address."""
    sock = tmp_path / "remote-abc123.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        inst = projects._resolve(str(sock))
        assert inst is not None
        assert inst.socket == str(sock)
        assert inst.path == str(sock)
    finally:
        srv.stop()


def test_resolve_ignores_a_nonexistent_absolute_path(tmp_path):
    assert projects._resolve(str(tmp_path / "nope.sock")) is None


def test_dispatch_reaches_an_explicit_socket_path(tmp_path):
    """End to end: the path a tunnel creates is dispatchable with no registry."""
    sock = tmp_path / "remote-abc123.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        results = projects.dispatch(str(sock), "hello")
        assert len(results) == 1
        assert results[0]["ok"] is True
        assert results[0]["op"] == "send"
    finally:
        srv.stop()
