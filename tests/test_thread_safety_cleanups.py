"""Regression tests for task 19: ensemble context, session_cost lock, IPC socket leak."""

from __future__ import annotations

import contextvars
import socket
import threading
from types import SimpleNamespace

import pytest

from ryu_ai import core, ipc
from ryu_ai.core import Ryu

_CFG: contextvars.ContextVar = contextvars.ContextVar("test_cfg", default=None)


class _BoundRyu(Ryu):
    config = property(lambda self: _CFG.get())


def test_ensemble_workers_use_the_calling_turns_config(monkeypatch):
    seen: list[tuple[str, str]] = []

    class _Backend:
        def __init__(self, cfg):
            self.cfg = cfg

        def send_message(self, messages, system=None, tools_override=None):
            seen.append((self.cfg.project, self.cfg.model))
            return {"content": [{"type": "text", "text": f"hi from {self.cfg.model}"}], "cost": {"total_cost": 0.25}}

    monkeypatch.setattr(core, "create_backend", _Backend)
    ryu = _BoundRyu.__new__(_BoundRyu)
    ryu.session_cost = 0.0
    _CFG.set(SimpleNamespace(project="bound", model="base", ensemble=[]))

    out = ryu._cmd_ensemble("--models a,b question")

    assert sorted(seen) == [("bound", "a"), ("bound", "b")]
    assert "hi from a" in out and "hi from b" in out
    assert ryu.session_cost == pytest.approx(0.5)


def test_session_cost_increments_are_not_lost_across_threads():
    ryu = Ryu.__new__(Ryu)
    ryu.session_cost = 0.0
    n_threads, per = 8, 2000

    def spend():
        for _ in range(per):
            ryu._record_cost({"cost": {"total_cost": 1.0}})

    threads = [threading.Thread(target=spend) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ryu.session_cost == n_threads * per


def test_control_server_closes_socket_when_bind_fails(tmp_path, monkeypatch):
    made: list[socket.socket] = []
    real = socket.socket

    def tracking(*a, **k):
        s = real(*a, **k)
        made.append(s)
        return s

    monkeypatch.setattr(ipc.socket, "socket", tracking)
    long_path = tmp_path / ("x" * 200) / "ryu.sock"
    server = ipc.ControlServer(long_path, lambda p: {"ok": True})
    with pytest.raises(OSError):
        server.start()
    assert made and all(s.fileno() == -1 for s in made)
    assert server._thread is None
