"""Orchestrator -> in-process project dispatch and the report that comes back."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from ryu_ai.core import Ryu
from ryu_ai.tools import ToolExecutor


def _executor() -> ToolExecutor:
    te = object.__new__(ToolExecutor)
    te._lock = threading.Lock()
    te._job_seq = 0
    te._job_completions = []
    te._jobs = {}
    return te


def _ryu(tmp_path, *, busy: bool = False):
    orch = SimpleNamespace(id="orch", name="orchestration")
    peer = SimpleNamespace(id="peer", name="lib")
    root = tmp_path / "lib"
    root.mkdir()
    ryu = object.__new__(Ryu)
    ryu.sessions = SimpleNamespace(active=orch)
    ryu.tool_executor = _executor()
    ryu.resolve_project_path = lambda target: str(root) if target == "lib" else None
    ryu._session_for_root = lambda path: peer
    ryu._session_root = lambda sess: tmp_path / "orchestration"
    ryu.bind_turn = lambda sess: None
    ryu.unbind_turn = lambda: None
    if busy:
        ryu.__dict__["_busy_sessions"] = {"peer"}
    return ryu, peer


def test_push_completion_is_drained_by_target_session_only():
    te = _executor()
    te.push_completion("[PROJECT REPORT] lib", session="orch")
    assert te.drain_job_completions(None, "other") == []
    done = te.drain_job_completions(None, "orch")
    assert [d["text"] for d in done] == ["[PROJECT REPORT] lib"]
    assert te.drain_job_completions(None, "orch") == []


def test_dispatch_local_unknown_project_returns_none(tmp_path):
    ryu, _ = _ryu(tmp_path)
    assert ryu.dispatch_local("nope", "hi") is None


def test_dispatch_local_busy_peer_queues_to_inbox(tmp_path):
    ryu, peer = _ryu(tmp_path, busy=True)
    res = ryu.dispatch_local("lib", "fix the parser")
    assert res["ok"] and res["busy"] and res["local"]
    assert "fix the parser" in peer.__dict__["inbox"][0]
    ryu.sessions.active = peer
    assert "fix the parser" in ryu._drain_inbox()
    assert peer.__dict__["inbox"] == []


def test_dispatch_local_idle_peer_runs_turn_and_reports_back(tmp_path):
    ryu, peer = _ryu(tmp_path)
    seen: list[str] = []
    ran = threading.Event()

    def fake_send(prompt, quiet=False):
        seen.append(prompt)
        ran.set()
        return SimpleNamespace(stop_reason=SimpleNamespace(value="end_turn"), text="parser fixed", cost_usd=0.25)

    ryu.send_user_message = fake_send
    res = ryu.dispatch_local("lib", "fix the parser")
    assert res["ok"] and not res["busy"]
    assert ran.wait(5)
    for _ in range(100):
        done = ryu.tool_executor.drain_job_completions(None, "orch")
        if done:
            break
        threading.Event().wait(0.05)
    assert "fix the parser" in seen[0] and "[Dispatched by orchestration]" in seen[0]
    text = done[0]["text"]
    assert text.startswith("[PROJECT REPORT] lib — end_turn, $0.2500")
    assert "parser fixed" in text


def test_dispatch_local_refuses_self(tmp_path):
    ryu, peer = _ryu(tmp_path)
    ryu.sessions.active = peer
    res = ryu.dispatch_local("lib", "x")
    assert res["skipped"] and not res["ok"]
