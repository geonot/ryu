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
    te._owner_local = threading.local()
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


def test_openai_dialect_cache_markers_grow_with_the_conversation():
    from ryu_ai.dialects.openai import OpenAIDialect
    from ryu_ai.ir import STATUS_MESSAGE_KEY

    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "start"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "out"}]},
        {"role": "user", "content": [{"type": "text", "text": "STATUS"}], STATUS_MESSAGE_KEY: True},
    ]
    out = OpenAIDialect.encode_messages(msgs, "SYS", cache_markers=True)
    assert out[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert out[-1] == {"role": "user", "content": "STATUS"}
    marked = [m for m in out[1:-1] if isinstance(m.get("content"), list)]
    assert [m["role"] for m in marked] == ["user", "tool"]
    assert "tool_calls" in out[2] and isinstance(out[2]["content"], str)
    plain = OpenAIDialect.encode_messages(msgs, "SYS")
    assert all(isinstance(m["content"], str) for m in plain)


def test_venice_and_openrouter_request_carries_markers_openai_does_not():
    from ryu_ai.profiles import CACHE_MARKERS, PROFILES

    assert PROFILES["venice"].has(CACHE_MARKERS)
    assert PROFILES["openrouter"].has(CACHE_MARKERS)
    assert not PROFILES["openai"].has(CACHE_MARKERS)


def test_background_agent_report_is_pushed_to_the_dispatcher(chdir_tmp):
    from ryu_ai.agents import AgentOrchestrator

    class _Api:
        def send_message(self, messages, system=None, tools_override=None):
            return {"content": [{"type": "text", "text": "worker done"}], "stop_reason": "end_turn"}

    te = _executor()
    te.current_session_id = lambda: "orch"
    leader = SimpleNamespace(
        api=_Api(), tool_executor=te, project_root=chdir_tmp,
        config=SimpleNamespace(tools=[], agent_dispatch_timeout=5, backend="", model=""),
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True})
    assert "[AGENT REPORT]" in out
    for _ in range(100):
        done = te.drain_job_completions(None, "orch")
        if done:
            break
        threading.Event().wait(0.05)
    assert done and done[0]["text"].startswith("[AGENT REPORT] a1 'w'")
    assert "worker done" in done[0]["text"]
    assert orch.agents["a1"].bg_pending is False


def test_coordinator_waits_for_its_background_workers(chdir_tmp):
    from ryu_ai.agents import AgentOrchestrator

    calls: list[str] = []

    class _Api:
        def send_message(self, messages, system=None, tools_override=None):
            who = "coord" if "coord" in (system or "") else "worker"
            calls.append(who)
            if who == "worker":
                threading.Event().wait(0.3)
                return {"content": [{"type": "text", "text": "leaf result"}], "stop_reason": "end_turn"}
            n = calls.count("coord")
            if n == 1:
                return {
                    "content": [{"type": "tool_use", "id": "u1", "name": "agent_create", "input": {
                        "name": "leaf", "system_prompt": "leafy"}}],
                    "stop_reason": "tool_use",
                }
            if n == 2:
                return {
                    "content": [{"type": "tool_use", "id": "u2", "name": "agent_dispatch", "input": {
                        "dispatches": [{"agent_id": "a2", "task": "t"}], "background": True}}],
                    "stop_reason": "tool_use",
                }
            last = messages[-1]["content"][0].get("text", "") if n > 3 else ""
            return {"content": [{"type": "text", "text": f"synth:{last[:40]}"}], "stop_reason": "end_turn"}

    tools = [{"name": n} for n in ("agent_create", "agent_dispatch", "agent_collect")]
    te = _executor()
    te.current_session_id = lambda: ""
    leader = SimpleNamespace(
        api=_Api(), tool_executor=te, project_root=chdir_tmp,
        config=SimpleNamespace(tools=tools, agent_dispatch_timeout=10, backend="", model=""),
    )
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"name": "coord", "system_prompt": "coord", "leader": True, "task": "do"})
    assert "synth:[AGENT REPORT] a2 'leaf'" in out
    assert te.drain_job_completions(None, "") == []


def test_dispatch_local_refuses_self(tmp_path):
    ryu, peer = _ryu(tmp_path)
    ryu.sessions.active = peer
    res = ryu.dispatch_local("lib", "x")
    assert res["skipped"] and not res["ok"]
