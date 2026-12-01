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

    def fake_send(prompt, quiet=False, claimed=False):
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
    assert "Tasks: 0/0 complete, none open" in text and "projects(action='next', project='lib')" in text


def test_projects_next_dispatches_next_task_else_review(tmp_path):
    from ryu_ai.fleet import review_prompt
    from ryu_ai.permissions import capability_of

    sent: list[tuple[str, str]] = []
    picks: list[bool] = []

    def pick(target, review=False):
        picks.append(review)
        return (str(tmp_path / target), review_prompt() if review else "Work on task 3: x")

    def local(target, prompt, open_if_missing=False):
        sent.append((target, prompt))
        return {"project": "lib", "ok": True, "busy": False, "local": True}

    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path / ".ryu", plugin_handlers={}),
        api=None, messages=[], context_mgr=None, _undo_history={},
        next_dispatch_prompt=pick, dispatch_local=local,
    )
    te = ToolExecutor(agent)
    assert "lib" in te._exec_projects({"action": "next", "project": "lib"})
    te._exec_projects({"action": "review", "project": "lib"})
    assert picks == [False, True]
    assert sent == [(str(tmp_path / "lib"), "Work on task 3: x"), (str(tmp_path / "lib"), review_prompt())]
    assert te._exec_projects({"action": "next"}).startswith("Error:")
    assert capability_of("projects", {"action": "next"}) == "spawn"
    assert capability_of("projects", {"action": "review"}) == "spawn"


def test_projects_next_with_spent_review_dispatches_nothing(tmp_path):
    sent: list[str] = []
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path / ".ryu", plugin_handlers={}),
        api=None, messages=[], context_mgr=None, _undo_history={},
        next_dispatch_prompt=lambda target, review=False: (str(tmp_path / target), ""),
        dispatch_local=lambda *a, **k: sent.append(a) or {},
    )
    out = ToolExecutor(agent)._exec_projects({"action": "next", "project": "lib"})
    assert "nothing to dispatch" in out and "action='review'" in out
    assert sent == []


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


COORD_MARK = "ROLE-COORD-7F3A"


def _report_in(message) -> str:
    """The ``[AGENT REPORT]`` text block in *message*, wherever it sits, or ""."""
    for block in message.get("content") or []:
        text = block.get("text", "") if isinstance(block, dict) else ""
        if text.startswith("[AGENT REPORT]"):
            return text
    return ""


def _coordinator_run(chdir_tmp, *, worker_gate, before_drain=None):
    """Coordinator creates one leaf, background-dispatches it, then ends its turn.

    The script answers ``synth:<report>`` as soon as a report reaches the newest
    message, so it is correct whichever path delivered it. ``worker_gate`` and
    ``before_drain`` let each test pin one interleaving instead of racing the
    scheduler. The old version matched ``"coord" in system``, which the leaf's
    prompt also contains, so its 0.3s sleep never ran and the leaf answered at
    once; whenever its push beat the coordinator's post-dispatch drain, the
    report rode in after the tool_result and the script, reading only
    ``content[0]``, missed it.
    """
    from ryu_ai.agents import AgentOrchestrator

    calls: list[str] = []
    seen: list[list] = []

    class _Api:
        def send_message(self, messages, system=None, tools_override=None):
            # An exact marker: the leaf's own system prompt says "coordinator"
            # (it may delegate), so the old ``"coord" in system`` check counted
            # the worker's call as a coordinator turn.
            who = "coord" if COORD_MARK in (system or "") else "worker"
            calls.append(who)
            if who == "worker":
                assert worker_gate.wait(10)
                return {"content": [{"type": "text", "text": "leaf result"}], "stop_reason": "end_turn"}
            n = calls.count("coord")
            seen.append(list(messages))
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
            on_coord_turn(n)
            report = _report_in(messages[-1])
            return {"content": [{"type": "text", "text": f"synth:{report[:40]}"}], "stop_reason": "end_turn"}

    def on_coord_turn(n):
        if n == 3:
            worker_gate.set()

    tools = [{"name": n} for n in ("agent_create", "agent_dispatch", "agent_collect")]
    te = _executor()
    te.current_session_id = lambda: ""
    if before_drain is not None:
        real_drain = te.drain_job_completions

        def drain(owner=None, session=None):
            before_drain(te, owner, calls.count("coord"))
            return real_drain(owner, session)

        te.drain_job_completions = drain
    orch_box: list = []
    real_push = te.push_completion

    def push(text, **kw):
        # The ordering that makes the end-of-turn ``if pending`` gate safe: a
        # worker is still marked in flight while its report is published, so
        # "nothing in flight" always implies "report already queued". Recorded,
        # not asserted: _bg_run swallows exceptions from push.
        te.push_order.append("a2" in orch_box[0]._bg_inflight)
        return real_push(text, **kw)

    te.push_order = []

    te.push_completion = push
    leader = SimpleNamespace(
        api=_Api(), tool_executor=te, project_root=chdir_tmp,
        config=SimpleNamespace(tools=tools, agent_dispatch_timeout=10, backend="", model=""),
    )
    orch = AgentOrchestrator(leader)
    orch_box.append(orch)
    out = orch.handle_tool("agent_create", {"name": "coord", "system_prompt": COORD_MARK, "leader": True, "task": "do"})
    return out, calls, seen, te, orch


def test_coordinator_waits_for_its_background_workers(chdir_tmp):
    """Worker finishes only after the coordinator ends its turn: ``_await_children`` must hold it."""
    out, calls, seen, te, _ = _coordinator_run(chdir_tmp, worker_gate=threading.Event())
    assert te.push_order == [True], "report published while the worker was still marked in flight"
    assert calls.count("coord") == 4, "the end-of-turn wait reopened the loop for one more turn"
    assert _report_in(seen[2][-1]) == "", "gated: the report cannot reach turn 3"
    assert "synth:[AGENT REPORT] a2 'leaf'" in out
    assert te.drain_job_completions(None, "") == []


def test_coordinator_gets_a_report_that_lands_before_its_next_tool_round(chdir_tmp):
    """Worker reports before the dispatch tool round drains: it rides in with the tool result.

    This is the interleaving the old test misread as a lost report; it must be
    integrated on the very next turn and never delivered twice.
    """
    gate = threading.Event()
    gate.set()
    pushed = threading.Event()

    def before_drain(te, owner, coord_turns):
        if owner == "a1" and coord_turns == 2:
            for _ in range(500):
                with te._lock:
                    if any(c.get("owner") == "a1" for c in te._job_completions):
                        pushed.set()
                        return
                threading.Event().wait(0.01)

    out, calls, seen, te, orch = _coordinator_run(chdir_tmp, worker_gate=gate, before_drain=before_drain)
    assert pushed.is_set(), "the worker's push landed before the coordinator's post-dispatch drain"
    assert te.push_order == [True]
    assert calls.count("coord") == 3, "delivered with the tool result, so no extra wait turn"
    assert _report_in(seen[2][-1]).startswith("[AGENT REPORT] a2 'leaf'")
    assert "synth:[AGENT REPORT] a2 'leaf'" in out
    assert te.drain_job_completions("a1", "") == [] and orch.agents["a2"].bg_pending is False


def test_coordinator_timeout_reroutes_straggler_report_to_its_leader(chdir_tmp, monkeypatch):
    """A worker still running at the coordinator's deadline is not lost.

    The coordinator returns marked ``[INCOMPLETE: ...]`` and the worker's report,
    when it lands, goes to the coordinator's dispatcher (the leader here),
    not to the coordinator's id, which nothing drains again.
    """
    from ryu_ai.agents import AgentOrchestrator

    release = threading.Event()
    coord_turns: list[int] = []

    class _Api:
        def send_message(self, messages, system=None, tools_override=None):
            if COORD_MARK not in (system or ""):
                assert release.wait(10)
                return {"content": [{"type": "text", "text": "late leaf result"}], "stop_reason": "end_turn"}
            coord_turns.append(1)
            n = len(coord_turns)
            if n == 1:
                return {"content": [{"type": "tool_use", "id": "u1", "name": "agent_create", "input": {
                    "name": "leaf", "system_prompt": "leafy"}}], "stop_reason": "tool_use"}
            if n == 2:
                return {"content": [{"type": "tool_use", "id": "u2", "name": "agent_dispatch", "input": {
                    "dispatches": [{"agent_id": "a2", "task": "t"}], "background": True}}],
                    "stop_reason": "tool_use"}
            return {"content": [{"type": "text", "text": "partial synthesis"}], "stop_reason": "end_turn"}

    # Shrink the deadline through the signature default, which exists before
    # and after the fix, so the pre-fix code fails on behaviour, not on a name.
    monkeypatch.setattr(AgentOrchestrator._await_children, "__defaults__", (0.3,))
    tools = [{"name": n} for n in ("agent_create", "agent_dispatch", "agent_collect")]
    te = _executor()
    te.current_session_id = lambda: ""
    leader = SimpleNamespace(
        api=_Api(), tool_executor=te, project_root=chdir_tmp,
        config=SimpleNamespace(tools=tools, agent_dispatch_timeout=10, backend="", model=""),
    )
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"name": "coord", "system_prompt": COORD_MARK, "leader": True, "task": "do"})
    assert "partial synthesis" in out
    assert "[INCOMPLETE: 1 worker(s) still running (a2)" in out, "the leader must learn the coordinator returned short"
    assert len(coord_turns) == 3

    release.set()
    done = []
    for _ in range(200):
        done = te.drain_job_completions(None, "")
        if done:
            break
        threading.Event().wait(0.01)
    assert done and done[0]["text"].startswith("[AGENT REPORT] a2 'leaf'"), "straggler report reaches the leader"
    assert "late leaf result" in done[0]["text"]
    assert te._job_completions == [], "nothing left queued for an owner that never drains"
    assert orch._report_to == {} and orch._bg_inflight == set()


def _strand_probe(chdir_tmp, monkeypatch, later_turn, *, max_iterations=None, box=None):
    """Coordinator background-dispatches a gated leaf, then exits via *later_turn*.

    Returns (coordinator output, executor, orchestrator, release event). The
    leaf is still running when the coordinator exits, so its report must be
    re-routed to the leader and the return must say so.
    """
    from ryu_ai.agents import AgentOrchestrator

    release = threading.Event()
    coord_turns: list[int] = []

    class _Api:
        def send_message(self, messages, system=None, tools_override=None):
            if COORD_MARK not in (system or ""):
                assert release.wait(10)
                return {"content": [{"type": "text", "text": "late leaf result"}], "stop_reason": "end_turn"}
            coord_turns.append(1)
            n = len(coord_turns)
            if n == 1:
                return {"content": [{"type": "tool_use", "id": "u1", "name": "agent_create", "input": {
                    "name": "leaf", "system_prompt": "leafy"}}], "stop_reason": "tool_use"}
            if n == 2:
                return {"content": [{"type": "tool_use", "id": "u2", "name": "agent_dispatch", "input": {
                    "dispatches": [{"agent_id": "a2", "task": "t"}], "background": True}}],
                    "stop_reason": "tool_use"}
            return later_turn(n)

    monkeypatch.setattr(AgentOrchestrator._await_children, "__defaults__", (0.3,))
    tools = [{"name": n} for n in ("agent_create", "agent_dispatch", "agent_collect", "agent_list")]
    te = _executor()
    te.current_session_id = lambda: ""
    leader = SimpleNamespace(
        api=_Api(), tool_executor=te, project_root=chdir_tmp,
        config=SimpleNamespace(tools=tools, agent_dispatch_timeout=10, backend="", model=""),
    )
    kw = {} if max_iterations is None else {"max_iterations": max_iterations}
    orch = AgentOrchestrator(leader, **kw)
    if box is not None:
        box.update(te=te, orch=orch, release=release)
    out = orch.handle_tool("agent_create", {"name": "coord", "system_prompt": COORD_MARK, "leader": True, "task": "do"})
    return out, te, orch, release


def _assert_rerouted(out, te, orch, release):
    assert "[INCOMPLETE: 1 worker(s) still running (a2)" in out, "the leader must learn a worker is still out"
    release.set()
    done = []
    for _ in range(200):
        done = te.drain_job_completions(None, "")
        if done:
            break
        threading.Event().wait(0.01)
    assert done and done[0]["text"].startswith("[AGENT REPORT] a2 'leaf'"), "straggler report reaches the leader"
    assert te._job_completions == [], "nothing left queued for an owner that never drains"
    assert orch._report_to == {} and orch._bg_inflight == set()


def test_coordinator_cut_short_by_provider_reroutes_its_workers(chdir_tmp, monkeypatch):
    """Exit A: a provider stop (max_tokens) after a background dispatch still hands workers off."""
    out, te, orch, release = _strand_probe(
        chdir_tmp, monkeypatch,
        lambda n: {"content": [{"type": "text", "text": "truncated synth"}], "stop_reason": "max_tokens"},
    )
    assert "truncated synth" in out and "output cap reached" in out
    _assert_rerouted(out, te, orch, release)


def test_coordinator_at_iteration_cap_reroutes_its_workers_and_keeps_its_report(chdir_tmp, monkeypatch):
    """Exit B: the cap path hands workers off and keeps the report the final call produced."""
    cap = 4

    def later(n):
        if n <= cap:
            return {"content": [{"type": "tool_use", "id": f"l{n}", "name": "agent_list", "input": {}}],
                    "stop_reason": "tool_use"}
        return {"content": [{"type": "text", "text": "capped final report"}], "stop_reason": "end_turn"}

    out, te, orch, release = _strand_probe(chdir_tmp, monkeypatch, later, max_iterations=cap)
    assert "capped final report" in out and "iteration cap reached" in out
    _assert_rerouted(out, te, orch, release)


def test_coordinator_crash_reroutes_its_workers(chdir_tmp, monkeypatch):
    """A coordinator whose turn raises after a background dispatch still hands its worker off."""

    def later(n):
        raise RuntimeError("provider exploded")

    out, te, orch, release = _strand_probe(chdir_tmp, monkeypatch, later)
    assert "Error: agent a1 failed: provider exploded" in out
    _assert_rerouted(out, te, orch, release)


def test_coordinator_base_exception_reroutes_and_propagates_unchanged(chdir_tmp, monkeypatch):
    """A BaseException (sys.exit inside a tool) settles the workers, then re-raises the same object."""
    boom = SystemExit(3)

    def later(n):
        raise boom

    box: dict = {}
    try:
        _strand_probe(chdir_tmp, monkeypatch, later, box=box)
    except SystemExit as exc:
        assert exc is boom, "the original BaseException must propagate, not a wrapper"
    else:
        raise AssertionError("SystemExit was swallowed")
    te, orch = box["te"], box["orch"]
    assert orch._report_to == {"a2": None}, "worker handed to the leader before the thread died"
    box["release"].set()
    done = []
    for _ in range(200):
        done = te.drain_job_completions(None, "")
        if done:
            break
        threading.Event().wait(0.01)
    assert done and done[0]["text"].startswith("[AGENT REPORT] a2 'leaf'")
    assert te._job_completions == [] and orch._report_to == {}


def _wait_report(te, session="orch"):
    for _ in range(100):
        done = te.drain_job_completions(None, session)
        if done:
            return done
        threading.Event().wait(0.05)
    return []


def test_busy_peer_still_reports_back_when_its_turn_ends(tmp_path):
    ryu, peer = _ryu(tmp_path, busy=True)
    peer.messages = [{"role": "assistant", "content": [{"type": "text", "text": "docs checked"}]}]
    assert ryu.dispatch_local("lib", "also check docs")["busy"]
    assert ryu.tool_executor.drain_job_completions(None, "orch") == []
    assert ryu.flush_replies(peer) == 0, "an unseen dispatch must not get this turn's answer"
    ryu.sessions.active = peer
    assert "also check docs" in ryu._drain_inbox()
    assert ryu.flush_replies(peer) == 1
    text = ryu.tool_executor.drain_job_completions(None, "orch")[0]["text"]
    assert text.startswith("[PROJECT REPORT] lib") and "docs checked" in text
    assert ryu.flush_replies(peer) == 0


def test_dispatch_queued_after_last_tool_round_gets_its_own_followup_turn(tmp_path):
    ryu, peer = _ryu(tmp_path)
    ryu.sessions.active = peer
    peer.messages = []
    prompts: list[str] = []

    def fake_run_turn(text, **_kw):
        prompts.append(text)
        if len(prompts) == 1:
            # A peer dispatches while this turn is wrapping up with no tool round left.
            ryu.sessions.active = SimpleNamespace(id="orch", name="orchestration")
            assert ryu.dispatch_local("lib", "also check docs")["busy"]
            ryu.sessions.active = peer
            return SimpleNamespace(stop_reason="end_turn", text="parser fixed", cost_usd=0.0)
        return SimpleNamespace(stop_reason="end_turn", text="docs checked", cost_usd=0.0)

    ryu._run_turn = fake_run_turn
    ryu.send_user_message("fix the parser")
    assert len(prompts) == 2 and "also check docs" in prompts[1]
    reports = [d["text"] for d in ryu.tool_executor.drain_job_completions(None, "orch")]
    assert len(reports) == 1
    assert "docs checked" in reports[0] and "parser fixed" not in reports[0]
    assert "peer" not in ryu._busy_sessions
    assert peer.__dict__["inbox"] == [] and peer.__dict__["queued_replies"] == []


def test_dispatched_turn_reports_its_own_result_once(tmp_path):
    ryu, peer = _ryu(tmp_path)
    ryu.sessions.active = peer
    peer.messages = []
    ryu._run_turn = lambda text, **_kw: SimpleNamespace(stop_reason="end_turn", text="done: " + text[-4:], cost_usd=0.0)
    assert ryu.claim_session(peer)  # dispatch_local's claim, which _run_dispatched_turn inherits
    ryu._run_dispatched_turn(peer, "go go", "lib", lambda body, stop="done", cost=None: ryu.tool_executor.push_completion(body, session="orch"))
    reports = [d["text"] for d in ryu.tool_executor.drain_job_completions(None, "orch")]
    assert reports == ["done: o go"]


def test_second_dispatch_to_idle_peer_queues_instead_of_racing(tmp_path):
    ryu, peer = _ryu(tmp_path)
    gate = threading.Event()
    starts: list[str] = []

    def fake_send(prompt, quiet=False, claimed=False):
        starts.append(prompt)
        gate.wait(5)
        return SimpleNamespace(stop_reason="end_turn", text="ok", cost_usd=0.0)

    ryu.send_user_message = fake_send
    first = ryu.dispatch_local("lib", "one")
    second = ryu.dispatch_local("lib", "two")
    assert not first["busy"] and second["busy"]
    assert "two" in peer.__dict__["inbox"][0]
    gate.set()
    assert _wait_report(ryu.tool_executor)
    for _ in range(100):
        if "peer" not in ryu._busy_sessions:
            break
        threading.Event().wait(0.05)
    # The queued message runs after the first turn, as its follow-up, never beside it.
    assert len(starts) == 2 and "two" in starts[1] and "two" not in starts[0]
    assert "peer" not in ryu._busy_sessions


def test_dispatch_uses_the_turn_host_when_a_ui_is_attached(tmp_path):
    ryu, peer = _ryu(tmp_path)
    hosted: list[tuple] = []
    ryu.turn_host = lambda sess, prompt, reply: hosted.append((sess, prompt, reply))
    res = ryu.dispatch_local("lib", "go")
    assert res["ok"] and hosted and hosted[0][0] is peer
    hosted[0][2]("hosted result", "end_turn")
    text = ryu.tool_executor.drain_job_completions(None, "orch")[0]["text"]
    assert "hosted result" in text and "end_turn" in text


def test_failed_turn_host_releases_the_peer(tmp_path):
    ryu, _ = _ryu(tmp_path)

    def boom(*_a):
        raise RuntimeError("no app")

    ryu.turn_host = boom
    res = ryu.dispatch_local("lib", "go")
    assert not res["ok"] and "no app" in res["error"]
    assert "peer" not in ryu._busy_sessions


def test_local_transcript_reads_an_in_process_project(tmp_path):
    ryu, peer = _ryu(tmp_path)
    peer.messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there"}]
    out = ryu.local_transcript("lib")
    assert out.startswith("lib (in-process, idle)") and "hi there" in out
    assert ryu.local_transcript("nope") is None


def test_project_report_is_capped():
    from ryu_ai.core import format_project_report

    text = format_project_report("lib", "x" * 9000, "end_turn", 0.5)
    assert text.startswith("[PROJECT REPORT] lib — end_turn, $0.5000")
    assert "report truncated" in text and len(text) < 6200
    assert format_project_report("lib", "").endswith("(no final report)")


def test_socket_dispatch_carries_a_reply_address(monkeypatch):
    from ryu_ai import projects as proj

    sent: list[dict] = []
    inst = proj.ProjectInstance(path="/p/api", name="api", socket="/tmp/x.sock", alive=True)
    monkeypatch.setattr(proj, "_resolve", lambda target: inst)
    monkeypatch.setattr(proj, "request", lambda sock, payload, timeout=0: sent.append(payload) or {"ok": True})
    proj.send_prompt("api", "go", reply_to={"socket": "/tmp/me.sock", "session": "s1"})
    assert sent[-1]["reply_to"] == {"socket": "/tmp/me.sock", "session": "s1"}
    assert proj.send_report({"socket": "/tmp/me.sock", "session": "s1"}, "[PROJECT REPORT] api")
    assert sent[-1] == {"op": "report", "session": "s1", "text": "[PROJECT REPORT] api"}
    assert not proj.send_report({}, "x")


def test_dispatch_local_refuses_self(tmp_path):
    ryu, peer = _ryu(tmp_path)
    ryu.sessions.active = peer
    res = ryu.dispatch_local("lib", "x")
    assert res["skipped"] and not res["ok"]
