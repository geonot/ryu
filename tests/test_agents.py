"""Tests for multi-agent orchestration (ryu_ai.agents).

Uses FakeBackend so no network is required. The orchestrator only needs a
duck-typed leader with .api, .config, .tool_executor — built via SimpleNamespace.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ryu_ai.agents import (
    AGENT_TOOL_NAMES,
    SUBAGENT_BASE_TOOLS,
    AgentOrchestrator,
    AgentStatus,
    FileClaimRegistry,
    _write_paths_of,
    format_transcript,
)
from tests.conftest import FakeBackend

TOOLS_JSON = Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json"


def _text_response(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


def _tool_response(name: str, inp: dict, tool_id: str = "t1") -> dict[str, Any]:
    return {
        "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": inp}],
        "stop_reason": "tool_use",
    }


class _RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def exec_tool(self, tool_use: dict) -> str:
        self.calls.append(tool_use)
        return f"ran {tool_use.get('name')}"


def _make_leader(responses: list[dict] | None = None):
    tools = json.loads(TOOLS_JSON.read_text())
    return SimpleNamespace(
        api=FakeBackend(responses),
        config=SimpleNamespace(tools=tools),
        tool_executor=_RecordingExecutor(),
    )


@pytest.fixture
def orch(chdir_tmp):
    return AgentOrchestrator(_make_leader())


def test_create_requires_name_and_prompt(orch):
    assert orch.handle_tool("agent_create", {}).startswith("Error")
    assert orch.handle_tool("agent_create", {"name": "x"}).startswith("Error")


def test_create_registers_agent(orch):
    out = orch.handle_tool("agent_create", {"name": "tester", "system_prompt": "You test."})
    assert "a1" in out
    assert orch.agents["a1"].name == "tester"
    assert orch.agents["a1"].depth == 1


def test_recursive_create_increments_depth(orch):
    orch.handle_tool("agent_create", {"name": "p", "system_prompt": "x"})
    orch.handle_tool("agent_create", {"name": "c", "system_prompt": "x"}, caller_id="a1")
    assert orch.agents["a2"].depth == 2
    assert orch.agents["a2"].parent_id == "a1"


def test_depth_cap_enforced(orch):
    orch.max_depth = 1
    orch.handle_tool("agent_create", {"name": "p", "system_prompt": "x"})
    out = orch.handle_tool("agent_create", {"name": "c", "system_prompt": "x"}, caller_id="a1")
    assert "max agent depth" in out


def test_dispatch_unknown_agent_fails(orch):
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a9", "task": "x"}]})
    assert "Unknown agent" in out


def test_dispatch_runs_loop_and_aggregates(chdir_tmp):
    leader = _make_leader([_text_response("report-A"), _text_response("report-B")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "one", "system_prompt": "x"})
    orch.handle_tool("agent_create", {"name": "two", "system_prompt": "x"})
    out = orch.handle_tool(
        "agent_dispatch",
        {
            "dispatches": [
                {"agent_id": "a1", "task": "do A"},
                {"agent_id": "a2", "task": "do B"},
            ]
        },
    )
    assert "report-A" in out and "report-B" in out
    assert "all dispatches complete" in out
    assert orch.agents["a1"].status is AgentStatus.DONE
    assert orch.agents["a2"].status is AgentStatus.DONE


def test_subagent_tool_calls_route_to_executor(chdir_tmp):
    leader = _make_leader(
        [
            _tool_response("bash", {"command": "ls"}),
            _text_response("done with ls"),
        ]
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "list"}]})
    assert "done with ls" in out
    assert leader.tool_executor.calls[0]["name"] == "bash"


def test_subagent_toolset_restricted(orch):
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    sub = orch.agents["a1"]
    names = {t["name"] for t in orch._tools_for(sub)}
    assert "finish" not in names and "clear_context" not in names
    assert names <= (SUBAGENT_BASE_TOOLS | AGENT_TOOL_NAMES)
    sub.depth = orch.max_depth
    names_at_cap = {t["name"] for t in orch._tools_for(sub)}
    assert not (names_at_cap & (AGENT_TOOL_NAMES - {"advisory"}))


def test_agent_send_continues_conversation(chdir_tmp):
    leader = _make_leader([_text_response("first"), _text_response("second")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t1"}]})
    out = orch.handle_tool("agent_send", {"agent_id": "a1", "message": "clarify"})
    assert "second" in out


def test_agent_send_self_message_blocked(orch):
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_send", {"agent_id": "a1", "message": "hi"}, caller_id="a1")
    assert "cannot message itself" in out


def test_peer_message_attributes_sender(chdir_tmp):
    leader = _make_leader([_text_response("reply-from-peer")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "alpha", "system_prompt": "x"})
    orch.handle_tool("agent_create", {"name": "beta", "system_prompt": "y"})
    out = orch.handle_tool("agent_send", {"agent_id": "a2", "message": "do the thing"}, caller_id="a1")
    assert "reply-from-peer" in out
    beta = orch.agents["a2"]
    first_user = beta.messages[0]["content"][0]["text"]
    assert "Message from peer agent 'alpha' (a1)" in first_user


def test_leader_message_attributed(chdir_tmp):
    leader = _make_leader([_text_response("ok")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_send", {"agent_id": "a1", "message": "fix it"}, caller_id=None)
    w = orch.agents["a1"]
    assert "Message from your leader" in w.messages[0]["content"][0]["text"]


def test_drive_tools_leader_only(orch):
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    worker = orch.agents["a1"]
    names = {t["name"] for t in orch._tools_for(worker)}
    assert not (names & {"drive_start", "drive_status", "drive_close"})
    orch.handle_tool("agent_create", {"name": "L", "system_prompt": "x", "leader": True})
    coord = orch.agents["a2"]
    lnames = {t["name"] for t in orch._tools_for(coord)}
    assert {"drive_start", "drive_status", "drive_close"} <= lnames


def test_drive_start_status_close(chdir_tmp, monkeypatch):
    import ryu_ai.autodrive as ad

    def fake_run(ryu, goal, *, max_rounds, use_tools, on_turn, on_report, transcript_path):
        on_report("milestone reached")
        return ad.DriveResult(
            goal=goal,
            status="achieved",
            rounds=2,
            transcript=[],
            final_driver_message="all done [[GOAL ACHIEVED]]",
        )

    monkeypatch.setattr(ad, "run_auto_drive", fake_run)
    orch = AgentOrchestrator(_make_leader())
    out = orch.handle_tool("drive_start", {"goal": "ship it"})
    assert "Started drive unit d1" in out
    status = orch.handle_tool("drive_status", {"drive_id": "d1", "wait": 5})
    assert "achieved" in status
    assert "milestone reached" in status
    closed = orch.handle_tool("drive_close", {"drive_id": "d1"})
    assert "achieved" in closed and "d1" in closed


def test_drive_status_lists_all(orch):
    out = orch.handle_tool("drive_status", {})
    assert "No drive units" in out


def test_extract_leader_report():
    from ryu_ai.autodrive import extract_leader_report

    assert extract_leader_report("nothing here") is None
    assert extract_leader_report("[[REPORT TO LEADER]] db migrated") == "db migrated"


def test_iteration_cap_halts(chdir_tmp):
    looping = [_tool_response("bash", {"command": "ls"}, f"t{i}") for i in range(99)]
    leader = _make_leader(looping)
    orch = AgentOrchestrator(leader, max_iterations=3)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t"}]})
    assert "iteration cap" in out


def test_iteration_cap_forces_final_report(chdir_tmp):
    looping = [_tool_response("bash", {"command": "ls"}, f"t{i}") for i in range(4)]
    final = {
        "content": [
            {"type": "text", "text": "FINDINGS: x is broken"},
            {"type": "tool_use", "id": "tz", "name": "bash", "input": {"command": "ls"}},
        ],
        "stop_reason": "tool_use",
    }
    leader = _make_leader([*looping, final])
    orch = AgentOrchestrator(leader, max_iterations=4)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t"}]})
    assert "FINDINGS: x is broken" in out
    assert "iteration cap" in out
    sent = leader.api.calls
    assert len(sent) == 5
    warned = [
        b.get("text", "")
        for m in sent[2]["messages"]
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        for b in m["content"]
    ]
    assert any("2 rounds left" in t for t in warned)
    last_user = [m for m in sent[4]["messages"] if m.get("role") == "user"][-1]
    assert any("Tools are disabled" in b.get("text", "") for b in last_user["content"])
    sub = orch.agents["a1"]
    assert all(b.get("type") != "tool_use" for b in sub.messages[-1]["content"])


def test_list_and_get(orch):
    assert "No agents" in orch.handle_tool("agent_list", {})
    orch.handle_tool("agent_create", {"name": "tester", "system_prompt": "secret-instructions"})
    assert "tester" in orch.handle_tool("agent_list", {})
    got = orch.handle_tool("agent_get", {"agent_id": "a1"})
    assert "secret-instructions" in got


def test_event_callback_fires(chdir_tmp):
    leader = _make_leader([_text_response("ok")])
    orch = AgentOrchestrator(leader)
    events: list[dict] = []
    orch.on_event = events.append
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t"}]})
    kinds = [e["event"] for e in events]
    assert "create" in kinds and "start" in kinds and "finish" in kinds


def test_persistence_written(chdir_tmp):
    leader = _make_leader([_text_response("ok")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t"}]})
    assert (chdir_tmp / ".ryu" / "agents" / "a1.yaml").exists()


def test_create_from_template_seeds_name_and_prompt(orch):
    out = orch.handle_tool("agent_create", {"template": "code-reviewer"})
    assert "a1" in out and "code-reviewer" in out
    sub = orch.agents["a1"]
    assert sub.name == "code-reviewer"
    assert "senior code reviewer" in sub.system_prompt
    assert sub.leader is False


def test_create_from_template_explicit_fields_override(orch):
    orch.handle_tool(
        "agent_create",
        {"template": "code-reviewer", "name": "picky", "system_prompt": "be picky"},
    )
    sub = orch.agents["a1"]
    assert sub.name == "picky"
    assert sub.system_prompt == "be picky"


def test_create_from_coordinator_template_is_leader_tier(orch):
    out = orch.handle_tool("agent_create", {"template": "coordinator"})
    assert "leader-tier coordinator" in out
    assert orch.agents["a1"].leader is True


def test_create_unknown_template_errors_and_lists_available(orch):
    out = orch.handle_tool("agent_create", {"template": "no-such-thing"})
    assert out.startswith("Error: unknown template 'no-such-thing'")
    for name in ("code-reviewer", "coordinator", "test-writer"):
        assert name in out
    assert not orch.agents, "no agent registered on template failure"


def test_leader_below_cap_gets_agent_create(orch):
    orch.handle_tool("agent_create", {"name": "L", "system_prompt": "x", "leader": True})
    coord = orch.agents["a1"]
    assert coord.depth < orch.max_depth
    names = {t["name"] for t in orch._tools_for(coord)}
    assert "agent_create" in names and "agent_dispatch" in names


def test_leader_at_depth_cap_loses_agent_create(orch):
    """Leader tier is a toolset grant, not an exemption from the recursion
    bound: at depth == max_depth even a coordinator gets no delegation."""
    orch.handle_tool("agent_create", {"name": "L", "system_prompt": "x", "leader": True})
    coord = orch.agents["a1"]
    coord.depth = orch.max_depth
    names = {t["name"] for t in orch._tools_for(coord)}
    assert "agent_create" not in names
    assert "agent_dispatch" not in names
    assert "task_create" in names and "bash" in names


def test_format_transcript_renders_blocks():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "thinking"},
                {"type": "tool_use", "id": "t", "name": "bash", "input": {"command": "ls"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "files"}]},
    ]
    out = format_transcript(msgs)
    assert "[user] hi" in out and "bash(command=ls)" in out and "← files" in out


def test_claim_overlap_reports_conflict(chdir_tmp):
    reg = FileClaimRegistry()
    assert reg.claim("a1:alpha", ["src/x.py"]) == []
    conflicts = reg.claim("a2:beta", ["src/x.py", "src/y.py"])
    assert len(conflicts) == 1
    assert "src/x.py" in conflicts[0]
    assert "a1:alpha" in conflicts[0]
    assert not any("y.py" in c for c in conflicts)


def test_claim_same_owner_is_not_a_conflict(chdir_tmp):
    reg = FileClaimRegistry()
    reg.claim("a1:alpha", ["src/x.py"])
    assert reg.claim("a1:alpha", ["src/x.py"]) == []


def test_claims_normalize_paths(chdir_tmp):
    """Different spellings of the same file collide (resolve()-based keys)."""
    reg = FileClaimRegistry()
    reg.claim("a1:alpha", ["src/x.py"])
    conflicts = reg.claim("a2:beta", ["./src/../src/x.py"])
    assert len(conflicts) == 1 and "a1:alpha" in conflicts[0]


def test_release_clears_only_that_owners_claims(chdir_tmp):
    reg = FileClaimRegistry()
    reg.claim("a1:alpha", ["src/x.py"])
    reg.claim("a2:beta", ["src/z.py"])
    reg.release("a1:alpha")
    assert reg.claim("a2:beta", ["src/x.py"]) == []
    assert any("a2:beta" in c for c in reg.claim("a3:gamma", ["src/z.py"]))


def test_write_paths_of_multi_file_edit_dedupes_and_sorts():
    inp = {"edits": [{"path": "b.py"}, {"path": "a.py"}, {"path": "b.py"}, {"old_str": "x"}]}
    assert _write_paths_of("multi_file_edit", inp) == ["a.py", "b.py"]


def test_write_paths_of_multi_file_edit_commands():
    assert _write_paths_of("multi_file_edit", {"edits": [{"command": "create", "path": "new.py", "file_text": "x"}]}) == ["new.py"]
    assert _write_paths_of("multi_file_edit", {"edits": [{"command": "undo", "path": "a.py"}]}) == ["a.py"]
    assert _write_paths_of("multi_file_edit", {"edits": [{"command": "create"}]}) == []


def test_write_paths_of_read_only_tools_return_nothing():
    assert _write_paths_of("bash", {"command": "rm -rf /tmp/x"}) == []
    assert _write_paths_of("multi_file_read", {"files": [{"path": "a.py"}]}) == []
    assert _write_paths_of("search_files", {"query": "x"}) == []


# --- per-agent model/backend override ---------------------------------------


def test_no_override_inherits_leader(orch):
    """Empty model/backend is the old behaviour, byte for byte."""
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    sub = orch.agents["a1"]
    assert (sub.model, sub.backend) == ("", "")


def test_model_override_recorded_and_aliased(orch):
    """A profile alias expands to the id that will actually be billed."""
    out = orch.handle_tool(
        "agent_create",
        {"name": "cheap", "system_prompt": "x", "backend": "venice", "model": "v4.1-flash"},
    )
    assert not out.startswith("Error"), out
    assert orch.agents["a1"].model == "deepseek-v4-1-flash-1017"
    assert "deepseek-v4-1-flash-1017" in out


def test_unknown_backend_rejected_at_create(orch):
    """A typo fails in the tool result the model reads, not inside a thread later."""
    out = orch.handle_tool(
        "agent_create", {"name": "w", "system_prompt": "x", "backend": "nonsense"}
    )
    assert out.startswith("Error: unknown backend")
    assert "nonsense" in out
    assert "a1" not in orch.agents


def test_create_does_not_construct_a_backend(orch, monkeypatch):
    """Creating agents must not require credentials for the target backend.

    Resolving the name only is the point: twenty queued workers should not
    open twenty clients (or fail at create time on a missing key).
    """
    import ryu_ai.agents as agents_mod

    def boom(*a, **k):  # pragma: no cover - only runs on regression
        raise AssertionError("create_backend must not run during agent_create")

    monkeypatch.setattr(agents_mod, "create_backend", boom)
    out = orch.handle_tool(
        "agent_create", {"name": "w", "system_prompt": "x", "backend": "venice", "model": "coder"}
    )
    assert not out.startswith("Error"), out


def test_backend_client_is_cached_per_pair(orch, monkeypatch):
    """Same (backend, model) shares one client; a different model does not."""
    import ryu_ai.agents as agents_mod

    built: list[tuple[str, str]] = []

    class _Client:
        def send_message(self, messages, system=None, tools_override=None):
            return _text_response("ok")

    def fake_create(cfg):
        built.append((cfg.backend, cfg.model))
        return _Client()

    monkeypatch.setattr(agents_mod, "create_backend", fake_create)
    first = orch._backend_for("venice", "coder")
    second = orch._backend_for("venice", "coder")
    third = orch._backend_for("venice", "reasoning")
    assert first[2] is second[2], "identical pair must reuse the client"
    assert first[2] is not third[2], "different model must not share the client"
    assert len(built) == 2


def test_override_agent_uses_its_own_backend(chdir_tmp, monkeypatch):
    """The worker talks to its overridden model, not the leader's backend."""
    import ryu_ai.agents as agents_mod

    seen: list[str] = []

    class _Client:
        def __init__(self, tag):
            self.tag = tag

        def send_message(self, messages, system=None, tools_override=None):
            seen.append(self.tag)
            return _text_response(f"report from {self.tag}")

    monkeypatch.setattr(
        agents_mod,
        "create_backend",
        lambda cfg: _Client(cfg.model),
    )
    leader = _make_leader([])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x", "model": "cheap-model"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert "report from cheap-model" in out
    # The leader's own backend was never consulted for the worker turn.
    assert not leader.api.calls


def test_snapshot_and_transcript_surface_the_model(orch):
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x", "model": "cheap-model"})
    snap = orch.snapshot()
    assert snap[0]["model"] == "cheap-model"
    assert "model cheap-model" in orch.get_transcript("a1")


# --- agent_create with task: create AND dispatch in one call -----------------


def test_create_with_task_runs_it_and_returns_report(chdir_tmp):
    """One call spawns the agent and gets the report — no idle agent in between."""
    leader = _make_leader([_text_response("reviewed: looks good")])
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool(
        "agent_create",
        {"name": "reviewer", "system_prompt": "review", "task": "review the diff"},
    )
    assert not out.startswith("Error"), out
    assert "Created agent a1" in out, "the caller still learns the id it can follow up on"
    assert "reviewed: looks good" in out, "the task's report must be in the same result"
    assert "all dispatches complete" in out
    assert orch.agents["a1"].status is AgentStatus.DONE
    assert orch.agents["a1"].result == "reviewed: looks good"
    assert "Dispatch work with agent_dispatch" not in out, (
        "the dispatch hint would contradict the report printed right below it"
    )
    # The task text actually reached the worker as its user turn. (FakeBackend
    # records the live messages list, so index 0 — not -1 — is the user turn
    # once the assistant reply has been appended.)
    sent = leader.api.calls[0]["messages"][0]["content"][0]["text"]
    assert sent == "review the diff"


def test_create_without_task_leaves_agent_idle(chdir_tmp):
    """Omitting task is the old behaviour, unchanged: no work is started."""
    leader = _make_leader([])
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"name": "idle", "system_prompt": "x"})
    assert "Created agent a1" in out
    assert "Dispatch work with agent_dispatch" in out, "idle agents still get the how-to"
    assert "all dispatches complete" not in out
    assert orch.agents["a1"].status is AgentStatus.IDLE
    assert leader.api.calls == [], "no backend turn may run without a task"


def test_create_with_task_seeds_from_template(chdir_tmp):
    """task composes with template: name/prompt from the template, task runs."""
    leader = _make_leader([_text_response("template report")])
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"template": "code-reviewer", "task": "audit auth.py"})
    assert not out.startswith("Error"), out
    assert "template report" in out
    sub = orch.agents["a1"]
    assert sub.name == "code-reviewer"
    assert sub.status is AgentStatus.DONE


def test_create_with_task_on_error_registers_nothing(chdir_tmp):
    """A failed create must not leak a half-made agent just because task was set."""
    leader = _make_leader([])
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"task": "t"})
    assert out.startswith("Error"), out
    assert not orch.agents
    assert leader.api.calls == []


def test_create_with_task_reports_worker_error(chdir_tmp):
    """A crashing worker's failure surfaces in the combined result, not silence."""

    class _Boom:
        def __init__(self):
            self.calls = []

        def send_message(self, messages, system=None, tools_override=None):
            self.calls.append(messages)
            raise RuntimeError("boom")

    leader = _make_leader([])
    leader.api = _Boom()
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x", "task": "do it"})
    assert "Created agent a1" in out, "the agent was still created and is followable"
    assert "failed" in out and "boom" in out, out
    assert orch.agents["a1"].status is AgentStatus.ERROR


def test_run_template_still_dispatches_after_refactor(chdir_tmp):
    """Regression: agent_create(template=..., task=...) runs built-in templates."""
    leader = _make_leader([_text_response("templated report")])
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"template": "test-writer", "task": "write tests"})
    assert "templated report" in out
    assert orch.agents["a1"].name == "test-writer"
    assert orch.agents["a1"].status is AgentStatus.DONE


def test_run_template_unknown_template_registers_nothing(chdir_tmp):
    leader = _make_leader([])
    orch = AgentOrchestrator(leader)
    out = orch.handle_tool("agent_create", {"template": "nope", "task": "x"})
    assert out.startswith("Error: unknown template")
    assert not orch.agents


def test_task_is_declared_in_the_create_schema():
    """The model can only pass task if it is in the schema it was given."""
    tools = json.loads(TOOLS_JSON.read_text())
    spec = next(t for t in tools if t["name"] == "agent_create")
    task = spec["input_schema"]["properties"]["task"]
    assert task["type"] == "string"
    assert "drive_start" in task["description"], "the blocking contract must be stated"


# --- background dispatch: fan out, keep working, collect later ---------------


def _wait_bg(orch, timeout: float = 5.0) -> None:
    """Spin until every background dispatch thread has finished."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with orch._lock:
            if not orch._bg_inflight:
                return
        time.sleep(0.005)
    raise AssertionError("background dispatch did not finish in time")


def test_background_dispatch_returns_before_the_work_finishes(chdir_tmp):
    """The whole point: the call returns handles instead of waiting."""
    import threading

    gate = threading.Event()

    class _Slow:
        def send_message(self, messages, system=None, tools_override=None):
            gate.wait(5)
            return _text_response("slow report")

    leader = _make_leader([])
    leader.api = _Slow()
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "long job"}], "background": True},
    )
    # Returned while the worker is still blocked on the gate.
    assert "Started 1 background dispatch" in out
    assert "a1" in out
    assert "Do not poll" in out
    assert orch.agents["a1"].status is AgentStatus.RUNNING
    gate.set()
    _wait_bg(orch)
    assert orch.agents["a1"].result == "slow report"


def test_collect_returns_report_then_clears_it(chdir_tmp):
    orch = AgentOrchestrator(_make_leader([_text_response("bg report")]))
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True},
    )
    _wait_bg(orch)
    first = orch.handle_tool("agent_collect", {})
    assert "bg report" in first
    assert "a1" in first
    assert orch.agents["a1"].bg_pending is False
    second = orch.handle_tool("agent_collect", {})
    assert "bg report" not in second, "a collected report must not be served twice"
    assert "No background reports pending" in second


def test_collect_reports_still_running_without_polling_advice(chdir_tmp):
    import threading

    gate = threading.Event()

    class _Slow:
        def send_message(self, messages, system=None, tools_override=None):
            gate.wait(5)
            return _text_response("later")

    leader = _make_leader([])
    leader.api = _Slow()
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True},
    )
    out = orch.handle_tool("agent_collect", {})
    assert "No reports ready yet" in out
    assert "a1" in out and "Still running" in out
    assert "Keep working" in out, "must steer away from a tight polling loop"
    gate.set()
    _wait_bg(orch)


def test_background_completion_posts_an_advisory(chdir_tmp):
    """The advisory is how the leader learns without polling: the digest is
    injected into its prompt every turn."""
    orch = AgentOrchestrator(_make_leader([_text_response("done")]))
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True},
    )
    _wait_bg(orch)
    digest = orch.advisory_digest()
    assert "report ready" in digest
    assert "agent_collect" in digest


def test_background_sets_pending_and_list_surfaces_it(chdir_tmp):
    orch = AgentOrchestrator(_make_leader([_text_response("r")]))
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True},
    )
    _wait_bg(orch)
    assert orch.snapshot()[0]["bg_pending"] is True


def test_cannot_redispatch_an_agent_with_a_background_run_in_flight(chdir_tmp):
    import threading

    gate = threading.Event()

    class _Slow:
        def send_message(self, messages, system=None, tools_override=None):
            gate.wait(5)
            return _text_response("x")

    leader = _make_leader([])
    leader.api = _Slow()
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True},
    )
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "again"}]})
    assert "background dispatch in flight" in out, out
    gate.set()
    _wait_bg(orch)


def test_background_rejects_the_same_agent_twice_in_one_call(chdir_tmp):
    orch = AgentOrchestrator(_make_leader([]))
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool(
        "agent_dispatch",
        {
            "dispatches": [
                {"agent_id": "a1", "task": "a"},
                {"agent_id": "a1", "task": "b"},
            ]
        },
    )
    assert "appears twice" in out
    assert orch.agents["a1"].status is AgentStatus.IDLE


def test_collect_is_scoped_to_the_caller(chdir_tmp):
    """A subagent must not be able to read (and clear) a sibling's report."""
    orch = AgentOrchestrator(_make_leader([_text_response("peer report")]))
    orch.handle_tool("agent_create", {"name": "sib", "system_prompt": "x"})
    orch.handle_tool(
        "agent_dispatch",
        {"dispatches": [{"agent_id": "a1", "task": "go"}], "background": True},
    )
    _wait_bg(orch)
    out = orch.handle_tool("agent_collect", {"agent_id": "a1"}, caller_id="a9")
    assert "not yours to collect" in out
    # The leader can still collect it.
    assert "peer report" in orch.handle_tool("agent_collect", {})


def test_background_unknown_agent_errors(chdir_tmp):
    orch = AgentOrchestrator(_make_leader([]))
    out = orch.handle_tool(
        "agent_dispatch", {"dispatches": [{"agent_id": "a9", "task": "x"}], "background": True}
    )
    assert "Unknown agent" in out


def test_collect_unknown_agent_errors(chdir_tmp):
    orch = AgentOrchestrator(_make_leader([]))
    assert "Unknown agent" in orch.handle_tool("agent_collect", {"agent_id": "a9"})


def test_blocking_dispatch_is_unchanged_by_the_background_option(chdir_tmp):
    orch = AgentOrchestrator(_make_leader([_text_response("sync report")]))
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert "sync report" in out and "all dispatches complete" in out
    assert orch.agents["a1"].bg_pending is False, "blocking dispatch leaves nothing pending"


def test_background_is_declared_in_the_schemas():
    tools = json.loads(TOOLS_JSON.read_text())
    disp = next(t for t in tools if t["name"] == "agent_dispatch")
    assert disp["input_schema"]["properties"]["background"]["type"] == "boolean"
    assert "agent_collect" in disp["description"]
    collect = next(t for t in tools if t["name"] == "agent_collect")
    assert collect["input_schema"]["required"] == []


# ---------------------------------------------------------------------------
# Subagent tool results must be bounded, exactly like the leader's.
#
# Regression: `_loop` appended `exec_tool` output verbatim, so one `grep -rn`
# over MB-scale JSON put ~6.8MB — ~2.9M tokens — into a worker's permanent
# history. Every later request was rejected at the API (1M-token limit) before
# the worker could run, which stalled a whole auto-drive run.
# ---------------------------------------------------------------------------


def _make_leader_with_real_executor(tmp_path, responses, body: str):
    """A leader whose executor is real, so ``prepare_result``/``apply_stubs`` exist."""
    from ryu_ai.tools import ToolExecutor

    tools = json.loads(TOOLS_JSON.read_text())
    leader = SimpleNamespace(
        api=FakeBackend(responses),
        config=SimpleNamespace(
            tools=tools,
            data_root=tmp_path,
            dangerous_commands="yolo",
            shell_timeout=30,
            permission_mode="yolo",
            sandbox="none",
            get_effective_commands=lambda: {
                "build": "",
                "run": "",
                "test": "",
                "lint": "",
                "lint_fix": "",
            },
        ),
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    te = ToolExecutor(leader)
    te.exec_tool = lambda tu: body  # stand-in for a huge shell result
    leader.tool_executor = te
    return leader, te


def _huge(n: int = 500_000) -> str:
    return "\n".join(f"{i:06d} " + "x" * 40 for i in range(n // 45))


def test_subagent_result_is_bounded_before_entering_history(chdir_tmp):
    body = _huge()
    leader, te = _make_leader_with_real_executor(
        chdir_tmp,
        [_tool_response("bash", {"command": "grep -rn x ."}), _text_response("done")],
        body,
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})

    # What the model was shown is capped; the body never ships whole.
    seen = leader.api.calls[-1]["messages"]
    results = [
        b
        for m in seen
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    ]
    assert results, "the tool result should still reach the model"
    # The backend holds the message list by reference, so by inspection time
    # the stub has already been swapped in for the turn after. Either shape is
    # correct; what must never happen is the full body shipping.
    inline = results[0]["content"]
    assert len(inline) <= te._MAX_INLINE_RESULT_BYTES + 400
    assert te._STUB_MARK in inline
    assert "full text:" in inline.lower()


def test_subagent_oversized_result_is_stubbed_on_the_next_turn(chdir_tmp):
    body = _huge()
    leader, te = _make_leader_with_real_executor(
        chdir_tmp,
        [_tool_response("bash", {"command": "grep -rn x ."}), _text_response("done")],
        body,
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})

    sub = orch.agents["a1"]
    contents = [
        b["content"]
        for m in sub.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    ]
    assert contents, "the tool result should be in the worker's history"
    assert contents[0].startswith(te._STUB_MARK), "the body must become a stub, not stay resident"
    assert len(contents[0]) < 2_500, "the stub keeps only a short excerpt of the body"

    # The stub still points at the full text, so nothing is lost.
    rid = contents[0].split(te._STUB_MARK, 1)[1].split("]", 1)[0]
    revived = te._exec_fetch_result({"id": rid})
    assert body in revived


def test_agent_hook_applies_the_policy_after_each_turn(chdir_tmp):
    """The stub is queued by the turn that produced it and drained by the next."""
    body = _huge()
    leader, te = _make_leader_with_real_executor(
        chdir_tmp,
        [_tool_response("bash", {"command": "ls"}), _text_response("done")],
        body,
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert te._stub_queue == {}, "the queue must be drained, not left pending"


def test_duck_typed_executor_without_prepare_result_still_runs(chdir_tmp):
    """An executor exposing only ``exec_tool`` (tests, custom leaders) must work."""
    leader = _make_leader(
        [_tool_response("bash", {"command": "ls"}), _text_response("plain done")]
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert "plain done" in out


# --- agent project scoping (cwd correctness) ---------------------------------
#
# Agent work is done on behalf of a SESSION, so it must land in that session's
# project. Two separate ways it used to land somewhere else: the three
# ``Path.cwd()`` reads targeted the directory the process booted in, and worker
# threads started with an empty contextvars context, so the turn binding was
# invisible and every project-scoped read fell back to the active session —
# the orchestrator's project, not the dispatching one's.


def test_agent_threads_inherit_the_turn_context(chdir_tmp):
    """A background worker must see the dispatching turn's contextvars.

    A bare ``threading.Thread`` starts with an EMPTY context, which is how a
    subagent dispatched from project B ended up acting on project A.
    """
    import contextvars

    var: contextvars.ContextVar[str | None] = contextvars.ContextVar("probe", default=None)
    var.set("project-B")
    seen: list[str | None] = []

    orch = AgentOrchestrator(_make_leader())
    t = orch._start_thread(lambda: seen.append(var.get()))
    t.join(5)
    assert seen == ["project-B"], "worker thread did not inherit the turn context"


def test_pool_dispatch_inherits_the_turn_context(chdir_tmp):
    """Parallel dispatch runs each job in a copy of the caller's context."""
    import contextvars

    var: contextvars.ContextVar[str | None] = contextvars.ContextVar("probe", default=None)
    var.set("project-B")
    seen: list[tuple[str, str | None]] = []

    orch = AgentOrchestrator(_make_leader([_text_response("a"), _text_response("b")]))
    orch.handle_tool("agent_create", {"name": "one", "system_prompt": "x"})
    orch.handle_tool("agent_create", {"name": "two", "system_prompt": "x"})
    orig = orch._run

    def spy(sub, task):
        seen.append((sub.id, var.get()))
        return orig(sub, task)

    orch._run = spy
    orch.handle_tool(
        "agent_dispatch",
        {
            "dispatches": [
                {"agent_id": "a1", "task": "A"},
                {"agent_id": "a2", "task": "B"},
            ]
        },
    )
    assert seen == [("a1", "project-B"), ("a2", "project-B")]


def test_agent_paths_use_the_project_root_not_the_ambient_cwd(chdir_tmp, tmp_path_factory):
    """Agent state files land in the session's project, not the boot directory."""
    project = tmp_path_factory.mktemp("project-b")
    leader = _make_leader([_text_response("ok")])
    leader.project_root = project
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert (project / ".ryu" / "agents" / "a1.yaml").exists()
    assert not (chdir_tmp / ".ryu" / "agents" / "a1.yaml").exists()


# --- messages to a running agent land in its prompt tail ----------------------


def test_send_to_running_agent_queues_instead_of_refusing(chdir_tmp, monkeypatch):
    """A correction must reach a busy agent, not "try again when it finishes".

    Refusing the send made the caller poll a status it could not see — the exact
    round trip a push channel exists to remove. The message is rendered into the
    agent's prompt tail on its next iteration.
    """
    leader = _make_leader([])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    sub = orch.agents["a1"]
    sub.status = AgentStatus.RUNNING

    out = orch.handle_tool("agent_send", {"agent_id": "a1", "message": "stop and use plan B"})
    assert not out.startswith("Error"), out
    assert "mid-turn" in out
    assert list(sub.inbox)[-1]["text"] == "stop and use plan B"

    # And it is actually rendered where the model will read it.
    system = orch._system_for(sub)
    assert "Messages while you were working" in system
    assert "stop and use plan B" in system


def test_inbox_is_drained_after_the_request_that_carried_it(chdir_tmp):
    """Delivered once: the message is cleared after the send that rendered it."""
    leader = _make_leader(
        [
            _tool_response("bash", {"command": "ls"}, "t1"),
            _text_response("done"),
        ]
    )
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    sub = orch.agents["a1"]
    sub.status = AgentStatus.RUNNING
    orch.handle_tool("agent_send", {"agent_id": "a1", "message": "use plan B"})
    sub.status = AgentStatus.IDLE

    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert "done" in out
    assert not sub.inbox, "the message was delivered and must not be re-sent"


def test_inbox_message_arriving_mid_request_is_kept(chdir_tmp):
    """A message that lands while the request is in flight was not in it."""
    leader = _make_leader([_text_response("done")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    sub = orch.agents["a1"]
    sub.inbox.append({"from": "leader", "text": "first"})
    real_send = leader.api.send_message

    def send(*args, **kwargs):
        sub.inbox.append({"from": "leader", "text": "late"})
        return real_send(*args, **kwargs)

    leader.api.send_message = send
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "go"}]})
    assert [m["text"] for m in sub.inbox] == ["late"]
