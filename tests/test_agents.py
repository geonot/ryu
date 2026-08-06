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


# ── creation ───────────────────────────────────────────────────────────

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


# ── dispatch ───────────────────────────────────────────────────────────

def test_dispatch_unknown_agent_fails(orch):
    out = orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a9", "task": "x"}]})
    assert "Unknown agent" in out


def test_dispatch_runs_loop_and_aggregates(chdir_tmp):
    leader = _make_leader([_text_response("report-A"), _text_response("report-B")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "one", "system_prompt": "x"})
    orch.handle_tool("agent_create", {"name": "two", "system_prompt": "x"})
    out = orch.handle_tool("agent_dispatch", {"dispatches": [
        {"agent_id": "a1", "task": "do A"},
        {"agent_id": "a2", "task": "do B"},
    ]})
    assert "report-A" in out and "report-B" in out
    assert "all dispatches complete" in out
    assert orch.agents["a1"].status is AgentStatus.DONE
    assert orch.agents["a2"].status is AgentStatus.DONE


def test_subagent_tool_calls_route_to_executor(chdir_tmp):
    leader = _make_leader([
        _tool_response("bash", {"command": "ls"}),
        _text_response("done with ls"),
    ])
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
    # at max depth, delegation/orchestration tools are removed — except
    # `advisory`, which is the always-allowed shared-awareness primitive.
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
    # conversation accumulated: 2 user + 2 assistant turns


def test_agent_send_self_message_blocked(orch):
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    out = orch.handle_tool("agent_send", {"agent_id": "a1", "message": "hi"}, caller_id="a1")
    assert "cannot message itself" in out


def test_peer_message_attributes_sender(chdir_tmp):
    leader = _make_leader([_text_response("reply-from-peer")])
    orch = AgentOrchestrator(leader)
    # Two peers; a1 messages a2.
    orch.handle_tool("agent_create", {"name": "alpha", "system_prompt": "x"})
    orch.handle_tool("agent_create", {"name": "beta", "system_prompt": "y"})
    out = orch.handle_tool(
        "agent_send", {"agent_id": "a2", "message": "do the thing"}, caller_id="a1"
    )
    assert "reply-from-peer" in out
    # The receiver (a2) saw an attributed inbound message.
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
    # Ordinary worker (below cap) does NOT get drive_* tools.
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    worker = orch.agents["a1"]
    names = {t["name"] for t in orch._tools_for(worker)}
    assert not (names & {"drive_start", "drive_status", "drive_close"})
    # Leader-tier subagent DOES get them.
    orch.handle_tool("agent_create", {"name": "L", "system_prompt": "x", "leader": True})
    coord = orch.agents["a2"]
    lnames = {t["name"] for t in orch._tools_for(coord)}
    assert {"drive_start", "drive_status", "drive_close"} <= lnames


def test_drive_start_status_close(chdir_tmp, monkeypatch):
    import ryu_ai.autodrive as ad

    # Stub run_auto_drive so no LLM/threads-of-LLM are needed; it pushes a
    # report and returns achieved.
    def fake_run(ryu, goal, *, max_rounds, use_tools, on_turn, on_report, transcript_path):
        on_report("milestone reached")
        return ad.DriveResult(
            goal=goal, status="achieved", rounds=2, transcript=[],
            final_driver_message="all done [[GOAL ACHIEVED]]",
        )

    monkeypatch.setattr(ad, "run_auto_drive", fake_run)
    orch = AgentOrchestrator(_make_leader())
    out = orch.handle_tool("drive_start", {"goal": "ship it"})
    assert "Started drive unit d1" in out
    # Wait for completion deterministically.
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


# ── template integration (agent_create {template: ...}) ────────────────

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
    # The error embeds the template table so the model can self-correct.
    for name in ("code-reviewer", "coordinator", "test-writer"):
        assert name in out
    assert not orch.agents, "no agent registered on template failure"


# ── leader depth cap on delegation tools ────────────────────────────────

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
    # ...but keeps the leader planning/observability extras and the base set.
    assert "task_create" in names and "bash" in names


def test_format_transcript_renders_blocks():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "thinking"},
            {"type": "tool_use", "id": "t", "name": "bash", "input": {"command": "ls"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "files"}]},
    ]
    out = format_transcript(msgs)
    assert "[user] hi" in out and "bash(command=ls)" in out and "← files" in out


# ── FileClaimRegistry / _write_paths_of ────────────────────────────────

def test_claim_overlap_reports_conflict(chdir_tmp):
    reg = FileClaimRegistry()
    assert reg.claim("a1:alpha", ["src/x.py"]) == []
    conflicts = reg.claim("a2:beta", ["src/x.py", "src/y.py"])
    assert len(conflicts) == 1
    assert "src/x.py" in conflicts[0]
    assert "a1:alpha" in conflicts[0]
    # y.py was unclaimed — no conflict reported for it.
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
    # a1's claim is gone: a2 can now claim x.py conflict-free...
    assert reg.claim("a2:beta", ["src/x.py"]) == []
    # ...while a2's own claim on z.py still stands against a third party.
    assert any("a2:beta" in c for c in reg.claim("a3:gamma", ["src/z.py"]))


def test_write_paths_of_editor_tool():
    assert _write_paths_of(
        "str_replace_based_edit_tool", {"command": "str_replace", "path": "a.py"}
    ) == ["a.py"]
    assert _write_paths_of(
        "str_replace_based_edit_tool", {"command": "create", "path": "new.py"}
    ) == ["new.py"]
    # view is a read — never claimed.
    assert _write_paths_of(
        "str_replace_based_edit_tool", {"command": "view", "path": "a.py"}
    ) == []
    # No path -> nothing to claim (and no crash).
    assert _write_paths_of("str_replace_based_edit_tool", {"command": "create"}) == []


def test_write_paths_of_multi_file_edit_dedupes_and_sorts():
    inp = {"edits": [{"path": "b.py"}, {"path": "a.py"}, {"path": "b.py"}, {"old_str": "x"}]}
    assert _write_paths_of("multi_file_edit", inp) == ["a.py", "b.py"]


def test_write_paths_of_apply_patch():
    patch = (
        "--- a/pkg/mod.py\n"
        "+++ b/pkg/mod.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    assert _write_paths_of("apply_patch", {"patch": patch}) == ["pkg/mod.py"]


def test_write_paths_of_read_only_tools_return_nothing():
    assert _write_paths_of("bash", {"command": "rm -rf /tmp/x"}) == []
    assert _write_paths_of("multi_file_read", {"files": [{"path": "a.py"}]}) == []
    assert _write_paths_of("search_files", {"query": "x"}) == []
