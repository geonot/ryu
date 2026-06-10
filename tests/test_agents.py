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
    # at max depth, agent tools are removed
    sub.depth = orch.max_depth
    names_at_cap = {t["name"] for t in orch._tools_for(sub)}
    assert not (names_at_cap & AGENT_TOOL_NAMES)


def test_agent_send_continues_conversation(chdir_tmp):
    leader = _make_leader([_text_response("first"), _text_response("second")])
    orch = AgentOrchestrator(leader)
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t1"}]})
    out = orch.handle_tool("agent_send", {"agent_id": "a1", "message": "clarify"})
    assert "second" in out
    # conversation accumulated: 2 user + 2 assistant turns
    assert len(orch.agents["a1"].messages) == 4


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
