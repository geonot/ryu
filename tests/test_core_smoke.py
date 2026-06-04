"""Smoke test: drive Ryu.send_user_message through a full tool loop.

We bypass ``Ryu.__init__`` (which loads ~/.ryu/config.yml and constructs a
live backend) and assemble a minimal instance backed by ``FakeBackend`` so
the test is hermetic and offline.  The goal is to prove the orchestration
loop — send -> tool_use -> tool_result -> send -> end_turn — works end to end
and produces a protocol-valid message list.
"""

from __future__ import annotations

from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.tools import ToolExecutor

from .conftest import FakeBackend


def _make_ryu(base_config, responses) -> Ryu:
    ryu = object.__new__(Ryu)  # skip __init__
    ryu.config = base_config
    ryu.config.tools = []
    ryu.allow_user_input = False
    ryu.api = FakeBackend(responses)
    ryu.messages = []
    ryu._undo_history = {}
    ryu.system_mode = "code"
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = "SYSTEM"
    ryu._system_prompt_mtime = 0.0
    ryu.context_mgr = ContextManager(base_config, ryu.api)
    ryu.tool_executor = ToolExecutor(ryu)
    return ryu


def test_smoke_plain_text_turn(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_prompt", lambda self: "SYSTEM")
    ryu = _make_ryu(
        base_config,
        [{"content": [{"type": "text", "text": "hello world"}], "stop_reason": "end_turn"}],
    )
    ryu.send_user_message("hi")
    # user + assistant
    assert ryu.messages[0]["role"] == "user"
    assert ryu.messages[-1]["role"] == "assistant"
    assert len(ryu.api.calls) == 1


def test_smoke_tool_loop(base_config, monkeypatch, chdir_tmp):
    """Model emits a bash tool_use, we feed back the result, model ends turn."""
    monkeypatch.setattr(Ryu, "_build_system_prompt", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "echo hi"}},
            ],
            "stop_reason": "tool_use",
        },
        {"content": [{"type": "text", "text": "the command printed hi"}], "stop_reason": "end_turn"},
    ]
    ryu = _make_ryu(base_config, responses)
    ryu.send_user_message("run echo hi")

    # Two backend round-trips: initial + post-tool-result
    assert len(ryu.api.calls) == 2

    # Message list must contain a valid tool_use/tool_result pair
    has_tool_use = any(
        b.get("type") == "tool_use"
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
    )
    has_tool_result = any(
        b.get("type") == "tool_result" and b.get("tool_use_id") == "t1"
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
    )
    assert has_tool_use and has_tool_result
    # Final assistant message is plain text
    assert ryu.messages[-1]["role"] == "assistant"


def test_smoke_finish_preserves_context(base_config, monkeypatch, chdir_tmp):
    """__FINISH__ must PRESERVE the message history (regression for the CLI
    bug where send_user_message wiped self.messages, diverging from the TUI
    and from _exec_finish's documented 'context preserved' semantics)."""
    monkeypatch.setattr(Ryu, "_build_system_prompt", lambda self: "SYSTEM")
    # Patch the finish tool to emit a __FINISH__ sentinel without doing IO.
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "f1", "name": "finish", "input": {"message": "all done"}},
            ],
            "stop_reason": "tool_use",
        },
    ]
    ryu = _make_ryu(base_config, responses)
    monkeypatch.setattr(
        ryu.tool_executor, "exec_tool", lambda tu: "__FINISH__:Finished v1\ncommit: abc"
    )
    ryu.send_user_message("wrap up")
    # Context must NOT be empty — the finish summary turn is retained and the
    # finish tool_use has a matching tool_result.
    assert ryu.messages != []
    assert any(
        b.get("type") == "tool_result" and b.get("tool_use_id") == "f1"
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
    )


def test_smoke_clear_context_signal(base_config, monkeypatch, chdir_tmp):
    """clear_context tool wipes the message list and breaks the loop."""
    monkeypatch.setattr(Ryu, "_build_system_prompt", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "c1", "name": "clear_context", "input": {}},
            ],
            "stop_reason": "tool_use",
        },
    ]
    ryu = _make_ryu(base_config, responses)
    ryu.send_user_message("clear it")
    # After clear_context, messages should be empty (the tool sets self.messages = [])
    assert ryu.messages == []
