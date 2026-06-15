"""Tests for interactive top-level sessions (SessionManager + Ryu delegation)."""

from __future__ import annotations

from ryu_ai.context import ContextManager
from ryu_ai.sessions import SessionManager
from ryu_ai.tools import ToolExecutor

from .conftest import FakeBackend


def _mgr(base_config):
    api = FakeBackend([])
    return SessionManager(ContextManager(base_config, api)), api


def test_main_session_exists(base_config):
    mgr, _ = _mgr(base_config)
    assert mgr.active_id == "0"
    assert mgr.active.name == "main"
    assert mgr.is_main()
    assert len(mgr) == 1


def test_create_and_switch(base_config):
    mgr, api = _mgr(base_config)
    s = mgr.create(ContextManager(base_config, api), name="alpha")
    assert s.id == "1"
    # create does NOT switch
    assert mgr.active_id == "0"
    assert mgr.switch("1")
    assert mgr.active_id == "1"
    assert mgr.active.name == "alpha"


def test_switch_unknown_returns_false(base_config):
    mgr, _ = _mgr(base_config)
    assert mgr.switch("99") is False
    assert mgr.active_id == "0"


def test_sessions_have_independent_messages(base_config):
    mgr, api = _mgr(base_config)
    mgr.active.messages.append({"role": "user", "content": "main-msg"})
    s = mgr.create(ContextManager(base_config, api), name="b")
    mgr.switch(s.id)
    assert mgr.active.messages == []
    mgr.active.messages.append({"role": "user", "content": "b-msg"})
    mgr.switch("0")
    assert len(mgr.active.messages) == 1
    assert mgr.active.messages[0]["content"] == "main-msg"


def test_cannot_close_main(base_config):
    mgr, _ = _mgr(base_config)
    ok, msg = mgr.close("0")
    assert not ok
    assert "main" in msg.lower()


def test_close_active_falls_back(base_config):
    mgr, api = _mgr(base_config)
    a = mgr.create(ContextManager(base_config, api), name="a")
    b = mgr.create(ContextManager(base_config, api), name="b")
    mgr.switch(b.id)
    ok, _ = mgr.close(b.id)
    assert ok
    # falls back to the prior session in order (a), not necessarily main
    assert mgr.active_id == a.id
    assert not mgr.exists(b.id)


def test_close_inactive_keeps_active(base_config):
    mgr, api = _mgr(base_config)
    a = mgr.create(ContextManager(base_config, api), name="a")
    mgr.switch("0")
    ok, _ = mgr.close(a.id)
    assert ok
    assert mgr.active_id == "0"


def test_rename(base_config):
    mgr, _ = _mgr(base_config)
    assert mgr.rename("0", "primary")
    assert mgr.active.name == "primary"
    assert not mgr.rename("nope", "x")


def test_snapshot_shape(base_config):
    mgr, api = _mgr(base_config)
    mgr.create(ContextManager(base_config, api), name="a")
    snap = mgr.snapshot(api.count_tokens_estimate)
    assert len(snap) == 2
    assert snap[0]["main"] is True
    assert snap[0]["active"] is True
    assert snap[1]["main"] is False
    assert snap[1]["active"] is False
    assert {"id", "name", "messages", "tokens", "system_mode"} <= set(snap[0])


def test_ryu_delegates_to_active_session(base_config):
    """Ryu.messages / context_mgr / system_mode route to the active session."""
    from ryu_ai.core import Ryu

    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.api = FakeBackend([])
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.tool_executor = ToolExecutor(ryu)

    ryu.messages = []
    ryu.messages.append({"role": "user", "content": "hi"})
    assert ryu.messages is ryu.sessions.active.messages
    assert len(ryu.messages) == 1

    new = ryu.new_session("worker")
    ryu.sessions.switch(new.id)
    assert ryu.messages == []           # fresh session
    ryu.system_mode = "plan"
    assert ryu.sessions.active.system_mode == "plan"

    ryu.sessions.switch("0")
    assert len(ryu.messages) == 1       # main untouched
    assert ryu.system_mode == "code"


def test_cmd_session_list_and_new(base_config):
    from ryu_ai.core import Ryu

    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.api = FakeBackend([])
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.tool_executor = ToolExecutor(ryu)

    out = ryu._cmd_session("list")
    assert "main" in out
    out = ryu._cmd_session("new beta")
    assert "beta" in out
    assert ryu.sessions.active.name == "beta"
    out = ryu._cmd_session("switch 0")
    assert ryu.sessions.active_id == "0"
