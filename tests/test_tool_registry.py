"""Tests for the ToolExecutor dispatch registry (task 7).

Guarantees every tool declared in tools.json resolves to a handler and that
no handler is orphaned — the failure mode the registry refactor exists to
prevent (forgetting to wire a new tool in one of two places).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor

TOOLS_JSON = Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json"


def _load_tool_defs() -> list[dict]:
    data = json.loads(TOOLS_JSON.read_text())
    return data if isinstance(data, list) else data.get("tools", [])


def _make_executor(tool_defs, tmp_path: Path) -> ToolExecutor:
    # ToolExecutor only needs agent.config.tools for validation; build a
    # minimal fake agent rather than a full Ryu.  data_root is needed by the
    # audit-log path that runs on every exec_tool.
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=tool_defs, data_root=tmp_path),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent)


@pytest.fixture
def tool_defs():
    return _load_tool_defs()


def test_every_tools_json_entry_has_a_handler(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    missing = [
        t["name"] for t in tool_defs
        if t.get("name") not in te._handlers and "composed" not in t
    ]
    assert missing == [], f"tools without handlers: {missing}"


def test_no_orphaned_handlers(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    declared = {t.get("name") for t in tool_defs}
    orphans = sorted(set(te._handlers) - declared)
    assert orphans == [], f"handlers with no tools.json entry: {orphans}"


def test_validate_tool_registry_clean_for_real_tools(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    assert te.validate_tool_registry() == []


def test_validate_detects_missing_handler(tmp_path):
    defs = [{"name": "phantom_tool", "description": "x", "input_schema": {}}]
    te = _make_executor(defs, tmp_path)
    warnings = te.validate_tool_registry()
    assert any("phantom_tool" in w and "no handler" in w for w in warnings)


def test_unknown_tool_returns_error(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    result = te.exec_tool({"name": "does_not_exist", "input": {}})
    assert result.startswith("Error: Unknown tool")


def test_missing_or_none_tool_name_returns_guard_error(tool_defs, tmp_path):
    """A tool call lacking a valid 'name' is rejected before dispatch/stats."""
    te = _make_executor(tool_defs, tmp_path)

    # Missing name entirely.
    result_missing = te.exec_tool({"input": {}})
    assert "missing a valid 'name'" in result_missing

    # Explicit None name.
    result_none = te.exec_tool({"name": None})
    assert "missing a valid 'name'" in result_none

    # Guard runs before the stats increment, so no None bucket is created.
    assert None not in te._session_tool_counts


def test_clear_context_handler_signals_and_wipes(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    te.agent.messages = [{"role": "user", "content": "x"}]
    result = te.exec_tool({"name": "clear_context", "input": {}})
    assert result == "__CLEAR_CONTEXT__"
    assert te.agent.messages == []


def test_compact_handler_payload(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    result = te.exec_tool({"name": "compact", "input": {"summary": "S"}})
    assert result == "__COMPACT__:S"


def test_compact_handler_requires_summary(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    result = te.exec_tool({"name": "compact", "input": {}})
    assert result.startswith("Error")
