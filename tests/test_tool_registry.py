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
    missing = [t["name"] for t in tool_defs if t.get("name") not in te._handlers and "composed" not in t]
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


def test_validate_exempts_tool_withheld_from_active_set(tool_defs, tmp_path):
    """A tool filtered out of the session is not an orphaned handler.

    Every ``tool_set`` narrower than ``max`` withholds tools only from
    ``config.tools``, leaving ``all_tools`` as the unfiltered registry.
    """
    active = [t for t in tool_defs if t.get("name") != "get_user_input"]
    te = _make_executor(active, tmp_path)
    te.agent.config.all_tools = tool_defs
    assert te.validate_tool_registry() == []


def test_validate_silent_for_noninteractive_get_user_input(tool_defs, tmp_path):
    """Mirrors ``Ryu(allow_user_input=False)`` exactly: stripped from *both*
    tool lists, handler still registered.  This is intended state and must not
    warn, or the operator learns to ignore a check meant to catch real drift.
    """
    active = [t for t in tool_defs if t.get("name") != "get_user_input"]
    te = _make_executor(active, tmp_path)
    te.agent.config.all_tools = active
    te.agent.allow_user_input = False
    assert "get_user_input" in te._handlers
    assert te.validate_tool_registry() == []
    te.agent.allow_user_input = True
    assert te.validate_tool_registry() == [
        "handler 'get_user_input' has no matching tools.json definition"
    ]


def test_validate_detects_handler_with_no_definition_anywhere(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    te.agent.config.all_tools = tool_defs
    te._handlers["ghost_tool"] = lambda inp: ""
    warnings = te.validate_tool_registry()
    assert warnings == ["handler 'ghost_tool' has no matching tools.json definition"]



def test_unknown_tool_returns_error(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    result = te.exec_tool({"name": "does_not_exist", "input": {}})
    assert result.startswith("Error: Unknown tool")


def test_missing_or_none_tool_name_returns_guard_error(tool_defs, tmp_path):
    """A tool call lacking a valid 'name' is rejected before dispatch/stats."""
    te = _make_executor(tool_defs, tmp_path)

    result_missing = te.exec_tool({"input": {}})
    assert "missing a valid 'name'" in result_missing

    result_none = te.exec_tool({"name": None})
    assert "missing a valid 'name'" in result_none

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


def test_tools_json_schemas_are_standard_and_complete(tool_defs):
    """Every tool schema must be valid standard JSON Schema with no custom keywords."""

    def _walk(node: dict, path: str) -> None:
        assert "coerce" not in node, f"non-standard keyword 'coerce' at {path}"
        if node.get("type") == "array":
            assert isinstance(node.get("items"), dict), f"array missing items at {path}"
        for key, prop in (node.get("properties") or {}).items():
            assert isinstance(prop, dict), f"non-object property at {path}.{key}"
            assert any(k in prop for k in ("type", "anyOf", "oneOf")), f"property missing type/anyOf at {path}.{key}"
            _walk(prop, f"{path}.{key}")
        if isinstance(node.get("items"), dict):
            _walk(node["items"], f"{path}[]")

    for t in tool_defs:
        _walk(t["input_schema"], t["name"])


def test_every_registered_tool_has_a_call_formatter(tool_defs, tmp_path):
    te = _make_executor(tool_defs, tmp_path)
    for t in tool_defs:
        name = t["name"]
        if name in ("clear_context", "agent_list"):
            continue
        sample = {"id": "abc123", "action": "list", "workflow": "ci", "key": "k", "paths": "a.py"}
        rendered = te.format_tool_call(name, sample)
        assert rendered != name, f"tool {name!r} fell back to bare name (missing _FORMATTERS entry)"
