"""Task 101: a non-object tool input is an error result, never an exception."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())


def _te(root: Path) -> ToolExecutor:
    agent = SimpleNamespace(
        project_root=root,
        config=SimpleNamespace(
            tools=TOOLS, data_root=root / ".ryu", dangerous_commands="warn", shell_timeout=30, permission_mode="yolo"
        ),
        api=None,
        messages=[],
        _undo_history={},
    )
    return ToolExecutor(agent)


@pytest.mark.parametrize("bad", [[1, 2], "abc", None, 5])
@pytest.mark.parametrize("name", ["multi_file_read", "no_such_tool", "task_list"])
def test_non_object_tool_input_is_an_error_not_a_crash(tmp_path, monkeypatch, bad, name):
    """dict(inp) on the error paths raised ValueError/TypeError out of exec_tool."""
    monkeypatch.chdir(tmp_path)
    assert _te(tmp_path).exec_tool({"name": name, "input": bad, "id": "x"}) == "Error: tool input must be an object"


def test_missing_input_key_still_means_no_arguments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert not _te(tmp_path).exec_tool({"name": "task_list", "id": "x"}).startswith("Error")
