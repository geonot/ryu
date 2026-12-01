"""Task ids are monotonic and never reissued after a delete (task 95)."""

from __future__ import annotations

from types import SimpleNamespace

from ryu_ai.tasks import TaskManager
from ryu_ai.tools import ToolExecutor


def _te(root):
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=root / ".ryu"),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
        project_root=root,
    )
    return ToolExecutor(agent)


def test_task_ids_are_never_reused_after_delete(tmp_path, monkeypatch):
    """The next id was max(existing)+1, so deleting the top task reissued its id."""
    monkeypatch.chdir(tmp_path)
    te = _te(tmp_path)
    tm = TaskManager(tmp_path)
    for _ in range(4):
        tm.create_task("t", "d")
    tm.create_task("kid", "d", "2")
    tm.create_task("kid", "d", "2")
    te.exec_tool({"name": "task_delete", "input": {"task_id": "4"}})
    te.exec_tool({"name": "task_delete", "input": {"task_id": "2-2"}})
    assert tm.create_task("new", "d")[0] == "5"
    assert tm.create_task("kid", "d", "2")[0] == "2-3"
    assert TaskManager(tmp_path).create_task("again", "d")[0] == "6"


def test_auto_ids_through_the_tool_are_not_reused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _te(tmp_path)
    for _ in range(3):
        te.exec_tool({"name": "task_create", "input": {"task_id": "auto", "title": "t", "description": "d"}})
    te.exec_tool({"name": "task_delete", "input": {"task_id": "3"}})
    out = te.exec_tool({"name": "task_create", "input": {"task_id": "auto", "title": "n", "description": "d"}})
    assert out.startswith("Task created: 4 "), out


def test_delete_of_an_unmarked_id_raises_the_mark(tmp_path, monkeypatch):
    """Ids written without create_task left no mark, so deleting the top one reissued it."""
    monkeypatch.chdir(tmp_path)
    te = _te(tmp_path)
    tm = TaskManager(tmp_path)
    for tid in ("1", "2", "3"):
        tm.write_task_file(tid, "t", "d")
        tm.write_task_file(f"{tid}-1", "kid", "d")
    te.exec_tool({"name": "task_delete", "input": {"task_id": "3", "delete_children": True}})
    te.exec_tool({"name": "task_delete", "input": {"task_id": "2-1"}})
    assert tm.create_task("new", "d")[0] == "4"
    assert tm.create_task("kid", "d", "3")[0] == "3-2"
    assert tm.create_task("kid", "d", "2")[0] == "2-2"


def test_next_id_is_seeded_from_existing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tm = TaskManager(tmp_path)
    for tid in ("80", "85", "97"):
        tm.write_task_file(tid, "t", "d")
    assert tm.create_task("new", "d")[0] == "98"
    tm.write_task_file("150", "explicit", "d")
    assert tm.create_task("after explicit", "d")[0] == "151"
