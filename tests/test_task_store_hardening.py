"""Task store: parsing, round-trip and completion races (task 65)."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from ryu_ai.tasks import TaskManager
from ryu_ai.tools import ToolExecutor


def _git(p, *args):
    return subprocess.run(["git", *args], cwd=p, capture_output=True, text=True)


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


def test_non_utf8_task_file_is_listed_and_never_rewritten(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tm = TaskManager(tmp_path)
    tm.write_task_file("1", "fine", "d")
    bad = tm.get_tasks_dir() / "7.task"
    original = b"title: caf\xe9\nstatus: pending\ndescription: x\n"
    bad.write_bytes(original)
    ids = [t["id"] for t in tm.get_all_tasks()]
    assert ids == ["1", "7"]
    assert tm.get_all_tasks()[1]["title"] == "caf\ufffd"
    te = _te(tmp_path)
    out = te.exec_tool({"name": "task_update", "input": {"task_id": "7", "priority": "high"}})
    assert "not valid UTF-8 (invalid byte at offset 10)" in out and str(bad) in out, out
    assert bad.read_bytes() == original
    tm.write_task_file("7-1", "child", "d", status="complete")
    tm.update_parent_status("7-1")
    assert bad.read_bytes() == original


def test_delete_removes_notes_so_a_reused_id_starts_clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _te(tmp_path)
    d = TaskManager(tmp_path).get_tasks_dir()
    for args in ({"task_id": "1", "title": "old", "description": "d"}, {"task_id": "1-1", "title": "kid", "description": "d"}):
        te.exec_tool({"name": "task_create", "input": args})
    for tid in ("1", "1-1"):
        te.exec_tool({"name": "task_update", "input": {"task_id": tid, "note": f"SECRET-{tid}"}})
        assert (d / f"{tid}.notes").exists()
    te.exec_tool({"name": "task_delete", "input": {"task_id": "1", "delete_children": True}})
    assert not (d / "1.notes").exists() and not (d / "1-1.notes").exists()
    te.exec_tool({"name": "task_create", "input": {"task_id": "1", "title": "new", "description": "d"}})
    shown = te.exec_tool({"name": "task_get", "input": {"task_id": "1"}})
    assert "new" in shown and "SECRET" not in shown


def test_task_create_with_an_existing_id_refuses_and_leaves_it_untouched(tmp_path, monkeypatch):
    """Task 94: an explicit id that already existed was silently overwritten."""
    monkeypatch.chdir(tmp_path)
    te = _te(tmp_path)
    d = TaskManager(tmp_path).get_tasks_dir()
    for tid in ("3", "3-1"):
        te.exec_tool({"name": "task_create", "input": {"task_id": tid, "title": "orig", "description": "d"}})
        te.exec_tool({"name": "task_update", "input": {"task_id": tid, "note": "keep me"}})
        before = (d / f"{tid}.task").read_bytes(), (d / f"{tid}.notes").read_bytes()
        out = te.exec_tool({"name": "task_create", "input": {"task_id": tid, "title": "clobber", "description": "x"}})
        assert out.startswith(f"Error: task {tid} already exists"), out
        assert ((d / f"{tid}.task").read_bytes(), (d / f"{tid}.notes").read_bytes()) == before



@pytest.mark.parametrize("bad", ["1\n", "\u0661", "01", "1-01", "1-", "-1", "", "1-\u0662"])
def test_task_ids_are_ascii_canonical(tmp_path, bad):
    tm = TaskManager(tmp_path)
    assert not tm.validate_task_id(bad)
    assert all(tm.validate_task_id(ok) for ok in ("0", "1", "10", "1-2-30"))


def test_non_canonical_files_are_listed_but_not_addressable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tm = TaskManager(tmp_path)
    (tm.get_tasks_dir() / "01.task").write_text("title: legacy\n")
    assert [t["id"] for t in tm.get_all_tasks()] == ["01"]
    te = _te(tmp_path)
    for tool in ("task_get", "task_update", "task_complete", "task_delete"):
        out = te.exec_tool({"name": tool, "input": {"task_id": "01", "priority": "high"}})
        assert out.startswith("Error: Invalid task ID format"), (tool, out)
    te.exec_tool({"name": "task_create", "input": {"task_id": "2", "title": "t", "description": "d"}})
    out = te.exec_tool({"name": "task_update", "input": {"task_id": "2", "blocked_by": ["01"]}})
    assert "Invalid" in out and "01" in out, out


def test_notes_survive_update_complete_and_parent_autocomplete(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tm = TaskManager(tmp_path)
    d = tm.get_tasks_dir()
    (d / "1.task").write_text("title: parent\nstatus: pending\nnotes:\n- keep me\n")
    (d / "1-1.task").write_text("title: child\nstatus: pending\nnotes:\n- child note\n")
    tm.update_task("1", priority="high")
    assert tm.parse_task_file(d / "1.task")["notes"] == ["keep me"]
    tm.update_task("1-1", status="complete")
    tm.update_parent_status("1-1")
    assert tm.parse_task_file(d / "1-1.task")["notes"] == ["child note"]
    parent = tm.parse_task_file(d / "1.task")
    assert parent["status"] == "complete" and parent["notes"] == ["keep me"]
    tm.write_task_file("2", "plain", "d")
    assert "notes:" not in (d / "2.task").read_text()


def test_parent_autocomplete_on_an_already_complete_parent_is_a_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tm = TaskManager(tmp_path)
    tm.write_task_file("1", "p", "d", status="complete", result="by hand")
    tm.write_task_file("1-1", "c", "d", status="complete")
    tm.update_parent_status("1-1")
    assert tm.parse_task_file(tm.get_tasks_dir() / "1.task")["result"] == "by hand"


def test_second_completer_does_not_overwrite_the_winner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "a@b.c")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "VERSION").write_text("0\n")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n")
    (tmp_path / "f.txt").write_text("x")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "f.txt").write_text("y")
    TaskManager(tmp_path).write_task_file("1", "race", "d", atomic=True)
    loser, winner = _te(tmp_path), _te(tmp_path)
    real_verify = loser._verify_diff
    winner_out: list[str] = []

    def verify_then_let_the_winner_finish(cwd, requirement):
        winner_out.append(winner.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "WINNER"}}))
        return real_verify(cwd, requirement)

    loser._verify_diff = verify_then_let_the_winner_finish
    before = int(_git(tmp_path, "rev-list", "--count", "HEAD").stdout)
    out = loser.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "LOSER"}})
    assert "Complete" in winner_out[0], winner_out
    assert out.startswith("Error") and "another writer" in out and "nothing was committed" in out, out
    task = TaskManager(tmp_path).parse_task_file(tmp_path / ".ryu" / "tasks" / "1.task")
    assert task["status"] == "complete" and task["result"] == "WINNER"
    assert int(_git(tmp_path, "rev-list", "--count", "HEAD").stdout) == before + 1
    assert _git(tmp_path, "log", "-1", "--format=%s").stdout.count("WINNER") == 1


@pytest.mark.parametrize(
    "fields,blocked",
    [
        ("blocked_by: '12'\npriority: medium\n", []),
        ("blocked_by: 12\npriority: medium\n", []),
        ("blocked_by: []\npriority: [high]\n", []),
    ],
    ids=["blocked_by_str", "blocked_by_int", "priority_list"],
)
def test_valid_yaml_with_wrong_field_types_is_coerced(tmp_path, monkeypatch, fields, blocked):
    """Valid YAML with the wrong types must not mis-block or crash the scheduler."""
    monkeypatch.chdir(tmp_path)
    tm = TaskManager(tmp_path)
    d = tm.get_tasks_dir()
    (d / "1.task").write_text("title: unrelated open task\nstatus: pending\natomic: true\npriority: low\n")
    (d / "12.task").write_text("title: done\nstatus: complete\natomic: true\n")
    (d / "13.task").write_text("title: target\nstatus: pending\natomic: true\n" + fields)
    task = tm.parse_task_file(d / "13.task")
    assert isinstance(task["blocked_by"], list) and isinstance(task["priority"], str)
    assert tm.is_task_blocked(task) == (False, blocked)
    nxt = tm.find_next_atomic_task()
    assert nxt is not None and nxt["id"] == "13"
