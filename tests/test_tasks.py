"""Unit tests for ryu_ai.tasks.TaskManager."""

from __future__ import annotations

import pytest
import yaml

from ryu_ai.tasks import TaskManager, is_actionable


@pytest.fixture
def tm(chdir_tmp) -> TaskManager:
    return TaskManager()


def _parked_store(root):
    tm = TaskManager(root)
    tm.write_task_file("1", "parked high", "d", atomic=True, priority="high", status="deferred")
    tm.write_task_file("2", "waiting", "d", atomic=True, priority="high", status="blocked")
    tm.write_task_file("3", "real work", "d", atomic=True, priority="low")
    tm.write_task_file("4", "done", "d", atomic=True, status="complete")
    return tm


def test_parked_tasks_are_never_picked_next(tmp_path):
    tm = _parked_store(tmp_path)
    assert tm.find_next_atomic_task()["id"] == "3"
    tm.write_task_file("3", "real work", "d", atomic=True, priority="low", status="deferred")
    assert tm.find_next_atomic_task() is None


def test_parked_tasks_are_not_remaining_but_still_listed(tmp_path):
    from types import SimpleNamespace

    from ryu_ai.tools import ToolExecutor

    tm = _parked_store(tmp_path)
    assert [t["id"] for t in tm.get_all_tasks() if is_actionable(t)] == ["3"]
    te = ToolExecutor.__new__(ToolExecutor)
    te.task_mgr = tm
    te.agent = SimpleNamespace(project_root=tmp_path)
    card = te._build_task_summary("9", {"title": "x"}, "r", None)
    assert "1 task(s) remaining" in card
    listing = te._exec_task_list({})
    assert "1: parked high" in listing and "[deferred]" in listing
    assert "2: waiting" in listing and "[blocked]" in listing
    tree = te._exec_task_list({"show_tree": True})
    assert "[deferred]" in tree and "[blocked]" in tree


def _executor(tm, root):
    from types import SimpleNamespace

    from ryu_ai.tools import ToolExecutor

    te = ToolExecutor.__new__(ToolExecutor)
    te.task_mgr = tm
    te.agent = SimpleNamespace(project_root=root, context_mgr=None)
    return te


def test_task_update_does_not_revert_a_concurrent_completion(tmp_path, monkeypatch):
    """Both terminals read; B completes; A's priority change used to write
    A's stale snapshot back and silently lose the completion and result."""
    tm = TaskManager(tmp_path)
    tm.write_task_file("1", "t", "d", atomic=True)
    other = TaskManager(tmp_path)
    real_parse = TaskManager.parse_task_file
    fired = []

    def parse_then_sibling_completes(self, path):
        task = real_parse(self, path)
        if not fired:
            fired.append(1)
            other.write_task_file("1", "t", "d", True, "complete", "done by B")
        return task

    monkeypatch.setattr(TaskManager, "parse_task_file", parse_then_sibling_completes)
    out = _executor(tm, tmp_path)._exec_task_update({"task_id": "1", "priority": "high"})
    assert "Error" not in out
    final = yaml.safe_load((tmp_path / ".ryu" / "tasks" / "1.task").read_text())
    assert (final["status"], final["result"], final["priority"]) == ("complete", "done by B", "high")


def test_update_task_rereads_under_lock_and_nests_in_a_held_lock(tmp_path):
    from ryu_ai.locking import file_lock

    tm = TaskManager(tmp_path)
    tm.write_task_file("1", "t", "d", priority="low")
    TaskManager(tmp_path).write_task_file("1", "t", "d", status="complete", result="r", priority="low")
    path = tm.get_tasks_dir() / "1.task"
    with file_lock(path):
        task = tm.update_task("1", priority="high")
    assert (task["status"], task["result"], task["priority"]) == ("complete", "r", "high")
    assert tm.update_task("9", priority="high") is None
    assert not (tm.get_tasks_dir() / "9.task").exists()


@pytest.mark.parametrize("tid", ["1", "12", "1-2", "1-2-3", "10-20-30"])
def test_validate_task_id_accepts_hierarchical_ids(tm, tid):
    assert tm.validate_task_id(tid) is True


@pytest.mark.parametrize("tid", ["", "a", "1-", "-1", "1--2", "1.2", "1-a", "auto"])
def test_validate_task_id_rejects_malformed_ids(tm, tid):
    assert tm.validate_task_id(tid) is False


def test_get_next_task_id_top_level_starts_at_one(tm):
    assert tm.get_next_task_id() == "1"


def test_get_next_task_id_increments(tm):
    tm.write_task_file("1", "t1", "d")
    tm.write_task_file("2", "t2", "d")
    assert tm.get_next_task_id() == "3"


def test_get_next_task_id_subtask_namespace(tm):
    tm.write_task_file("1", "parent", "d")
    assert tm.get_next_task_id("1") == "1-1"
    tm.write_task_file("1-1", "child", "d")
    assert tm.get_next_task_id("1") == "1-2"


def test_get_next_task_id_subtasks_independent_of_top_level(tm):
    tm.write_task_file("1", "p", "d")
    tm.write_task_file("2", "other", "d")
    tm.write_task_file("1-1", "c", "d")
    assert tm.get_next_task_id("1") == "1-2"


def test_get_child_tasks_excludes_grandchildren(tm):
    tm.write_task_file("1", "p", "d")
    tm.write_task_file("1-1", "c1", "d")
    tm.write_task_file("1-2", "c2", "d")
    tm.write_task_file("1-1-1", "gc", "d")
    children = tm.get_child_tasks("1")
    ids = {c["id"] for c in children}
    assert ids == {"1-1", "1-2"}


def test_get_all_descendants_is_recursive(tm):
    tm.write_task_file("1", "p", "d")
    tm.write_task_file("1-1", "c1", "d")
    tm.write_task_file("1-1-1", "gc", "d")
    ids = {d["id"] for d in tm.get_all_descendants("1")}
    assert ids == {"1-1", "1-1-1"}


def test_get_all_tasks_sorted_hierarchically(tm):
    for tid in ["2", "1", "1-10", "1-2", "10"]:
        tm.write_task_file(tid, f"t{tid}", "d")
    ids = [t["id"] for t in tm.get_all_tasks()]
    assert ids == ["1", "1-2", "1-10", "2", "10"]


def test_update_parent_status_completes_when_all_children_done(tm):
    tm.write_task_file("1", "p", "d")
    tm.write_task_file("1-1", "c1", "d", status="complete")
    tm.write_task_file("1-2", "c2", "d", status="complete")
    tm.update_parent_status("1-2")
    parent = tm.parse_task_file(tm.get_tasks_dir() / "1.task")
    assert parent["status"] == "complete"


def test_update_parent_status_stays_pending_if_any_child_incomplete(tm):
    tm.write_task_file("1", "p", "d")
    tm.write_task_file("1-1", "c1", "d", status="complete")
    tm.write_task_file("1-2", "c2", "d", status="pending")
    tm.update_parent_status("1-2")
    parent = tm.parse_task_file(tm.get_tasks_dir() / "1.task")
    assert parent["status"] == "pending"


def test_is_task_blocked_by_incomplete_dependency(tm):
    tm.write_task_file("1", "blocker", "d", status="pending")
    tm.write_task_file("2", "blocked", "d", blocked_by=["1"])
    task = tm.parse_task_file(tm.get_tasks_dir() / "2.task")
    blocked, blockers = tm.is_task_blocked(task)
    assert blocked is True
    assert blockers == ["1"]


def test_is_task_unblocked_when_dependency_complete(tm):
    tm.write_task_file("1", "blocker", "d", status="complete")
    tm.write_task_file("2", "blocked", "d", blocked_by=["1"])
    task = tm.parse_task_file(tm.get_tasks_dir() / "2.task")
    blocked, blockers = tm.is_task_blocked(task)
    assert blocked is False
    assert blockers == []


def test_find_next_atomic_respects_priority(tm):
    tm.write_task_file("1", "low", "d", atomic=True, priority="low")
    tm.write_task_file("2", "high", "d", atomic=True, priority="high")
    nxt = tm.find_next_atomic_task()
    assert nxt["id"] == "2"


def test_find_next_atomic_skips_blocked(tm):
    tm.write_task_file("1", "blocker", "d", atomic=True, priority="high", status="pending")
    tm.write_task_file("2", "free", "d", atomic=True, priority="medium")
    tm.write_task_file("1", "blocker", "d", atomic=True, priority="high", blocked_by=["99"])
    tm.write_task_file("99", "dep", "d", status="pending")
    nxt = tm.find_next_atomic_task()
    assert nxt["id"] == "2"


def test_find_next_atomic_descends_into_children(tm):
    tm.write_task_file("1", "parent", "d", atomic=False)
    tm.write_task_file("1-1", "child", "d", atomic=True)
    nxt = tm.find_next_atomic_task()
    assert nxt["id"] == "1-1"


def test_find_next_atomic_returns_childless_non_atomic_task(tm):
    tm.write_task_file("1", "done", "d", atomic=True, status="complete")
    tm.write_task_file("2", "unsplit", "d", atomic=False)
    nxt = tm.find_next_atomic_task()
    assert nxt["id"] == "2"


def test_find_next_atomic_skips_completed(tm):
    tm.write_task_file("1", "done", "d", atomic=True, status="complete")
    tm.write_task_file("2", "todo", "d", atomic=True)
    nxt = tm.find_next_atomic_task()
    assert nxt["id"] == "2"


def test_find_next_atomic_returns_none_when_empty(tm):
    assert tm.find_next_atomic_task() is None


def test_parse_corrupt_yaml_falls_back_to_defaults(tm, caplog):
    path = tm.get_tasks_dir() / "5.task"
    path.write_text("this: : : not valid yaml ][")
    task = tm.parse_task_file(path)
    assert task["id"] == "5"
    assert task["status"] == "pending"
    assert task["title"] == "Untitled"


def test_parse_recovers_unquoted_colon_in_title(tm):
    path = tm.get_tasks_dir() / "6.task"
    path.write_text(
        "title: Redesign select: multi-channel wait, close\n"
        "status: complete\n"
        "atomic: true\n"
        "priority: high\n"
        "blocked_by: ['5']\n"
        "description: 'Body with a colon: still intact.'\n"
    )
    task = tm.parse_task_file(path)
    assert task["title"] == "Redesign select: multi-channel wait, close"
    assert task["status"] == "complete"
    assert task["atomic"] is True
    assert task["priority"] == "high"
    assert task["blocked_by"] == ["5"]
    assert task["description"] == "Body with a colon: still intact."


def test_parse_rewrites_malformed_file_as_valid_yaml(tm):
    path = tm.get_tasks_dir() / "7.task"
    path.write_text("title: a: b\nstatus: pending\ndescription: ''\n")
    tm.parse_task_file(path)
    reread = tm.parse_task_file(path)
    assert reread["title"] == "a: b"
    assert yaml.safe_load(path.read_text())["title"] == "a: b"


def test_parse_recovers_multiline_folded_description(tm):
    path = tm.get_tasks_dir() / "8.task"
    path.write_text("title: bad: title\ndescription: 'first line\n  second line'\n")
    task = tm.parse_task_file(path)
    assert task["description"] == "first line second line"


def test_parse_coerces_wrong_typed_fields(tm):
    path = tm.get_tasks_dir() / "9.task"
    path.write_text("title: x: y\nblocked_by: not-a-list: nope\n")
    task = tm.parse_task_file(path)
    assert task["blocked_by"] == []


def test_parse_non_mapping_document_falls_back(tm):
    path = tm.get_tasks_dir() / "10.task"
    path.write_text("- just\n- a\n- list\n")
    task = tm.parse_task_file(path)
    assert task["title"] == "Untitled"
    assert task["status"] == "pending"


def test_get_all_tasks_reparses_only_changed_files(tm, monkeypatch):
    for i in range(3):
        tm.write_task_file(str(i + 1), f"t{i}", "d")
    tm.get_all_tasks()
    calls: list[str] = []
    real = TaskManager.parse_task_file
    monkeypatch.setattr(TaskManager, "parse_task_file", lambda self, p: calls.append(p.name) or real(self, p))
    first = tm.get_all_tasks()
    assert calls == []
    first[0]["blocked_by"].append("x")
    tm.write_task_file("2", "changed title", "d2")
    tasks = tm.get_all_tasks()
    assert calls == ["2.task"]
    assert [t["title"] for t in tasks] == ["t0", "changed title", "t2"]
    assert tasks[0]["blocked_by"] == []
