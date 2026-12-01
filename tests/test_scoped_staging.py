"""Task 102: task_complete/finish stage only the files this scope wrote, not every dirty file."""

from __future__ import annotations

import subprocess
import threading
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor


def _git(p, *args):
    return subprocess.run(["git", *args], cwd=p, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "a@b.c")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("audit.log*\n")
    for name in ("VERSION", "a.txt", "b.txt"):
        (tmp_path / name).write_text("0\n")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "-qm", "init")
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path / ".ryu"),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
        project_root=tmp_path,
    )
    te = ToolExecutor(agent)
    te.exec_tool({"name": "task_create", "input": {"task_id": "1", "title": "edit a", "description": "d"}})
    return te, tmp_path


def _edit(te, path, text):
    out = te.exec_tool({"name": "multi_file_edit", "input": {"edits": [{"path": path, "file_text": text}]}})
    assert "OK" in out or "CREATED" in out, out


def _committed(p):
    return set(_git(p, "show", "--name-only", "--pretty=", "HEAD").stdout.split())


def test_task_complete_commits_only_files_its_scope_wrote(repo):
    """`git add --all` swept a parallel worker's unfinished b.txt into this task's commit."""
    te, p = repo
    _edit(te, "a.txt", "mine\n")
    (p / "b.txt").write_text("someone else's half-done work\n")
    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "done"}})
    assert "Committed" in out, out
    files = _committed(p)
    assert "a.txt" in files and "VERSION" in files and "b.txt" not in files, files
    assert " M b.txt" in _git(p, "status", "--porcelain").stdout
    assert "b.txt" in out


def test_a_worker_thread_write_is_not_in_the_leader_scope(repo):
    te, p = repo
    _edit(te, "a.txt", "leader\n")

    def worker():
        te.set_job_owner("w1")
        _edit(te, "b.txt", "worker\n")

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "done"}})
    assert "b.txt" not in _committed(p)
    te.set_job_owner("w1")
    out = te.exec_tool({"name": "finish", "input": {"message": "worker"}})
    assert "b.txt" in _committed(p), out


def test_no_tracked_writes_falls_back_to_add_all_with_a_warning(repo):
    te, p = repo
    (p / "b.txt").write_text("edited via bash\n")
    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "done"}})
    assert "b.txt" in _committed(p)
    assert "git add --all" in out, out


def _open(te, task_id):
    out = te.exec_tool(
        {"name": "task_create", "input": {"task_id": task_id, "title": "t", "description": "d", "auto_track": True}}
    )
    assert "Task created" in out, out


def _close(te, tool="task_complete"):
    inp = {"task_id": "2", "result": "done"} if tool == "task_complete" else {"message": "m"}
    return str(te.exec_tool({"name": tool, "input": inp}))


@pytest.mark.parametrize("tool", ["task_complete", "finish"])
def test_a_bash_write_inside_the_scope_is_committed(repo, tool):
    """Only tool-recorded paths were staged; a bash-generated file fell out of the task's commit."""
    te, p = repo
    _open(te, "2")
    _edit(te, "a.txt", "tool\n")
    (p / "gen.txt").write_text("written by a bash codegen step\n")
    out = _close(te, tool)
    assert {"a.txt", "gen.txt"} <= _committed(p), out


def test_a_concurrent_scope_edit_stays_unstaged_and_is_listed_as_claimed(repo):
    te, p = repo
    _open(te, "2")

    def worker():
        te.set_job_owner("w1")
        _open(te, "3")
        _edit(te, "b.txt", "worker\n")

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    _edit(te, "a.txt", "leader\n")
    (p / "c.txt").write_text("bash write while two scopes are open\n")
    out = _close(te)
    files = _committed(p)
    assert "a.txt" in files and "b.txt" not in files and "c.txt" not in files, (files, out)
    assert "b.txt — claimed by scope w1" in out, out
    assert "c.txt — ambiguous" in out, out


def test_a_file_dirty_before_scope_open_is_not_committed(repo):
    te, p = repo
    (p / "b.txt").write_text("someone's earlier dirt\n")
    _open(te, "2")
    (p / "a.txt").write_text("mine via bash\n")
    out = _close(te)
    files = _committed(p)
    assert "a.txt" in files and "b.txt" not in files, (files, out)
    assert "b.txt — pre-existing dirty" in out, out


def test_bash_rm_and_mv_are_committed_as_delete_and_rename(repo):
    te, p = repo
    (p / "b.txt").write_text("distinct content so rename detection pairs b with c\n")
    _git(p, "commit", "-qam", "b")
    _open(te, "2")
    _edit(te, "n.txt", "tool\n")
    subprocess.run(["rm", "a.txt"], cwd=p, check=True)
    subprocess.run(["mv", "b.txt", "c.txt"], cwd=p, check=True)
    out = _close(te)
    status = _git(p, "show", "-M", "--name-status", "--pretty=", "HEAD").stdout
    assert "D\ta.txt" in status and "R100\tb.txt\tc.txt" in status, (status, out)
    assert _git(p, "status", "--porcelain").stdout.strip() == "", out


def test_a_failed_snapshot_falls_back_to_add_all_with_a_warning(repo, monkeypatch):
    te, p = repo
    monkeypatch.setattr(te, "_scope_snapshot", lambda cwd: None)
    _open(te, "2")
    (p / "b.txt").write_text("edited via bash\n")
    out = _close(te)
    assert "b.txt" in _committed(p)
    assert "git add --all" in out, out
