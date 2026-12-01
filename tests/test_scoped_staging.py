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
