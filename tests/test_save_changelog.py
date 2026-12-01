"""`save` must leave the tree clean and put its CHANGELOG entry in the commit.

Regression: `_exec_save` called `_git_save` (which commits) and only THEN
appended the changelog, so every save produced a dirty tree and the next save
committed an entry describing a version two commits back.
"""

from __future__ import annotations

import subprocess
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
    (tmp_path / "VERSION").write_text("0\n")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n")
    (tmp_path / "f.txt").write_text("x")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "f.txt").write_text("y")
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent), tmp_path


def _dirty(path):
    out = _git(path, "status", "--porcelain").stdout.splitlines()
    # The executor's audit log is incidental to this test, not the tree state
    # under test.
    return [ln for ln in out if "audit.log" not in ln]


def test_finish_leaves_the_tree_clean(repo):
    te, p = repo
    out = te.exec_tool({"name": "finish", "input": {"message": "first"}})
    assert "__FINISH__" in out, out
    assert _dirty(p) == [], f"tree dirty after finish: {_dirty(p)}"


def test_changelog_entry_lands_in_the_same_commit(repo):
    te, p = repo
    out = te.exec_tool({"name": "finish", "input": {"message": "entry text"}})
    assert "__FINISH__" in out, out
    files = _git(p, "show", "--name-only", "--pretty=", "HEAD").stdout
    assert "CHANGELOG.md" in files, files
    assert "entry text" in (p / "CHANGELOG.md").read_text()


def test_concurrent_finishes_commit_once_and_keep_version_consistent(repo):
    """Two loops calling finish at once (session 20261130T215527Z) must not race VERSION.

    Both saves are held inside the version bump together when nothing
    serialises them; the loser then finds nothing to commit and its rollback
    rewrites VERSION behind the winner's commit.
    """
    import contextvars
    import threading

    te_a, p = repo
    # The executor's own audit log would otherwise be a second, real change.
    (p / ".git" / "info" / "exclude").write_text(".ryu/\naudit.log*\n")
    te_b = ToolExecutor(te_a.agent)
    inside = threading.Barrier(2, timeout=1.0)
    real = ToolExecutor._append_changelog

    def held(cwd, version, message):
        real(cwd, version, message)
        try:
            inside.wait()
        except threading.BrokenBarrierError:
            pass

    for te in (te_a, te_b):
        te._append_changelog = held
    outs: list[str] = []
    threads = [
        threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda te=te, m=m: outs.append(te.exec_tool({"name": "finish", "input": {"message": m}})),),
        )
        for te, m in ((te_a, "one"), (te_b, "two"))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    commits = int(_git(p, "rev-list", "--count", "HEAD").stdout) - 1
    assert commits == 1, outs
    assert (p / "VERSION").read_text() == _git(p, "show", "HEAD:VERSION").stdout == "1\n"
    assert _dirty(p) == [], _dirty(p)
    assert sum("__FINISH__" in o for o in outs) == 1, outs


def _complete_task(te, p, task_id="1"):
    tasks_dir = p / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / f"{task_id}.task").write_text(
        "title: 'tracked work'\nstatus: pending\npriority: medium\natomic: true\n"
        "blocked_by: []\ndescription: 'do it'\n"
    )
    return te.exec_tool({"name": "task_complete", "input": {"task_id": task_id, "result": "did the thing"}})


def test_task_complete_writes_its_changelog_entry_in_the_same_commit(repo):
    """task_complete bumps VERSION, so it owes the version's CHANGELOG entry too.

    It never passed ``changelog=True``; ryu's own work lands through it, and
    CHANGELOG.md fell 30 versions behind VERSION (499 vs 529).
    """
    te, p = repo
    out = _complete_task(te, p)
    assert "Complete" in out, out
    assert (p / "VERSION").read_text().strip() == "1"
    text = (p / "CHANGELOG.md").read_text()
    assert text.startswith("# Changelog\n- **[1]** ("), text
    assert "task 1: tracked work — did the thing" in text
    files = _git(p, "show", "--name-only", "--pretty=", "HEAD").stdout
    assert "CHANGELOG.md" in files and "VERSION" in files, files
    assert [ln for ln in _dirty(p) if ".ryu/" not in ln] == []


def test_task_complete_twice_commits_once(repo):
    """A second task_complete on a completed task must not commit or bump VERSION.

    Task 56 was completed 71 times in one session; each call committed, giving
    [550]..[620] with 69 duplicate CHANGELOG lines.
    """
    te, p = repo
    assert "Complete" in _complete_task(te, p)
    commits = _git(p, "rev-list", "--count", "HEAD").stdout.strip()
    changelog = (p / "CHANGELOG.md").read_text()
    (p / "f.txt").write_text("z")
    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "again"}})
    assert out.startswith("Error") and "already complete" in out, out
    assert _git(p, "rev-list", "--count", "HEAD").stdout.strip() == commits
    assert (p / "VERSION").read_text().strip() == "1"
    assert (p / "CHANGELOG.md").read_text() == changelog
    assert "did the thing" in (p / ".ryu" / "tasks" / "1.task").read_text()


def test_finish_on_a_clean_tree_says_so_and_commits_nothing(repo):
    te, p = repo
    (p / ".git" / "info" / "exclude").write_text(".ryu/\naudit.log*\n")
    assert "__FINISH__" in te.exec_tool({"name": "finish", "input": {"message": "first"}})
    commits = _git(p, "rev-list", "--count", "HEAD").stdout.strip()
    out = te.exec_tool({"name": "finish", "input": {"message": "again"}})
    assert "nothing to commit" in out and "__FINISH__" not in out, out
    assert _git(p, "rev-list", "--count", "HEAD").stdout.strip() == commits
    assert (p / "VERSION").read_text().strip() == "1"


def test_task_complete_on_a_clean_tree_reports_no_commit(repo):
    te, p = repo
    (p / ".git" / "info" / "exclude").write_text(".ryu/\naudit.log*\n")
    _git(p, "commit", "-qam", "absorb")
    commits = _git(p, "rev-list", "--count", "HEAD").stdout.strip()
    out = _complete_task(te, p)
    assert "Complete" in out and "No commit: nothing to commit" in out, out
    assert _git(p, "rev-list", "--count", "HEAD").stdout.strip() == commits
    assert (p / "VERSION").read_text().strip() == "0"


def test_finish_without_version_file_makes_plain_commit(tmp_path, monkeypatch):
    """Outside versioned projects, `finish` commits without requiring VERSION."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "a@b.c")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "app.py").write_text("x = 1\n")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "app.py").write_text("x = 2\n")

    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    te = ToolExecutor(agent)
    out = te.exec_tool({"name": "finish", "input": {"message": "plain project commit"}})
    assert "__FINISH__" in out, out
    assert not (tmp_path / "VERSION").exists()
    assert _git(tmp_path, "log", "-1", "--format=%s").stdout.strip() == "plain project commit"
    assert _dirty(tmp_path) == []
