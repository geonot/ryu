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
