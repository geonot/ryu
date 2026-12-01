"""finish refuses a ryu self-edit that does not type-check.

Runs the real mypy against a temp copy of a real ryu_ai module, with an
isolated cache dir so the repo's .mypy_cache is neither read nor written.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import ryu_ai
from ryu_ai.tools import ToolExecutor

pytest.importorskip("mypy")

MODULE = Path(ryu_ai.__file__).parent / "locking.py"
BAD = '\n\ndef _deliberate() -> int:\n    return "not an int"\n'


def _git(p, *args):
    r = subprocess.run(["git", *args], cwd=p, capture_output=True, text=True)
    assert r.returncode == 0, f"git {' '.join(args)} failed: {r.stderr}"
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    pkg = root / "ryu_ai"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    shutil.copy(MODULE, pkg / "locking.py")
    (root / "VERSION").write_text("10\n")
    (root / "CHANGELOG.md").write_text("# Changelog\n")
    (root / "pyproject.toml").write_text("[project]\nname = 'ryu-ai'\n")
    monkeypatch.chdir(root)
    monkeypatch.setenv("MYPY_CACHE_DIR", str(tmp_path / "mypy-cache"))
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "a@b.c")
    _git(root, "config", "user.name", "t")
    (root / ".git" / "info" / "exclude").write_text(".ryu/\naudit.log*\n")
    _git(root, "add", "--all")
    _git(root, "commit", "-qm", "init")
    return root


def _executor(root, monkeypatch):
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=root, model="m", backend="venice"),
        api=SimpleNamespace(backend_name="venice"),
        messages=[],
        context_mgr=None,
        _undo_history={},
        project_root=root,
        allow_user_input=False,
        orchestrator=None,
    )
    te = ToolExecutor(agent)
    monkeypatch.setattr(ToolExecutor, "_repo_root", staticmethod(lambda: root))
    monkeypatch.setattr(ToolExecutor, "_preflight_self_edit", lambda self, repo_dir: "")
    monkeypatch.setattr(ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: ""))
    return te


def _task(root, task_id="1"):
    tasks_dir = root / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / f"{task_id}.task").write_text(
        "title: 't'\nstatus: pending\npriority: medium\natomic: true\nblocked_by: []\ndescription: 'd'\n"
    )
    return tasks_dir / f"{task_id}.task"


def test_refused_task_complete_commits_nothing_and_leaves_task_open(repo, monkeypatch):
    te = _executor(repo, monkeypatch)
    task_file = _task(repo)
    module = repo / "ryu_ai" / "locking.py"
    clean_src = module.read_text()
    module.write_text(clean_src + BAD)
    head, tags = _git(repo, "rev-parse", "HEAD"), _git(repo, "tag", "-l")

    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "r"}})

    assert out.startswith("Type check failed") and "task 1 not closed" in out, out
    assert "ryu_ai/locking.py:" in out and "__TASK_DONE__" not in out, out
    assert "status: pending" in task_file.read_text(), "a refused close must not mark the task complete"
    assert _git(repo, "rev-parse", "HEAD") == head
    assert _git(repo, "tag", "-l") == tags, "a refused close must not leave a rollback tag"
    assert (repo / "VERSION").read_text().strip() == "10"

    module.write_text(clean_src + "\n")
    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "r"}})
    assert "__TASK_DONE__" in out and "Committed:" in out, out
    assert (repo / "VERSION").read_text().strip() == "11"

    head = _git(repo, "rev-parse", "HEAD")
    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "r"}})
    assert "already complete" in out, out
    assert _git(repo, "rev-parse", "HEAD") == head, "the idempotency guard must still hold after a refusal"


def test_type_gate_refuses_a_type_error_and_passes_the_clean_copy(repo, monkeypatch):
    assert ToolExecutor._type_check(repo) == "", "the clean copy of a real module must pass"

    with (repo / "ryu_ai" / "locking.py").open("a") as f:
        f.write(BAD)
    err = ToolExecutor._type_check(repo)

    assert err.startswith("Type check failed"), err
    assert "ryu_ai/locking.py:" in err and "return-value" in err, err


def test_refused_finish_commits_nothing_and_leaves_no_tag(repo, monkeypatch):
    te = _executor(repo, monkeypatch)
    with (repo / "ryu_ai" / "locking.py").open("a") as f:
        f.write(BAD)
    head, tags = _git(repo, "rev-parse", "HEAD"), _git(repo, "tag", "-l")

    out = te.exec_tool({"name": "finish", "input": {"message": "typed wrong"}})

    assert "Type check failed" in out and "ryu_ai/locking.py:" in out, out
    assert "__FINISH__" not in out
    assert _git(repo, "rev-parse", "HEAD") == head, "a refused finish must not commit"
    assert _git(repo, "tag", "-l") == tags, "a refused finish must not leave a rollback tag"
    assert (repo / "VERSION").read_text().strip() == "10"
