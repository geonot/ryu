"""`finish`/`upgrade` must verify the INSTALLED package and roll back on failure.

The bug this pins: the pre-edit sequence was

    ruff -> smoke (`import ryu_ai`, cwd=repo) -> eval -> tag -> commit -> pip install

so the only import check ran against the *working tree*, before any install
existed. A working tree shadows site-packages, so that smoke passed whether the
install produced a usable package or nothing at all. When the install did fail,
finish returned "Saved [version] but pip install failed: ..." and left the
broken commit in place with a rollback string the model had no obligation to
run.

These tests drive the real ``_exec_finish`` / ``_exec_upgrade`` against a
throwaway git repo, with pip and the install probe stubbed to the two cases that
matter: an install that yields a broken package, and one that works.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor


def _git(p, *args):
    r = subprocess.run(["git", *args], cwd=p, capture_output=True, text=True)
    assert r.returncode == 0, f"git {' '.join(args)} failed: {r.stderr}"
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repo shaped enough like ryu for finish's self-edit path."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "a@b.c")
    _git(root, "config", "user.name", "t")
    (root / "VERSION").write_text("10\n")
    (root / "CHANGELOG.md").write_text("# Changelog\n")
    (root / "pyproject.toml").write_text("[project]\nname = 'ryu-ai'\n")
    (root / "f.txt").write_text("good\n")
    _git(root, "add", "--all")
    _git(root, "commit", "-qm", "init")
    # The commit finish must be able to roll back to.
    _git(root, "tag", "pre-upgrade-known-good")
    return root


def _executor(root, monkeypatch, *, model="deepseek-v4-1-flash-1017", backend="venice"):
    """A ToolExecutor rooted at *root* with the self-edit seams stubbed.

    ``_repo_root`` and ``_preflight_self_edit`` are replaced because the real
    ones point at the ryu checkout and would run the whole lint/eval suite; the
    tag, rollback, commit and trailer code under test is left real.
    """
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=root, model=model, backend=backend),
        api=SimpleNamespace(backend_name=backend),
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
    monkeypatch.setattr(ToolExecutor, "_type_check", staticmethod(lambda repo_dir: ""))
    return te


def _break_the_tree(root):
    """A change whose install is broken: the probe will fail on it."""
    (root / "wip.txt").write_text("unverified change\n")


# ---------------------------------------------------------------------------
# The guard fires on a deliberately broken install
# ---------------------------------------------------------------------------


def test_finish_aborts_when_the_installed_package_is_broken(repo, monkeypatch):
    """pip exits 0 but the package it produced does not import.

    This is the case the old pre-install smoke structurally could not see: the
    install "succeeds", and the resulting package is unusable.
    """
    te = _executor(repo, monkeypatch)
    _break_the_tree(repo)

    monkeypatch.setattr(
        ToolExecutor,
        "_pip_install_editable",
        classmethod(
            lambda cls, *a, **k: "Installed-package smoke failed:\n  - import ryu_ai: ImportError: boom"
        ),
    )

    out = te.exec_tool({"name": "finish", "input": {"message": "a broken change"}})

    assert "did not verify" in out, out
    assert "ImportError: boom" in out, "the failure detail must reach the model"
    assert "__FINISH__" not in out, "a broken install must not report success"
    # Rolled back, so the working tree is the pre-upgrade one again.
    assert not (repo / "wip.txt").exists(), "the broken change must be reverted"
    assert (repo / "VERSION").read_text().strip() == "10", "VERSION must be restored by the rollback"
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "pre-upgrade-known-good")


def test_pip_install_editable_verifies_after_a_successful_pip(repo, monkeypatch):
    """A pip that exits 0 is not a verified install — the probe decides.

    This is the ordering the old code lacked: `returncode == 0` was taken as
    proof, and nothing ever imported what pip had just installed.
    """
    import subprocess as sp

    def fake_run(cmd, **kwargs):
        assert "pip" in cmd and "install" in cmd, cmd
        return sp.CompletedProcess(cmd, 0, "Successfully installed ryu-ai", "")

    monkeypatch.setattr(sp, "run", fake_run)
    monkeypatch.setattr(
        ToolExecutor,
        "_smoke_installed_package",
        classmethod(lambda cls, *a, **k: "Installed-package smoke failed:\n  - console script 'ryu' is not installed"),
    )

    err = ToolExecutor._pip_install_editable(repo)

    assert "console script 'ryu' is not installed" in err, err


def test_pip_install_editable_passes_a_verified_install(repo, monkeypatch):
    import subprocess as sp

    monkeypatch.setattr(sp, "run", lambda cmd, **kw: sp.CompletedProcess(cmd, 0, "ok", ""))
    calls = []
    monkeypatch.setattr(
        ToolExecutor,
        "_smoke_installed_package",
        classmethod(lambda cls, *a, **k: calls.append(a) or ""),
    )

    assert ToolExecutor._pip_install_editable(repo) == ""
    assert calls, "the probe must run after a successful pip"


def test_finish_aborts_when_pip_itself_fails(repo, monkeypatch):
    te = _executor(repo, monkeypatch)
    _break_the_tree(repo)
    monkeypatch.setattr(
        ToolExecutor,
        "_pip_install_editable",
        classmethod(lambda cls, *a, **k: "pip install -e . failed (exit 1):\nERROR: boom"),
    )

    out = te.exec_tool({"name": "finish", "input": {"message": "pip breaks"}})

    assert "did not verify" in out and "ERROR: boom" in out, out
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "pre-upgrade-known-good")


def test_a_healthy_install_still_finishes(repo, monkeypatch):
    """The guard must not become a blocker for the ordinary case."""
    te = _executor(repo, monkeypatch)
    _break_the_tree(repo)
    monkeypatch.setattr(ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: ""))

    out = te.exec_tool({"name": "finish", "input": {"message": "a good change"}})

    assert "__FINISH__" in out, out
    assert "installed package verified" in out
    assert (repo / "wip.txt").exists(), "a verified install must keep the change"
    assert (repo / "VERSION").read_text().strip() == "11"


def test_finish_on_a_clean_self_tree_verifies_without_tagging_or_rollback(repo, monkeypatch):
    te = _executor(repo, monkeypatch)
    (repo / ".git" / "info" / "exclude").write_text(".ryu/\naudit.log*\n")
    calls: list = []
    monkeypatch.setattr(
        ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: calls.append(a) or "")
    )
    tags = _git(repo, "tag", "-l")

    out = te.exec_tool({"name": "finish", "input": {"message": "nothing changed"}})

    assert "Nothing to commit" in out and "installed package verified" in out, out
    assert calls, "a clean finish must still verify the install"
    assert _git(repo, "tag", "-l") == tags, "no pre-upgrade tag for a commit that never happens"
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "pre-upgrade-known-good")


def test_task_complete_on_a_clean_self_tree_leaves_no_rollback_tag(repo, monkeypatch):
    te = _executor(repo, monkeypatch)
    monkeypatch.setattr(ToolExecutor, "_type_check", staticmethod(lambda repo_dir: "gate must not fire"))
    (repo / ".git" / "info" / "exclude").write_text(".ryu/\naudit.log*\n")
    tasks_dir = repo / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "1.task").write_text(
        "title: 't'\nstatus: pending\npriority: medium\natomic: true\nblocked_by: []\ndescription: 'd'\n"
    )
    tags = _git(repo, "tag", "-l")

    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "r"}})

    assert "No commit: nothing to commit" in out, out
    assert _git(repo, "tag", "-l") == tags, "a clean task_complete must not leave a pre-upgrade tag"


# ---------------------------------------------------------------------------
# Rollback restores the pre-upgrade tag
# ---------------------------------------------------------------------------


def test_rollback_restores_the_tagged_state_and_the_version(repo):
    """Rollback is a real reset, not a hint: HEAD and the tree both move back."""
    doomed_commit = None
    _break_the_tree(repo)
    _git(repo, "add", "--all")
    _git(repo, "commit", "-qm", "doomed")
    doomed_commit = _git(repo, "rev-parse", "HEAD")
    (repo / "VERSION").write_text("11\n")

    msg = ToolExecutor._rollback_self_edit(repo, "pre-upgrade-known-good", reinstall=False)

    assert "Auto-rolled back to pre-upgrade-known-good" in msg, msg
    assert doomed_commit[:12] in msg, "the discarded commit must be reported, not silently dropped"
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "pre-upgrade-known-good")
    assert not (repo / "wip.txt").exists()
    assert (repo / "VERSION").read_text().strip() == "10"
    # Still recoverable, and the message said so.
    assert "reflog" in msg
    assert _git(repo, "rev-parse", "--verify", f"{doomed_commit}^{{commit}}") == doomed_commit


def test_rollback_falls_back_to_the_parent_when_tagging_failed(repo):
    """``_tag_pre_upgrade`` is best-effort; a failed tag must not strand the tree."""
    _break_the_tree(repo)
    _git(repo, "add", "--all")
    _git(repo, "commit", "-qm", "doomed")
    parent = _git(repo, "rev-parse", "HEAD~1")

    msg = ToolExecutor._rollback_self_edit(repo, "", reinstall=False)

    assert "Auto-rolled back" in msg, msg
    assert _git(repo, "rev-parse", "HEAD") == parent
    assert not (repo / "wip.txt").exists()


def test_rollback_reports_an_failed_reinstall_honestly(repo, monkeypatch):
    """A restored tree with a still-broken install must say so, not claim success."""
    _break_the_tree(repo)
    _git(repo, "add", "--all")
    _git(repo, "commit", "-qm", "doomed")
    monkeypatch.setattr(
        ToolExecutor,
        "_pip_install_editable",
        classmethod(lambda cls, *a, **k: "pip install -e . failed (exit 1):\nERROR: still broken"),
    )

    msg = ToolExecutor._rollback_self_edit(repo, "pre-upgrade-known-good")

    assert "reinstall FAILED" in msg, msg
    assert "still broken" in msg


# ---------------------------------------------------------------------------
# The authoring model is pinned in commit metadata
# ---------------------------------------------------------------------------


def test_commit_records_the_authoring_model_and_backend(repo, monkeypatch):
    te = _executor(repo, monkeypatch, model="deepseek-v4-1-flash-1017", backend="venice")
    monkeypatch.setattr(ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: ""))
    (repo / "f.txt").write_text("changed\n")

    out = te.exec_tool({"name": "finish", "input": {"message": "pinned trailer"}})
    assert "__FINISH__" in out, out

    body = _git(repo, "log", "-1", "--format=%B")
    assert "Authored-By: deepseek-v4-1-flash-1017" in body, body
    assert "Authored-Backend: venice" in body, body
    # The subject stays exactly as it was -- the trailer is a body, not a prefix.
    assert _git(repo, "log", "-1", "--format=%s") == "[11] pinned trailer"


def test_trailer_follows_the_model_that_actually_ran(repo, monkeypatch):
    """Two models, two commits: the metadata distinguishes them.

    This is the non-determinism gap -- several models drive this repo and the
    history used to record no author at all.
    """
    monkeypatch.setattr(ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: ""))
    (repo / "f.txt").write_text("one\n")
    te_a = _executor(repo, monkeypatch, model="model-alpha", backend="venice")
    te_a.exec_tool({"name": "finish", "input": {"message": "by alpha"}})
    first = _git(repo, "log", "-1", "--format=%B")

    (repo / "f.txt").write_text("two\n")
    te_b = _executor(repo, monkeypatch, model="model-beta", backend="openrouter")
    te_b.exec_tool({"name": "finish", "input": {"message": "by beta"}})
    second = _git(repo, "log", "-1", "--format=%B")

    assert "Authored-By: model-alpha" in first and "Authored-By: model-beta" not in first
    assert "Authored-By: model-beta" in second and "Authored-Backend: openrouter" in second


def test_probe_detects_a_shadowed_install(tmp_path):
    """An editable install that resolves to *another* checkout must fail.

    This is the other half of the premise: the install can be perfectly
    importable and still be the wrong code. If `ryu_ai` resolves outside the
    checkout pip was pointed at, every "verified" run is exercising a tree
    nobody edited.
    """
    fake_repo = tmp_path / "some-other-checkout"
    (fake_repo / "ryu_ai.egg-info").mkdir(parents=True)

    err = ToolExecutor._smoke_installed_package(fake_repo, "")

    assert "shadowed" in err, f"shadowed install went undetected: {err!r}"
    assert "resolves to" in err


def test_no_trailer_when_the_model_is_unknown(repo, monkeypatch):
    """An empty trailer would be metadata that lies; omit it instead."""
    te = _executor(repo, monkeypatch, model="")
    monkeypatch.setattr(ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: ""))
    (repo / "f.txt").write_text("changed\n")

    te.exec_tool({"name": "finish", "input": {"message": "no model known"}})

    body = _git(repo, "log", "-1", "--format=%B")
    assert "Authored-By" not in body, body


# ---------------------------------------------------------------------------
# The third self-install path: task_complete
# ---------------------------------------------------------------------------


def test_task_complete_verifies_the_installed_package(repo, monkeypatch):
    """`task_complete` installed and reported "Reinstalled ✓" unchecked.

    It was a third copy of the same mistake: `pip returncode == 0` taken as
    proof the package works. On the ryu repo it now runs the same guard, so a
    broken install is caught and rolled back here too.
    """
    te = _executor(repo, monkeypatch)
    tasks_dir = repo / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "1.task").write_text(
        "title: 'a task'\nstatus: pending\npriority: medium\natomic: true\n"
        "blocked_by: []\ndescription: 'do the thing'\n"
    )
    calls = []
    monkeypatch.setattr(
        ToolExecutor,
        "_pip_install_editable",
        classmethod(lambda cls, *a, **k: calls.append("install") or "pip install -e . failed (exit 1):\nERROR: broken"),
    )

    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "did it"}})

    assert calls, "task_complete did not run the install guard"
    assert "did not verify" in out, out
    assert "rolled back" in out
    assert "ERROR: broken" in out


def test_task_complete_reports_a_verified_install(repo, monkeypatch):
    te = _executor(repo, monkeypatch)
    tasks_dir = repo / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "1.task").write_text(
        "title: 'a task'\nstatus: pending\npriority: medium\natomic: true\n"
        "blocked_by: []\ndescription: 'do the thing'\n"
    )
    monkeypatch.setattr(ToolExecutor, "_pip_install_editable", classmethod(lambda cls, *a, **k: ""))

    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "did it"}})

    assert "installed package verified" in out, out
    assert (repo / "wip.txt").exists() is False  # untouched tree, nothing to roll back


def test_task_complete_runs_preflight_self_edit_on_ryu(repo, monkeypatch):
    """task_complete must run the same preflight guard as finish on the ryu repo."""
    te = _executor(repo, monkeypatch)
    tasks_dir = repo / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True)
    task_file = tasks_dir / "1.task"
    task_file.write_text(
        "title: 'a task'\nstatus: pending\npriority: medium\natomic: true\n"
        "blocked_by: []\ndescription: 'do the thing'\n"
    )
    monkeypatch.setattr(ToolExecutor, "_preflight_self_edit", lambda self, repo_dir: "Lint failed - aborting finish:\nE999")

    out = te.exec_tool({"name": "task_complete", "input": {"task_id": "1", "result": "did it"}})

    assert "Lint failed" in out
    assert "__TASK_DONE__" not in out
    assert "status: pending" in task_file.read_text()
