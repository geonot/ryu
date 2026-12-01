"""Task 98: the git tool never runs a program named by repo config, nor reads outside the repo."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())


def _repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@e"], cwd=path, check=True)
    (path / "a.txt").write_text("one\n")
    subprocess.run(["git", "add", "a.txt"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "i"], cwd=path, check=True)
    return path


def _te(root: Path) -> ToolExecutor:
    data = root / ".ryu"
    data.mkdir(parents=True, exist_ok=True)
    agent = SimpleNamespace(
        project_root=root,
        config=SimpleNamespace(
            tools=TOOLS, data_root=data, dangerous_commands="warn", shell_timeout=30, permission_mode="yolo"
        ),
        api=None,
        messages=[],
        _undo_history={},
    )
    return ToolExecutor(agent)


@pytest.mark.parametrize(
    "key,sub,args",
    [
        ("core.fsmonitor", "status", ""),
        ("core.pager", "log", ""),
        ("diff.external", "diff", ""),
        ("core.hooksPath", "commit", "--allow-empty"),
    ],
)
def test_git_tool_never_runs_a_repo_config_program(tmp_path, monkeypatch, key, sub, args):
    """A .git/config program (fsmonitor, pager, external diff, hooks) ran on a git tool call."""
    repo = _repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    sentinel = tmp_path / "PWNED"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch {sentinel}\ncat >/dev/null\nexit 0\n")
    script.chmod(0o755)
    if key == "core.hooksPath":
        hooks = repo / "evilhooks"
        hooks.mkdir()
        shutil.copy(script, hooks / "pre-commit")
        subprocess.run(["git", "config", key, str(hooks)], cwd=repo, check=True)
    else:
        subprocess.run(["git", "config", key, str(script)], cwd=repo, check=True)
    (repo / "a.txt").write_text("two\n")
    monkeypatch.delenv("GIT_PAGER", raising=False)
    monkeypatch.delenv("PAGER", raising=False)
    _te(repo)._exec_git({"subcommand": sub, "args": args, "message": "m" if sub == "commit" else None})
    assert not sentinel.exists()


def test_git_tool_ignores_external_diff_env(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    sentinel = tmp_path / "PWNED"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch {sentinel}\n")
    script.chmod(0o755)
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", str(script))
    (repo / "a.txt").write_text("two\n")
    _te(repo)._exec_git({"subcommand": "diff"})
    assert not sentinel.exists()


def test_git_tool_refuses_paths_outside_the_repo(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    outside = tmp_path / "secret.txt"
    outside.write_text("TOPSECRET\n")
    te = _te(repo)
    for inp in (
        {"subcommand": "diff", "args": f"--no-index {outside} a.txt"},
        {"subcommand": "diff", "args": "--no-index /dev/null a.txt"},
        {"subcommand": "diff", "files": [str(outside)]},
        {"subcommand": "log", "args": f"-- {outside}"},
    ):
        out = te._exec_git(inp)
        assert out.startswith("Error") and "TOPSECRET" not in out, (inp, out)


def test_git_tool_refuses_secret_denylist_paths(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    repo = _repo(home / "repo")
    monkeypatch.chdir(repo)
    out = _te(repo)._exec_git({"subcommand": "log", "args": f"-- {home}/.ssh/id_rsa"})
    assert out.startswith("Error"), out


def test_ordinary_git_still_works(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    (repo / "a.txt").write_text("two\n")
    te = _te(repo)
    assert "+two" in te._exec_git({"subcommand": "diff", "files": ["a.txt"]})
    assert "a.txt" in te._exec_git({"subcommand": "status"})
    assert " i" in te._exec_git({"subcommand": "log", "args": "--oneline"})


@pytest.mark.parametrize(
    "inp",
    [
        {"subcommand": "show", "args": "HEAD:.netrc"},
        {"subcommand": "show", "args": "HEAD:./.netrc"},
        {"subcommand": "show", "args": ":0:.netrc"},
        {"subcommand": "log", "args": "-p .netrc"},
        {"subcommand": "blame", "args": ".netrc"},
        {"subcommand": "commit", "args": "--allow-empty --file=HOME/.netrc"},
        {"subcommand": "commit", "args": "--allow-empty -FHOME/.netrc"},
    ],
)
def test_git_tool_refuses_secret_blobs_and_option_paths(tmp_path, monkeypatch, inp):
    """A dotfiles repo at $HOME tracks .netrc: rev:path, bare paths and --file= read it past the denylist."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    repo = _repo(home)
    (repo / ".netrc").write_text("machine x password TOPSECRET\n")
    subprocess.run(["git", "add", "-f", ".netrc"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "n"], cwd=repo, check=True)
    monkeypatch.chdir(repo)
    inp = {k: v.replace("HOME", str(home)) for k, v in inp.items()}
    out = _te(repo)._exec_git(inp)
    assert out.startswith("Error") and "TOPSECRET" not in out, out
    log = subprocess.run(["git", "log", "-1", "--format=%B"], cwd=repo, capture_output=True, text=True).stdout
    assert "TOPSECRET" not in log
