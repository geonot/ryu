"""Tests for the expanded git tool: bug fixes, mutations, guardrails, permissions, prefetch."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.permissions import PermissionManager, capability_of, is_git_readonly
from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    (path / "README.md").write_text("hello\n")
    subprocess.run(["git", "add", "README.md"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial commit"], cwd=path, check=True)
    return path


def _executor(
    project_root: Path,
    *,
    permission_mode: str = "yolo",
    dangerous_commands: str = "warn",
) -> ToolExecutor:
    data_root = project_root / ".ryu"
    data_root.mkdir(parents=True, exist_ok=True)
    agent = SimpleNamespace(
        project_root=project_root,
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=data_root,
            dangerous_commands=dangerous_commands,
            shell_timeout=30,
            permission_mode=permission_mode,
        ),
        api=None,
        messages=[],
    )
    return ToolExecutor(agent)


class TestGitBugFixes:
    def test_multi_arg_shlex_split(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        (repo / "a.txt").write_text("one\n")
        subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "add a"], cwd=repo, check=True)

        te = _executor(repo)
        out = te._exec_git({"subcommand": "log", "args": "--oneline -n 2"})
        assert not out.startswith("Error"), out
        lines = out.splitlines()
        assert len(lines) == 2
        assert "add a" in lines[0]
        assert "initial commit" in lines[1]

        stat = te._exec_git({"subcommand": "show", "args": "--stat HEAD"})
        assert "a.txt" in stat and "1 file changed" in stat

    def test_status_uses_porcelain_and_collapses_many_untracked(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        (repo / "README.md").write_text("modified\n")
        (repo / "staged.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "staged.py"], cwd=repo, check=True)
        for i in range(150):
            (repo / f"u_{i:03d}.tmp").write_text("x\n")

        te = _executor(repo)
        out = te._exec_git({"subcommand": "status"})
        assert "On branch main" in out
        assert "Staged (1):" in out and "A staged.py" in out
        assert "Modified, unstaged (1):" in out and "M README.md" in out
        assert "Untracked: 150 file(s)" in out
        # Summary must not be overwritten by raw untracked lines even when raw count > max_lines
        assert "u_000.tmp" not in out

    def test_status_respects_explicit_format_flag(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        (repo / "foo.txt").write_text("x\n")
        te = _executor(repo)
        out = te._exec_git({"subcommand": "status", "args": "--short"})
        assert "?? foo.txt" in out

    def test_runs_in_project_root_not_process_cwd(self, tmp_path, monkeypatch):
        repo = _init_repo(tmp_path / "other_repo")
        outside = tmp_path / "not_a_repo"
        outside.mkdir()
        monkeypatch.chdir(outside)

        te = _executor(repo)
        out = te._exec_git({"subcommand": "rev-parse", "args": "--show-toplevel"})
        assert Path(out.strip()).resolve() == repo.resolve()


class TestGitMutations:
    def test_add_and_commit_with_structured_message_and_files(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        (repo / "alpha.py").write_text("a = 1\n")
        (repo / "beta.py").write_text("b = 2\n")

        te = _executor(repo)
        out_add = te._exec_git({"subcommand": "add", "files": ["alpha.py"]})
        assert not out_add.startswith("Error"), out_add

        # Message contains shell metacharacters & dangerous-looking text: must be safe
        msg = "feat: handle `a; b` & document git reset --hard"
        out_commit = te._exec_git({"subcommand": "commit", "message": msg})
        assert not out_commit.startswith("Error"), out_commit
        assert "WARNING:" not in out_commit

        log_out = te._exec_git({"subcommand": "log", "args": "-n 1 --format=%s"})
        assert log_out == msg

        # beta.py should still be untracked
        status_out = te._exec_git({"subcommand": "status"})
        assert "Untracked: 1 file(s)" in status_out

    def test_branch_switch_restore_mv_stash_tag(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        te = _executor(repo)

        # Create & switch branch
        assert not te._exec_git({"subcommand": "switch", "args": "-c feat/test"}).startswith("Error")
        assert te._exec_git({"subcommand": "branch", "args": "--show-current"}) == "feat/test"

        # Modify & stash with message, then pop
        (repo / "README.md").write_text("wip change\n")
        assert not te._exec_git({"subcommand": "stash", "message": "wip save"}).startswith("Error")
        assert (repo / "README.md").read_text() == "hello\n"
        stash_list = te._exec_git({"subcommand": "stash", "args": "list"})
        assert "wip save" in stash_list
        assert not te._exec_git({"subcommand": "stash", "args": "pop"}).startswith("Error")
        assert (repo / "README.md").read_text() == "wip change\n"

        # Restore single file
        assert not te._exec_git({"subcommand": "restore", "files": ["README.md"]}).startswith("Error")
        assert (repo / "README.md").read_text() == "hello\n"

        # mv using files list
        assert not te._exec_git({"subcommand": "mv", "files": ["README.md", "DOC.md"]}).startswith("Error")
        assert (repo / "DOC.md").exists() and not (repo / "README.md").exists()
        assert not te._exec_git({"subcommand": "commit", "message": "rename readme"}).startswith("Error")

        # Annotated tag
        assert not te._exec_git({"subcommand": "tag", "args": "-a v0.1.0", "message": "first tag"}).startswith("Error")
        assert "v0.1.0" in te._exec_git({"subcommand": "tag", "args": "-l"})

    def test_message_rejected_on_unsupported_subcommand(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        te = _executor(repo)
        out = te._exec_git({"subcommand": "log", "message": "nope"})
        assert out.startswith("Error") and "message" in out

    def test_format_tool_call_git(self, tmp_path):
        te = _executor(tmp_path)
        s = te.format_tool_call("git", {"subcommand": "commit", "message": "fix bug", "files": ["a.py"]})
        assert "git: commit" in s and "fix bug" in s and "1 file(s)" in s


class TestGitGuardrails:
    @pytest.mark.parametrize(
        "inp",
        [
            {"subcommand": "reset", "args": "--hard HEAD"},
            {"subcommand": "push", "args": "--force origin main"},
            {"subcommand": "push", "args": "-f origin main"},
            {"subcommand": "clean", "args": "-fd"},
            {"subcommand": "branch", "args": "-D feat"},
            {"subcommand": "stash", "args": "drop"},
            {"subcommand": "stash", "args": "clear"},
            {"subcommand": "checkout", "args": "-- ."},
            {"subcommand": "restore", "files": ["."]},
        ],
    )
    def test_dangerous_ops_blocked_in_block_mode(self, tmp_path, inp):
        repo = _init_repo(tmp_path / "repo")
        te = _executor(repo, dangerous_commands="block")
        out = te._exec_git(inp)
        assert out.startswith("Error: Command blocked by safety guardrail.")

    def test_dangerous_op_warns_and_executes_in_warn_mode(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        (repo / "README.md").write_text("dirty\n")
        te = _executor(repo, dangerous_commands="warn")
        out = te._exec_git({"subcommand": "reset", "args": "--hard HEAD"})
        assert out.startswith("WARNING: Dangerous git operation detected")
        assert (repo / "README.md").read_text() == "hello\n"

    def test_dangerous_op_silent_in_allow_mode(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        (repo / "README.md").write_text("dirty\n")
        te = _executor(repo, dangerous_commands="allow")
        out = te._exec_git({"subcommand": "reset", "args": "--hard HEAD"})
        assert "WARNING:" not in out
        assert (repo / "README.md").read_text() == "hello\n"


class TestGitPermissionsAndPrefetch:
    @pytest.mark.parametrize(
        "inp,expected_read",
        [
            ({}, True),
            ({"subcommand": "status"}, True),
            ({"subcommand": "diff", "args": "--stat HEAD~1"}, True),
            ({"subcommand": "diff", "args": "--output=/tmp/p.diff"}, False),
            ({"subcommand": "log", "args": "-n 5"}, True),
            ({"subcommand": "branch"}, True),
            ({"subcommand": "branch", "args": "-a"}, True),
            ({"subcommand": "branch", "args": "--show-current"}, True),
            ({"subcommand": "branch", "args": "--list 'feat/*'"}, True),
            ({"subcommand": "branch", "args": "new-branch"}, False),
            ({"subcommand": "branch", "args": "-d old"}, False),
            ({"subcommand": "branch", "args": "-D old"}, False),
            ({"subcommand": "branch", "args": "-m old new"}, False),
            ({"subcommand": "stash"}, False),
            ({"subcommand": "stash", "args": "list"}, True),
            ({"subcommand": "stash", "args": "show -p"}, True),
            ({"subcommand": "stash", "args": "pop"}, False),
            ({"subcommand": "remote"}, True),
            ({"subcommand": "remote", "args": "-v"}, True),
            ({"subcommand": "remote", "args": "show origin"}, True),
            ({"subcommand": "remote", "args": "get-url origin"}, True),
            ({"subcommand": "remote", "args": "add origin https://x"}, False),
            ({"subcommand": "tag"}, True),
            ({"subcommand": "tag", "args": "-l 'v*'"}, True),
            ({"subcommand": "tag", "args": "v1.0"}, False),
            ({"subcommand": "tag", "args": "-d v1.0"}, False),
            ({"subcommand": "add", "files": ["a.py"]}, False),
            ({"subcommand": "commit", "message": "hi"}, False),
            ({"subcommand": "checkout", "args": "main"}, False),
            ({"subcommand": "switch", "args": "main"}, False),
            ({"subcommand": "push"}, False),
            ({"subcommand": "pull"}, False),
            ({"subcommand": "fetch"}, False),
            ({"subcommand": "reset", "args": "HEAD"}, False),
            ({"subcommand": "restore", "files": ["a.py"]}, False),
        ],
    )
    def test_is_git_readonly_and_capability(self, inp, expected_read):
        assert is_git_readonly(inp) is expected_read
        assert capability_of("git", inp) == ("read" if expected_read else "exec")

    def test_plan_mode_allows_read_git_and_denies_mutations(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        te = _executor(repo, permission_mode="plan")
        ok = te.exec_tool({"name": "git", "input": {"subcommand": "status"}, "id": "g1"})
        assert "On branch main" in ok

        denied = te.exec_tool({"name": "git", "input": {"subcommand": "commit", "message": "x"}, "id": "g2"})
        assert denied.startswith("Error: permission denied") and "plan" in denied

        denied_br = te.exec_tool({"name": "git", "input": {"subcommand": "branch", "args": "feat"}, "id": "g3"})
        assert denied_br.startswith("Error: permission denied")

    def test_gated_mode_prompts_only_for_mutating_git(self, tmp_path):
        seen = []
        pm = PermissionManager(mode="gated", approver=lambda req: seen.append(req) or "allow")
        assert pm.gate("git", {"subcommand": "status"}) is None
        assert pm.gate("git", {"subcommand": "branch", "args": "-a"}) is None
        assert seen == []

        assert pm.gate("git", {"subcommand": "commit", "message": "ship it"}) is None
        assert len(seen) == 1
        assert seen[0].tool == "git" and seen[0].capability == "exec"
        assert "git commit" in seen[0].summary and "ship it" in seen[0].summary

    def test_prefetch_skips_mutating_git_but_runs_readonly_git(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        te = _executor(repo)

        # Read-only git calls ARE prefetched
        te.prefetch_readonly(
            [
                {"name": "git", "input": {"subcommand": "status"}, "id": "r1"},
                {"name": "git", "input": {"subcommand": "log", "args": "-n 1"}, "id": "r2"},
            ]
        )
        assert "r1" in te._prefetch and "r2" in te._prefetch
        te._prefetch.clear()

        # Mutating git halts the prefetch run
        te.prefetch_readonly(
            [
                {"name": "git", "input": {"subcommand": "status"}, "id": "m1"},
                {"name": "git", "input": {"subcommand": "add", "files": ["README.md"]}, "id": "m2"},
            ]
        )
        assert te._prefetch == {}
