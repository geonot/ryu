"""Tests for the tool/harness refinements driven by live audit data.

Four behaviours, each traced to a measured bypass or failure mode:

1. ``test`` summarises pytest output (70 recorded ``pytest | grep/tail`` calls).
2. ``search_files`` output_mode files/count avoids paying for every match line.
3. ``replace_all`` fixes the 11% ``string appears N times`` edit error rate.
4. Read-only tool aliases + parallel prefetch (186 turns batched >1 call).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())


def _executor(tmp_path: Path, commands: dict | None = None) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=tmp_path,
            dangerous_commands="yolo",
            shell_timeout=30,
            permission_mode="yolo",
            get_effective_commands=lambda: commands
            or {"build": "", "run": "", "test": "pytest -q", "lint": "", "lint_fix": ""},
        ),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    te = ToolExecutor(agent)
    te._audit_log = lambda *a, **kw: None
    return te


class TestTestSummary:
    def test_summary_reports_counts_and_failures(self, tmp_path):
        te = _executor(tmp_path)
        out = (
            "collected 3 items\n\n"
            "tests/test_x.py::test_a PASSED\n"
            "tests/test_x.py::test_b FAILED\n"
            "=========== 1 failed, 2 passed in 0.4s ===========\n"
        )
        got = te._format_test_summary("pytest -q", out, 1, 10)
        assert "1 failed" in got and "2 passed" in got
        assert "FAILED tests/test_x.py::test_b" in got

    def test_clean_run_reports_no_failures(self, tmp_path):
        te = _executor(tmp_path)
        got = te._format_test_summary("pytest -q", "==== 5 passed in 0.2s ====", 0, 10)
        assert "5 passed" in got and "No failures" in got

    def test_pytest_quiet_flags_dropped_so_counts_survive_addopts(self, tmp_path, monkeypatch):
        te = _executor(tmp_path)
        seen: list[str] = []
        from ryu_ai import tools

        def fake_run(cmd, **_k):
            seen.append(cmd)
            return SimpleNamespace(stdout="==== 3 passed in 0.1s ====", stderr="", returncode=0)

        monkeypatch.setattr(tools, "_run_group", fake_run)
        te.config.get_effective_commands = lambda: {
            "build": "", "run": "", "test": "python -m pytest tests/ -q", "lint": "", "lint_fix": "",
        }
        got = te._exec_test({"args": "-qq -x"})
        assert seen and " -q" not in seen[0] and "-x" in seen[0]
        assert "3 passed" in got
        assert te._normalise_pytest_quiet("npm test -q") == "npm test -q"

    def test_verbose_returns_raw(self, tmp_path, monkeypatch):
        te = _executor(tmp_path)
        monkeypatch.setattr(
            te, "_format_test_summary", lambda *a: pytest.fail("should not summarise when verbose")
        )
        from ryu_ai import tools

        monkeypatch.setattr(
            tools, "_run_group", lambda *a, **k: SimpleNamespace(stdout="RAW", stderr="", returncode=0)
        )
        assert te._exec_test({"verbose": True}) == "RAW"

    def test_no_test_command_errors(self, tmp_path):
        te = _executor(tmp_path, commands={"build": "", "run": "", "test": "", "lint": "", "lint_fix": ""})
        assert te._exec_test({}).startswith("Error")


def _alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except FileNotFoundError:
        return False
    except OSError:
        return True


def test_foreground_timeout_kills_grandchildren(tmp_path):
    import subprocess
    import time

    from ryu_ai.tools import _run_group

    pidfile = tmp_path / "pid"
    with pytest.raises(subprocess.TimeoutExpired):
        _run_group(f"sleep 60 & echo $! > {pidfile}; wait", timeout=1, cwd=str(tmp_path))
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while (alive := _alive(pid)) and time.monotonic() < deadline:
        time.sleep(0.05)
    if alive:
        import os

        info = {}
        for name in ("stat", "cmdline", "status"):
            try:
                info[name] = open(f"/proc/{pid}/{name}", "rb").read()[:400]
            except OSError as exc:
                info[name] = repr(exc)
        info["pgid"] = os.getpgid(pid)
        os.kill(pid, 9)
        pytest.fail(f"grandchild {pid} survived: {info}")


def test_no_ungrouped_shell_subprocess_in_package():
    """A ``shell=True`` child killed on timeout leaves its own children running
    unless it leads a fresh session. Foreground calls go through ``_run_group``;
    a ``Popen(shell=True)`` must pass ``start_new_session=True``."""
    import ast
    from pathlib import Path

    pkg = Path(__file__).resolve().parent.parent / "ryu_ai"
    blocking = {"run", "call", "check_call", "check_output"}

    def kw_true(node, name):
        return any(k.arg == name and getattr(k.value, "value", False) is True for k in node.keywords)

    offenders = []
    for src in sorted(pkg.rglob("*.py")):
        for node in ast.walk(ast.parse(src.read_text())):
            if not isinstance(node, ast.Call) or not kw_true(node, "shell"):
                continue
            fn = node.func
            if not (isinstance(fn, ast.Attribute) and getattr(fn.value, "id", "") == "subprocess"):
                continue
            if fn.attr in blocking or (fn.attr == "Popen" and not kw_true(node, "start_new_session")):
                offenders.append(f"{src.relative_to(pkg)}:{node.lineno}")
    assert offenders == [], f"ungrouped shell=True subprocess at {offenders}; use tools._run_group"


def test_run_group_returns_output_and_code(tmp_path):
    from ryu_ai.tools import _run_group

    r = _run_group("echo out; echo err >&2; exit 3", timeout=10, cwd=str(tmp_path))
    assert (r.stdout, r.stderr, r.returncode) == ("out\n", "err\n", 3)


class TestSearchOutputModes:
    @pytest.fixture
    def tree(self, tmp_path):
        (tmp_path / "a.py").write_text("needle\nneedle\nother\n")
        (tmp_path / "b.py").write_text("needle\n")
        (tmp_path / "c.txt").write_text("nothing\n")
        return tmp_path

    def test_content_mode_default(self, tree):
        te = _executor(tree)
        out = te._exec_search_files({"query": "needle", "path": str(tree)})
        assert "needle" in out

    def test_files_mode_lists_paths_with_counts(self, tree):
        te = _executor(tree)
        out = te._exec_search_files({"query": "needle", "path": str(tree), "output_mode": "files"})
        assert "a.py" in out and "b.py" in out
        assert "│" not in out

    def test_count_mode_sorted(self, tree):
        te = _executor(tree)
        out = te._exec_search_files({"query": "needle", "path": str(tree), "output_mode": "count"})
        assert out.index("a.py") < out.index("b.py")

    def test_bad_output_mode_errors(self, tree):
        te = _executor(tree)
        assert te._exec_search_files({"query": "x", "path": str(tree), "output_mode": "bogus"}).startswith(
            "Error"
        )


class TestReplaceAll:
    def test_multi_file_edit_undo_restores_previous_content(self, tmp_path):
        te = _executor(tmp_path)
        f = tmp_path / "f.txt"
        f.write_text("original\n")
        out = te.exec_tool(
            {
                "name": "multi_file_edit",
                "input": {"edits": [{"path": str(f), "old_str": "original", "new_str": "modified"}]},
            }
        )
        assert "OK" in out
        assert f.read_text() == "modified\n"

        out_undo = te.exec_tool(
            {
                "name": "multi_file_edit",
                "input": {"edits": [{"path": str(f), "command": "undo"}]},
            }
        )
        assert "UNDONE" in out_undo
        assert f.read_text() == "original\n"

        out_empty = te.exec_tool(
            {
                "name": "multi_file_edit",
                "input": {"edits": [{"path": str(f), "command": "undo_edit"}]},
            }
        )
        assert "No undo history" in out_empty

    def test_multi_file_edit_replace_all(self, tmp_path):
        te = _executor(tmp_path)
        f = tmp_path / "f.txt"
        f.write_text("dup\ndup\n")
        out = te._exec_multi_file_edit(
            {"edits": [{"path": str(f), "old_str": "dup", "new_str": "y", "replace_all": True}]}
        )
        assert "OK" in out
        assert f.read_text() == "y\ny\n"

    def test_multi_file_edit_error_teaches_fix(self, tmp_path):
        te = _executor(tmp_path)
        f = tmp_path / "f.txt"
        f.write_text("dup\ndup\n")
        out = te._exec_multi_file_edit(
            {"edits": [{"path": str(f), "old_str": "dup", "new_str": "y"}]}
        )
        assert "replace_all=true" in out

    def test_multi_file_edit_create_insert_and_replace_in_one_call(self, tmp_path):
        te = _executor(tmp_path)
        created = tmp_path / "sub" / "new.py"
        existing = tmp_path / "ex.py"
        existing.write_text("line1\nline3\n")
        out = te.exec_tool(
            {
                "name": "multi_file_edit",
                "input": {
                    "edits": [
                        {"path": str(created), "file_text": "a = 1\nb = 2\n"},
                        {"path": str(existing), "insert_line": 1, "new_str": "line2"},
                        {"path": str(created), "old_str": "b = 2", "new_str": "b = 3"},
                    ]
                },
            }
        )
        assert "CREATED" in out and "INSERTED at line 1" in out and "OK" in out
        assert created.read_text() == "a = 1\nb = 3\n"
        assert existing.read_text() == "line1\nline2\nline3\n"


class TestToolAliases:
    @pytest.mark.parametrize(
        "alias,target",
        [
            ("read", "multi_file_read"),
            ("view", "multi_file_read"),
            ("edit", "multi_file_edit"),
            ("write", "multi_file_edit"),
            ("create", "multi_file_edit"),
            ("grep", "search_files"),
            ("ls", "file_overview"),
        ],
    )
    def test_alias_resolves(self, tmp_path, alias, target):
        te = _executor(tmp_path)
        assert te._TOOL_ALIASES[alias] == target

    def test_unknown_tool_still_errors(self, tmp_path):
        te = _executor(tmp_path)
        assert te.exec_tool({"name": "totally_bogus", "input": {}}).startswith("Error: Unknown tool")

    @pytest.mark.parametrize(
        "leaked",
        [
            "multi_file_read<|channel|>analysis",
            "multi_file_read<|channel|>final",
        ],
    )
    def test_leaked_template_token_is_stripped_before_dispatch(self, tmp_path, leaked):
        """A control token in the name slot must not become the dispatch key.

        One such call reached the audit log verbatim, fell through to
        ``no_such_tool``, and let ``difflib`` guess a replacement at cutoff 0.5.
        """
        te = _executor(tmp_path)
        (tmp_path / "m.py").write_text("marker_leak_xyz\n")
        out = te.exec_tool({"name": leaked, "input": {"files": [{"path": str(tmp_path / "m.py")}]}})
        assert not out.startswith("Error: Unknown tool"), out
        assert "marker_leak_xyz" in out

    def test_alias_dispatch_works(self, tmp_path):
        te = _executor(tmp_path)
        (tmp_path / "m.py").write_text("unique_marker_xyz\n")
        out = te.exec_tool({"name": "grep", "input": {"query": "unique_marker_xyz", "path": str(tmp_path)}})
        assert "unique_marker_xyz" in out


class TestParallelPrefetch:
    def test_parallel_is_faster_and_order_preserving(self, tmp_path, monkeypatch):
        te = _executor(tmp_path)

        def slow(inp):
            time.sleep(0.25)
            return "done"

        te._handlers["multi_file_read"] = slow
        te._handlers["file_overview"] = slow
        tus = [
            {"name": "multi_file_read", "input": {"files": []}, "id": "a"},
            {"name": "file_overview", "input": {"path": "."}, "id": "b"},
        ]
        t0 = time.monotonic()
        te.prefetch_readonly(tus)
        assert time.monotonic() - t0 < 0.45
        assert te.exec_tool({"name": "multi_file_read", "input": {"files": []}, "id": "a"}) == "done"
        assert te.exec_tool({"name": "file_overview", "input": {"path": "."}, "id": "b"}) == "done"

    def test_mutating_tool_halts_prefetch(self, tmp_path):
        te = _executor(tmp_path)
        te.prefetch_readonly(
            [
                {"name": "multi_file_read", "input": {"files": []}, "id": "a"},
                {"name": "bash", "input": {"command": "echo hi"}, "id": "b"},
            ]
        )
        assert te._prefetch == {}

    def test_single_call_not_prefetched(self, tmp_path):
        te = _executor(tmp_path)
        te.prefetch_readonly([{"name": "multi_file_read", "input": {"files": []}, "id": "a"}])
        assert te._prefetch == {}

    def test_get_user_input_never_prefetched(self, tmp_path):
        te = _executor(tmp_path)
        assert "get_user_input" not in te.PARALLEL_SAFE

    def test_prefetch_readonly_propagates_contextvars(self, tmp_path):
        import contextvars

        te = _executor(tmp_path)
        var: contextvars.ContextVar[str] = contextvars.ContextVar("test_turn_var", default="unset")
        seen: list[str] = []

        def read_var(inp):
            seen.append(var.get())
            return var.get()

        te._handlers["multi_file_read"] = read_var
        te._handlers["file_overview"] = read_var
        token = var.set("turn-project-b")
        try:
            te.prefetch_readonly(
                [
                    {"name": "multi_file_read", "input": {"files": []}, "id": "p1"},
                    {"name": "file_overview", "input": {"path": "."}, "id": "p2"},
                ]
            )
        finally:
            var.reset(token)
        assert seen == ["turn-project-b", "turn-project-b"]


class TestSchemaEnumAndEditHints:
    def test_validate_args_rejects_invalid_enum_with_hint(self, tmp_path):
        te = _executor(tmp_path)
        err = te.exec_tool({"name": "git", "input": {"subcommand": "statuz"}})
        assert err.startswith("Error:") and "invalid value 'statuz'" in err
        assert "Did you mean 'status'?" in err

    def test_multi_file_edit_miss_returns_whitespace_and_nearest_line_hint(self, tmp_path):
        te = _executor(tmp_path)
        f = tmp_path / "sample.py"
        f.write_text("def greet():\n    return 'hello world'\n")
        # Whitespace mismatch (different indentation on a multi-line block)
        miss_ws = te._exec_multi_file_edit(
            {"edits": [{"path": str(f), "old_str": "def greet():\n  return 'hello world'", "new_str": "pass"}]}
        )
        assert "string not found" in miss_ws and "line 1" in miss_ws
        # Near-match typo
        miss_near = te._exec_multi_file_edit(
            {"edits": [{"path": str(f), "old_str": "    return 'hello worl'", "new_str": "pass"}]}
        )
        assert "string not found" in miss_near and "nearest line 2" in miss_near

    def test_dir_overview_skips_build_egg_and_venv_dirs(self, tmp_path):
        from ryu_ai.file_overview import dir_overview

        (tmp_path / "pyvenv.cfg").write_text("home = /usr/bin\n")
        for d in ("bin", "lib", "include", "build", "dist", "pkg.egg-info"):
            (tmp_path / d).mkdir()
            (tmp_path / d / "junk.py").write_text("x = 1\n")
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "app.py").write_text("def main():\n    pass\n")

        out = dir_overview(tmp_path, depth=2)
        assert "src/" in out and "app.py" in out
        for d in ("bin/", "lib/", "include/", "build/", "dist/", "pkg.egg-info/"):
            assert d not in out, f"{d} should be skipped"


class TestGitTool:
    def test_unsupported_subcommand_rejected(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_git({"subcommand": "submoduel"})
        assert out.startswith("Error") and "unsupported git subcommand" in out

    def test_metacharacters_rejected(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_git({"subcommand": "log", "args": "HEAD; rm -rf /"})
        assert out.startswith("Error")

    def test_status_summary_collapses_untracked(self, tmp_path):
        te = _executor(tmp_path)
        lines = ["On branch main", "?? a", "?? b", "?? c", " M tracked.py"]
        out = te._summarise_git_status(lines)
        assert "Untracked: 3 file(s)" in out
        assert "tracked.py" in out

    def test_status_summary_handles_porcelain_branch_header(self, tmp_path):
        te = _executor(tmp_path)
        lines = ["## main...origin/main", "?? a", "?? b", "A  new.py", " M tracked.py"]
        out = te._summarise_git_status(lines)
        assert "On branch main...origin/main" in out
        assert "Staged (1):" in out and "A new.py" in out
        assert "Modified, unstaged (1):" in out and "M tracked.py" in out
        assert "Untracked: 2 file(s)" in out
