"""Tests for the enhanced tool-use layer:

  1. Pre-dispatch argument validation (missing/unknown/wrong-type args).
  2. Did-you-mean suggestions for unknown tool names.
  3. sequence step-output templating ({{stepN}} / {{stepN.field}}).
  4. tool_help introspection (list + single-tool schema).
  5. apply_patch (dry-run + real apply + failure reporting).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor

TOOLS_JSON = Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json"


def _real_tool_defs() -> list[dict]:
    data = json.loads(TOOLS_JSON.read_text())
    return data if isinstance(data, list) else data.get("tools", [])


def _make_executor(tmp_path: Path, tools=None) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=tools if tools is not None else _real_tool_defs(),
            data_root=tmp_path,
            dangerous_commands="warn",
            shell_timeout=30,
        ),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent)


# ── argument validation ────────────────────────────────────────────────────

class TestArgValidation:
    def test_missing_required_arg(self, tmp_path):
        te = _make_executor(tmp_path)
        # task_create requires title + description.
        out = te.exec_tool({"name": "task_create", "input": {"title": "x"}})
        assert out.startswith("Error")
        assert "description" in out
        assert te._session_tool_errors == 1

    def test_unknown_arg_with_suggestion(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "task_create", "input": {
            "title": "t", "description": "d", "titel": "typo"}})
        assert out.startswith("Error")
        assert "titel" in out
        # 'titel' is close to 'title' → did-you-mean.
        assert "title" in out

    def test_wrong_type(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "task_create", "input": {
            "title": "t", "description": "d", "atomic": "yes"}})
        assert out.startswith("Error")
        assert "atomic" in out and "boolean" in out

    def test_valid_args_pass_through(self, tmp_path, monkeypatch):
        te = _make_executor(tmp_path)
        # Stub the handler so we only test that validation lets it through.
        monkeypatch.setitem(te._handlers, "task_create", lambda inp: "OK")
        out = te.exec_tool({"name": "task_create", "input": {
            "title": "t", "description": "d"}})
        assert out == "OK"

    def test_previous_result_always_allowed(self, tmp_path, monkeypatch):
        te = _make_executor(tmp_path)
        monkeypatch.setitem(te._handlers, "task_create", lambda inp: "OK")
        out = te.exec_tool({"name": "task_create", "input": {
            "title": "t", "description": "d", "previous_result": "x"}})
        assert out == "OK"


class TestDidYouMean:
    def test_unknown_tool_suggests(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "serch_files", "input": {"query": "x"}})
        assert out.startswith("Error: Unknown tool")
        assert "search_files" in out

    def test_totally_unknown_tool_no_crash(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "zzzzzz", "input": {}})
        assert out.startswith("Error: Unknown tool")


# ── sequence templating ──────────────────────────────────────────────────────

class TestSequenceTemplating:
    def test_step_ref_full_result(self, tmp_path, monkeypatch):
        te = _make_executor(tmp_path)
        seen = {}
        monkeypatch.setitem(te._handlers, "bash", lambda inp: f"ran:{inp.get('command')}")

        def _capture(inp):
            seen["echo"] = inp.get("args")
            return "done"
        monkeypatch.setitem(te._handlers, "run", _capture)

        te.exec_tool({"name": "sequence", "input": {"steps": [
            {"tool": "bash", "input": {"command": "hello"}},
            {"tool": "run", "input": {"args": "got {{step1}}"}},
        ]}})
        assert seen["echo"] == "got ran:hello"

    def test_step_ref_json_field(self, tmp_path, monkeypatch):
        te = _make_executor(tmp_path)
        monkeypatch.setitem(te._handlers, "bash", lambda inp: json.dumps({"sha": "abc123"}))
        captured = {}
        monkeypatch.setitem(te._handlers, "run", lambda inp: captured.update(inp) or "ok")
        te.exec_tool({"name": "sequence", "input": {"steps": [
            {"tool": "bash", "input": {"command": "x"}},
            {"tool": "run", "input": {"args": "--rev {{step1.sha}}"}},
        ]}})
        assert captured["args"] == "--rev abc123"

    def test_out_of_range_ref_left_intact(self, tmp_path, monkeypatch):
        te = _make_executor(tmp_path)
        captured = {}
        monkeypatch.setitem(te._handlers, "run", lambda inp: captured.update(inp) or "ok")
        te.exec_tool({"name": "sequence", "input": {"steps": [
            {"tool": "run", "input": {"args": "{{step9}}"}},
        ]}})
        assert captured["args"] == "{{step9}}"


# ── tool_help ────────────────────────────────────────────────────────────────

class TestToolHelp:
    def test_list_all(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "tool_help", "input": {}})
        assert "tools available" in out
        assert "search_files" in out
        assert "apply_patch" in out

    def test_single_tool_schema(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "tool_help", "input": {"name": "task_create"}})
        assert "task_create" in out
        assert "title" in out and "[required]" in out

    def test_unknown_tool_help_suggests(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "tool_help", "input": {"name": "task_creat"}})
        assert out.startswith("Error")
        assert "task_create" in out


# ── apply_patch ──────────────────────────────────────────────────────────────

def _git_available() -> bool:
    try:
        subprocess.run(["git", "--version"], capture_output=True, timeout=10)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _git_available(), reason="git not installed")
class TestApplyPatch:
    def _init_repo(self, tmp_path: Path):
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        return tmp_path

    def test_apply_modifies_file(self, tmp_path, monkeypatch):
        repo = self._init_repo(tmp_path)
        (repo / "f.txt").write_text("line1\nline2\nline3\n")
        monkeypatch.chdir(repo)
        te = _make_executor(repo)
        patch = (
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1,3 +1,3 @@\n"
            " line1\n"
            "-line2\n"
            "+LINE_TWO\n"
            " line3\n"
        )
        out = te.exec_tool({"name": "apply_patch", "input": {"patch": patch}})
        assert "applied cleanly" in out
        assert (repo / "f.txt").read_text() == "line1\nLINE_TWO\nline3\n"

    def test_dry_run_does_not_modify(self, tmp_path, monkeypatch):
        repo = self._init_repo(tmp_path)
        (repo / "f.txt").write_text("a\nb\n")
        monkeypatch.chdir(repo)
        te = _make_executor(repo)
        patch = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+B\n"
        out = te.exec_tool({"name": "apply_patch", "input": {"patch": patch, "dry_run": True}})
        assert "would apply" in out
        assert (repo / "f.txt").read_text() == "a\nb\n"

    def test_bad_patch_reports_error(self, tmp_path, monkeypatch):
        repo = self._init_repo(tmp_path)
        (repo / "f.txt").write_text("a\nb\n")
        monkeypatch.chdir(repo)
        te = _make_executor(repo)
        patch = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n NOPE\n-WRONG\n+X\n"
        out = te.exec_tool({"name": "apply_patch", "input": {"patch": patch}})
        assert out.startswith("Error")

    def test_missing_patch(self, tmp_path):
        te = _make_executor(tmp_path)
        out = te.exec_tool({"name": "apply_patch", "input": {}})
        assert out.startswith("Error")
