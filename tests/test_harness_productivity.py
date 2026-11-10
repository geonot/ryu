"""Harness fixes traced to specific live failures in .ryu/audit.log.

Each class names the recorded failure it prevents:

1. ``timeout`` was an unknown argument (one call passed 180000) and expiry
   discarded all output (14 calls returned bare "Error: Command timed out").
2. ``test`` APPENDED a caller's paths to the configured selector, so
   ``args='tests/test_a.py tests/test_b.py -q'`` ran the whole suite and timed
   out at 120s.
3. ``multi_file_edit`` items missing ``path`` reached the handler and failed
   with ``[Errno 21] Is a directory: '.'`` (3 calls) because nothing validated
   the item shape.
4. ``memory`` rejected a comma-string ``tags`` that the schema description and
   the handler both promise (1 call).
5. ``search_files`` could only take one path, so 77 recorded
   ``grep PAT a.py b.py`` calls had no specialist equivalent.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())
TOOL_DEFS = {t["name"]: t for t in TOOLS}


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


class TestTimeoutBudget:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (None, 30),        # unset -> project default
            (45, 45),
            ("60", 60),
            (180000, 180),     # the recorded unit mix-up, read as ms
            (10_000_000, 3600),  # capped
            (999_999, 999),    # ms -> 999s, under the cap
            (0, 30),           # nonsense -> default
            ("soon", 30),
        ],
    )
    def test_timeout_resolution(self, tmp_path, raw, expected):
        te = _executor(tmp_path)
        assert te._call_timeout({} if raw is None else {"timeout": raw}) == expected

    def test_timeout_is_a_declared_argument(self, tmp_path):
        """The recorded call passed timeout=180000 and was rejected as unknown."""
        te = _executor(tmp_path)
        assert te._validate_args("bash", TOOL_DEFS["bash"], {"command": "ls", "timeout": 180}) is None
        assert te._validate_args("test", TOOL_DEFS["test"], {"timeout": 300}) is None

    def test_expiry_keeps_partial_output(self, tmp_path):
        """14 recorded calls lost everything they had printed."""
        te = _executor(tmp_path)
        out = te._exec_bash({"command": "echo partial-marker; sleep 5", "timeout": 1})
        assert out.startswith("Error"), "failures are counted by this prefix"
        assert "PARTIAL" in out
        assert "partial-marker" in out

    def test_expiry_without_output_says_so(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_bash({"command": "sleep 5", "timeout": 1})
        assert out.startswith("Error")
        assert "no output before the kill" in out

    def test_killed_streams_are_decoded(self):
        """TimeoutExpired carries bytes even under text=True (CPython 3.14)."""
        import subprocess

        exc = subprocess.TimeoutExpired("x", 1, output=b"hello\n", stderr=b"oops\n")
        assert ToolExecutor._timeout_partial(exc) == "hello\noops\n"


class TestTestCommandScoping:
    def test_paths_replace_the_configured_selector(self, tmp_path):
        te = _executor(tmp_path)
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_a.py").write_text("")
        (tmp_path / "tests" / "test_b.py").write_text("")
        import os

        prev = Path.cwd()
        os.chdir(tmp_path)
        try:
            got = te._build_test_command("python -m pytest tests/ -q", "tests/test_a.py tests/test_b.py -q")
        finally:
            os.chdir(prev)
        assert got == "python -m pytest tests/test_a.py tests/test_b.py -q"

    def test_flags_still_append(self, tmp_path):
        te = _executor(tmp_path)
        assert te._build_test_command("pytest -q", "-k foo -x") == "pytest -q -k foo -x"

    def test_program_name_is_never_treated_as_selector(self, tmp_path):
        """`python` exists in some checkouts; deleting it would break the command."""
        te = _executor(tmp_path)
        (tmp_path / "python").write_text("")
        import os

        prev = Path.cwd()
        os.chdir(tmp_path)
        try:
            got = te._build_test_command("python -m pytest tests", "-k x")
        finally:
            os.chdir(prev)
        assert got == "python -m pytest tests -k x"

    def test_no_args_is_unchanged(self, tmp_path):
        te = _executor(tmp_path)
        assert te._build_test_command("pytest tests/", "") == "pytest tests/"


class TestNestedItemValidation:
    def test_missing_path_in_edit_item_is_reported(self, tmp_path):
        """Recorded as [Errno 21] Is a directory: '.' when path defaulted to ''."""
        te = _executor(tmp_path)
        err = te._validate_args(
            "multi_file_edit",
            TOOL_DEFS["multi_file_edit"],
            {"edits": [{"old_str": "a", "new_str": "b"}]},
        )
        assert err is not None
        assert "edits[0]" in err and "'path'" in err

    def test_unknown_item_key_is_reported(self, tmp_path):
        te = _executor(tmp_path)
        err = te._validate_args(
            "multi_file_edit",
            TOOL_DEFS["multi_file_edit"],
            {"edits": [{"path": "a.py", "old_str": "a", "new_str": "b", "oldstr": "typo"}]},
        )
        assert err is not None and "oldstr" in err

    def test_non_object_item_is_reported(self, tmp_path):
        te = _executor(tmp_path)
        err = te._validate_args("multi_file_read", TOOL_DEFS["multi_file_read"], {"files": ["a.py"]})
        assert err is not None and "files[0]" in err

    def test_valid_payload_still_passes(self, tmp_path):
        te = _executor(tmp_path)
        ok = {"edits": [{"path": "a.py", "old_str": "a", "new_str": "b", "replace_all": True}]}
        assert te._validate_args("multi_file_edit", TOOL_DEFS["multi_file_edit"], ok) is None


class TestTagCoercion:
    def test_comma_string_is_accepted(self, tmp_path):
        """The description promises it and the handler splits it."""
        te = _executor(tmp_path)
        inp = {"action": "set", "key": "k", "data": "d", "tags": "alpha,beta"}
        assert te._validate_args("memory", TOOL_DEFS["memory"], inp) is None

    def test_real_array_still_accepted(self, tmp_path):
        te = _executor(tmp_path)
        inp = {"action": "set", "key": "k", "data": "d", "tags": ["a"]}
        assert te._validate_args("memory", TOOL_DEFS["memory"], inp) is None

    def test_other_string_where_array_expected_still_rejected(self, tmp_path):
        te = _executor(tmp_path)
        err = te._validate_args("multi_file_read", TOOL_DEFS["multi_file_read"], {"files": "a.py"})
        assert err is not None and "should be array" in err


class TestSearchMultiplePaths:
    @pytest.fixture(autouse=True)
    def _cwd(self, tmp_path, monkeypatch):
        """Relative search paths resolve against the working directory."""
        monkeypatch.chdir(tmp_path)

    def test_searches_several_explicit_files(self, tmp_path):
        """Structural fix for 77 recorded `grep PAT a.py b.py` bypasses."""
        te = _executor(tmp_path)
        (tmp_path / "a.py").write_text("needle in a\n")
        (tmp_path / "b.py").write_text("needle in b\n")
        (tmp_path / "c.py").write_text("nothing\n")
        out = te._exec_search_files({"query": "needle", "paths": ["a.py", "b.py"]})
        assert "Found 2 match" in out
        assert "a.py" in out and "b.py" in out
        assert "c.py" not in out

    def test_deduplicates_file_named_by_two_entries(self, tmp_path):
        te = _executor(tmp_path)
        (tmp_path / "a.py").write_text("needle\n")
        out = te._exec_search_files({"query": "needle", "paths": ["a.py", "a.py"], "output_mode": "count"})
        assert "Found 1 match" in out

    def test_file_and_directory_mixed(self, tmp_path):
        te = _executor(tmp_path)
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "m.py").write_text("needle\n")
        (tmp_path / "solo.py").write_text("needle\n")
        out = te._exec_search_files({"query": "needle", "paths": ["solo.py", "pkg"]})
        assert "Found 2 match" in out

    def test_single_path_still_works(self, tmp_path):
        te = _executor(tmp_path)
        (tmp_path / "a.py").write_text("needle\n")
        assert "Found 1 match" in te._exec_search_files({"query": "needle", "path": str(tmp_path)})

    def test_missing_path_errors_clearly(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_search_files({"query": "needle", "paths": ["nope.py"]})
        assert out.startswith("Error") and "not found" in out
