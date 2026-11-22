"""Tests for the `lint` tool.

`lint` is the only NEW tool the tool-selection data justified, and it exists
under a specific rule: a specialist earns its slot iff it is ATOMIC and does
STRICTLY MORE than the shell equivalent on an axis the model can perceive.

The evidence (30-day window, .ryu/audit.log): 151 bash calls contained a lint
segment; 79.5% piped that output into tail/grep/head. The model was hand-rolling
summarisation. So the strictly-more axis is SUMMARY, and these tests pin that --
a `lint` tool that merely shells out would be bypassed exactly like `test`
(95.8% bypass) and should not have been built.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ryu_ai.config import PROJECT_TYPE_PRESETS, Config

TOOLS = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())


def _executor(tmp_path, lint_out="", fix_out="", lint_cmd="fakelint", cleaned_out=None):
    """Real ToolExecutor on a fake agent, matching test_permissions.py.

    `config` is a read-only property delegating to `agent.config`, so the
    agent is what gets faked -- not the executor.
    """
    from types import SimpleNamespace

    from ryu_ai.tools import ToolExecutor

    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=tmp_path,
            dangerous_commands="warn",
            shell_timeout=30,
            permission_mode="yolo",
            get_effective_commands=lambda: {
                "build": "",
                "run": "",
                "test": "",
                "lint": lint_cmd,
                "lint_fix": "fakelint --fix" if lint_cmd else "",
            },
        ),
        api=None,
        messages=[],
    )
    te = ToolExecutor(agent)
    calls: list[str] = []
    state = {"fixed": False}

    def fake_run(base, paths):
        cmd = f"{base} {paths}".strip() if paths else base
        calls.append(cmd)
        if "--fix" in base:
            state["fixed"] = True
            return fix_out
        if state["fixed"] and cleaned_out is not None:
            return cleaned_out
        return lint_out

    te._run_lint = fake_run  # type: ignore[method-assign]
    te._calls = calls
    return te


RUFF_OUTPUT = """\
ryu_ai/core.py:12:1: F401 `os` imported but unused
ryu_ai/core.py:88:5: E711 comparison to None
ryu_ai/tools.py:30:1: F401 `sys` imported but unused
ryu_ai/tools.py:41:9: B008 function call in default argument
tui.py:9:1: F401 `re` imported but unused
Found 5 errors.
"""


# ── registration (a half-wired tool is the classic failure) ───────────────


def test_lint_is_in_tools_json():
    assert any(t["name"] == "lint" for t in TOOLS)


def test_lint_schema_advertises_the_strictly_more_behaviour():
    """The description must tell the model why to prefer it over `ruff | tail`.
    A specialist the model cannot perceive as better WILL be bypassed."""
    spec = next(t for t in TOOLS if t["name"] == "lint")
    desc = spec["description"].lower()
    assert "summar" in desc
    props = spec["input_schema"]["properties"]
    assert {"paths", "fix", "max_findings"} <= set(props)


def test_lint_has_a_handler():
    from ryu_ai.tools import ToolExecutor

    assert hasattr(ToolExecutor, "_exec_lint")


def test_lint_has_a_capability_and_a_group():
    from ryu_ai import toolsets
    from ryu_ai.permissions import TOOL_CAPABILITIES

    assert TOOL_CAPABILITIES["lint"] == "exec"
    assert "lint" in toolsets.GROUPS["project"]


@pytest.mark.parametrize("ptype", sorted(PROJECT_TYPE_PRESETS))
def test_every_project_preset_defines_a_linter(ptype):
    assert "lint_command" in PROJECT_TYPE_PRESETS[ptype]


def test_effective_commands_exposes_lint():
    cfg = Config()
    cfg.project_type = "python"
    cmds = cfg.get_effective_commands()
    assert cmds["lint"] == "ruff check ."
    assert cmds["lint_fix"] == "ruff check . --fix"


def test_explicit_lint_command_overrides_preset():
    cfg = Config()
    cfg.project_type = "python"
    cfg.lint_command = "flake8 --max-line-length 100"
    assert cfg.get_effective_commands()["lint"] == "flake8 --max-line-length 100"


# ── the strictly-more behaviour ──────────────────────────────────────────


def test_output_is_grouped_by_rule_and_file(tmp_path):
    """THE JUSTIFICATION. Raw linter output is a flat list; this returns
    counts by rule and worst-offending files, which is what the model was
    building by hand with `| grep | sort | uniq -c`."""
    te = _executor(tmp_path, lint_out=RUFF_OUTPUT)
    out = te._exec_lint({})
    assert "5 finding(s) across 3 file(s)" in out
    assert "By rule:" in out and "F401" in out
    assert "Worst files:" in out


def test_long_output_is_truncated_with_a_count(tmp_path):
    """The reason 79.5% of lint calls piped into tail/head. If the tool does
    not truncate, the bypass survives."""
    many = "\n".join(f"f{i}.py:{i}:1: F401 unused import" for i in range(100))
    te = _executor(tmp_path, lint_out=many)
    out = te._exec_lint({"max_findings": 10})
    assert "100 finding(s)" in out
    assert "90 more" in out


def test_max_findings_is_clamped(tmp_path):
    te = _executor(tmp_path, lint_out=RUFF_OUTPUT)
    assert "finding(s)" in te._exec_lint({"max_findings": 99999})
    assert "finding(s)" in te._exec_lint({"max_findings": -5})
    assert "finding(s)" in te._exec_lint({"max_findings": "junk"})


def test_clean_run_says_so_instead_of_dumping_output(tmp_path):
    te = _executor(tmp_path, lint_out="All checks passed!\n")
    assert "clean" in te._exec_lint({}).lower()


def test_paths_are_forwarded(tmp_path):
    te = _executor(tmp_path, lint_out=RUFF_OUTPUT)
    te._exec_lint({"paths": "ryu_ai/core.py"})
    assert te._calls[-1].endswith("ryu_ai/core.py")


def test_fix_reports_what_it_healed(tmp_path):
    te = _executor(
        tmp_path,
        lint_out=RUFF_OUTPUT,
        fix_out="Found 5 errors (5 fixed, 0 remaining).\n",
        cleaned_out="All checks passed!\n",
    )
    out = te._exec_lint({"fix": True})
    assert "Auto-fix applied (5 finding(s) resolved)" in out


def test_missing_lint_command_is_a_clear_error(tmp_path):
    te = _executor(tmp_path, lint_cmd="")
    out = te._exec_lint({})
    assert "Error" in out and "lint_command" in out


def test_non_finding_noise_is_ignored(tmp_path):
    """ruff's context lines (`  |`, `help:`, `-->`) are not findings."""
    noisy = RUFF_OUTPUT + "  |\n  = help: remove the import\n  --> ryu_ai/core.py:12\n"
    te = _executor(tmp_path, lint_out=noisy)
    assert "5 finding(s)" in te._exec_lint({})


# ── ruff's DEFAULT (vertical) format ──────────────────────────────────────

RUFF_VERTICAL = """\
I001 [*] Import block is un-sorted or un-formatted
 --> a.py:1:1
  |
1 | / import os
2 | | import sys
  | |__________^
3 |   x=1
  |
help: Organize imports

F401 [*] `os` imported but unused
 --> a.py:1:8
  |
1 | import os
  |        ^^
help: Remove unused import: `os`

F401 [*] `json` imported but unused
 --> b.py:1:8
help: Remove unused import: `json`

Found 3 errors.
[*] 3 fixable with the `--fix` option.
"""


def test_default_vertical_format_is_parsed(tmp_path):
    """REGRESSION: the tool printed "Lint clean — no findings." and
    "Found 4 errors." in the same output. `ruff check .` defaults to the
    vertical format, whose locations live on `--> path:line:col` lines, so the
    concise-only parser matched nothing and the clean branch swallowed it."""
    te = _executor(tmp_path, lint_out=RUFF_VERTICAL)
    out = te._exec_lint({})
    assert "Lint clean" not in out
    assert "3 finding(s) across 2 file(s)" in out
    assert "a.py:1:1: I001" in out
    assert "b.py:1:8: F403" not in out  # rule comes from the block header
    assert "b.py:1:8: F401" in out


def test_summary_contradiction_never_reports_clean(tmp_path):
    """If the linter says findings exist and the parser recognised none, say
    exactly that instead of claiming clean."""
    te = _executor(tmp_path, lint_out="some-unparseable\n" * 3 + "Found 7 errors.\n")
    out = te._exec_lint({})
    assert "Lint clean" not in out
    assert "7 finding(s)" in out and "could not be parsed" in out


def test_counts_with_the_plain_command_before_fixing(tmp_path):
    """The before/after counts must use the plain lint command: the old code
    ran the *fix* command twice, applying fixes once more than intended."""
    te = _executor(
        tmp_path,
        lint_out="Found 5 errors.\n",
        fix_out="Found 5 errors (5 fixed, 0 remaining).\n",
        cleaned_out="All checks passed!\n",
    )
    out = te._exec_lint({"fix": True, "paths": "src/"})
    assert "Auto-fix applied (5 finding(s) resolved)" in out
    assert te._calls[:2] == ["fakelint src/", "fakelint --fix src/"]


# ── path scoping replaces the preset's built-in target ────────────────────


@pytest.mark.parametrize(
    ("base", "paths", "expected"),
    [
        ("ruff check .", "b.py", "ruff check b.py"),
        ("npx eslint .", "src/a.js", "npx eslint src/a.js"),
        ("cargo clippy", "src/", "cargo clippy src/"),
        ("go vet ./...", "pkg/x", "go vet pkg/x"),
        ("mvn -q checkstyle:check", "pom.xml", "mvn -q checkstyle:check pom.xml"),
        ("flake8 --max-line-length 100", "x.py", "flake8 --max-line-length 100 x.py"),
        ("ruff check .", "", "ruff check ."),
    ],
)
def test_paths_replace_the_builtin_target(base, paths, expected):
    """`ruff check . b.py` lints everything and reports b.py twice; the
    caller's paths must replace the target, not extend it."""
    from ryu_ai.tools import ToolExecutor

    assert ToolExecutor._scoped_lint_cmd(base, paths) == expected
