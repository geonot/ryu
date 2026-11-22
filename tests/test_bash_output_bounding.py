"""Write-time bounding of large ``bash`` output.

The rule this pins: a tool result must be decided ONCE, when it is produced,
and never rewritten afterwards. Mutating a message mid-history invalidates the
cached prefix from that point on (ryu marks a moving breakpoint at the tail, so
anything behind the edit is re-billed at full price), which makes
"clear results after N turns" strictly more expensive than bounding at write
time -- at N>1 the invalidation cost exceeds the tokens reclaimed.

So the saving has to come from what gets stored, not from what gets deleted.
These tests hold that line.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())


def _executor(tmp_path: Path) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=tmp_path,
            dangerous_commands="yolo",
            shell_timeout=30,
            permission_mode="yolo",
            sandbox="none",
            get_effective_commands=lambda: {"build": "", "run": "", "test": "", "lint": "", "lint_fix": ""},
        ),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent)


def _big_output(lines: int = 600) -> str:
    # Each line ends in a distinctive marker so head and tail are checkable.
    return "\n".join(f"{i:04d} " + "x" * 40 for i in range(lines))


def _completed(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args="cmd", returncode=0, stdout=stdout, stderr="")


def test_large_output_keeps_head_and_tail(tmp_path):
    """Head-only truncation threw away the interesting line.

    The motivating case is curl/grep/sed: the answer is the LAST line, and the
    20KB head cap discarded it.
    """
    out = _executor(tmp_path)._format_bash_output(_completed(_big_output()))
    assert out.startswith("0000 ")
    assert out.rstrip().endswith("x" * 40)
    assert "0599" in out  # the final numbered line survived


def test_middle_is_elided_with_a_byte_accounting(tmp_path):
    out = _executor(tmp_path)._format_bash_output(_completed(_big_output()))
    assert "bytes omitted" in out
    assert len(out) < len(_big_output()) / 2


def test_full_text_is_spilled_and_named_in_the_notice(tmp_path):
    """The middle must be recoverable, not silently destroyed."""
    out = _executor(tmp_path)._format_bash_output(_completed(_big_output()))
    spilled = list((tmp_path / "out").glob("*.txt"))
    assert len(spilled) == 1
    assert str(spilled[0]) in out
    assert spilled[0].read_text() == _big_output().rstrip()


def test_persist_true_restores_the_capped_behaviour(tmp_path):
    """Opting in means "I want the bytes inline", so no spill and no tail."""
    te = _executor(tmp_path)
    out = te._format_bash_output(_completed(_big_output()), persist=True)
    assert len(out) <= te._MAX_BASH_OUTPUT_BYTES + 100
    assert "truncated at" in out
    assert not list((tmp_path / "out").glob("*.txt"))


def test_small_output_is_untouched(tmp_path):
    out = _executor(tmp_path)._format_bash_output(_completed("hello\nworld"))
    assert out == "hello\nworld"


def test_spill_files_are_pruned(tmp_path):
    """.ryu must not become a second audit log."""
    te = _executor(tmp_path)
    for _ in range(ToolExecutor._SPILL_KEEP + 5):
        te._spill_output("x")
    assert len(list((tmp_path / "out").glob("*.txt"))) == ToolExecutor._SPILL_KEEP


def test_bash_schema_advertises_persist():
    spec = next(t for t in TOOLS if t["name"] == "bash")
    assert "persist" in spec["input_schema"]["properties"]
