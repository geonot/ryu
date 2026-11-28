"""N9 — content-addressed read deduplication.

Measured motivation: over 29 days of audit log, re-reads are ~60% of read
events and read tools are 33.8% of all context bytes. ``ryu_ai/core.py`` was
read 80 times.

The whole risk of this feature is answering a read with a reference to text
that is no longer there. These tests pin the three cases that decide that —
unchanged (stub), changed (diff), evicted (full text) — plus the cases where
the right answer is deliberately *not* to dedupe.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())


def _executor(tmp_path: Path, *, read_dedup: bool = True) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=tmp_path,
            plugin_handlers={},
            read_dedup=read_dedup,
            permission_mode="yolo",
            dangerous_commands="yolo",
            sandbox="none",
        ),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    return ToolExecutor(agent)


def _record(te: ToolExecutor, path: Path, result: str, *, view_range=None) -> None:
    """Append a completed multi_file_read exchange, as the loop would."""
    spec = {"path": str(path)}
    if view_range:
        spec["view_range"] = view_range
    te.messages.append(
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "multi_file_read", "input": {"files": [spec]}}
            ],
        }
    )
    te.messages.append(
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": result}]}
    )


def _read(tmp_path: Path, *, read_dedup: bool = True):
    te = _executor(tmp_path, read_dedup=read_dedup)
    return te, te._exec_multi_file_read


def test_first_read_returns_full_text(tmp_path):
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\nthree\n")
    te = _executor(tmp_path)
    out = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "one\ntwo\nthree" in out
    assert "unchanged" not in out


def test_unranged_read_is_byte_capped_with_a_range_pointer(tmp_path):
    target = tmp_path / "big.py"
    target.write_text("".join(f"line_{i:05d} = {'x' * 60}\n" for i in range(1500)))
    te = _executor(tmp_path)
    out = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert len(out) <= ToolExecutor._MAX_UNRANGED_BYTES + 400
    assert "[truncated: lines " in out and "view_range" in out
    ranged = te._exec_multi_file_read({"files": [{"path": str(target), "view_range": [1400, 1500]}]})
    assert "line_01499" in ranged


def test_unchanged_reread_is_stubbed(tmp_path):
    """The core saving: identical content already in context is not re-sent."""
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\nthree\n")
    te = _executor(tmp_path)

    first = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, first)

    second = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "unchanged since" in second
    assert "one\ntwo\nthree" not in second, "stub must not repeat the bytes"
    # A stub still has to say what it is stubbing.
    assert "3 lines" in second
    assert "'one'" in second


def test_changed_file_returns_a_diff_not_the_whole_file(tmp_path):
    """A re-read of a moved file should show what changed, not start over."""
    target = tmp_path / "a.py"
    target.write_text("alpha\nbeta\ngamma\ndelta\nepsilon\n")
    te = _executor(tmp_path)

    first = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, first)

    target.write_text("alpha\nbeta\ngamma\ndelta\nZETA\n")
    second = te._exec_multi_file_read({"files": [{"path": str(target)}]})

    assert "[ryu: changed since" in second
    assert "-epsilon" in second and "+ZETA" in second
    assert "alpha" not in second, "unchanged context lines must not be re-sent"

def test_evicted_read_falls_back_to_full_text(tmp_path):
    """Correctness beats savings: if the old read is gone, send the bytes."""
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\nthree\n")
    te = _executor(tmp_path)

    # A read that was evicted leaves no tool_result behind — only a placeholder.
    te.messages.append({"role": "user", "content": [{"type": "text", "text": "[context evicted — turn 3]"}]})
    te.messages.append({"role": "assistant", "content": [{"type": "text", "text": "[acknowledged]"}]})

    out = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "one\ntwo\nthree" in out
    assert "unchanged" not in out


def test_stub_is_never_itself_resident(tmp_path):
    """A stub references the text; it must not become the next reference."""
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\n")
    te = _executor(tmp_path)

    first = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, first)
    stub = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "unchanged since" in stub

    # The stub is now the most recent result, but the original is still there,
    # so the third read must still be a stub — not "changed" against a stub.
    _record(te, target, stub)
    third = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "[ryu: unchanged since" in third
    # NB: match the full marker — "changed since" is a substring of
    # "unchanged since", so a bare check would pass on the wrong branch.
    assert "[ryu: changed since" not in third


def test_read_dedup_false_sends_every_read_in_full(tmp_path):
    """The kill-criterion lever: one flag restores pre-N9 behaviour."""
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\nthree\n")
    te = _executor(tmp_path, read_dedup=False)

    first = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, first)
    second = te._exec_multi_file_read({"files": [{"path": str(target)}]})

    assert "one\ntwo\nthree" in second
    assert "unchanged" not in second


def test_read_dedup_false_skips_the_residency_scan(tmp_path):
    """Off must mean *free*, not merely inert.

    `_resident_reads` walks every message in the conversation on each read.
    The flag is the kill-criterion lever -- if a stub ever costs more turns
    than it saves, flipping it should restore pre-N9 behaviour including its
    cost profile, not keep paying for a scan whose result is discarded.
    """
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\n")
    te = _executor(tmp_path, read_dedup=False)

    scans = {"n": 0}
    real = te._resident_reads

    def counting():
        scans["n"] += 1
        return real()

    te._resident_reads = counting  # type: ignore[method-assign]
    te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert scans["n"] == 0


def test_old_reads_are_not_used_as_reference(tmp_path):
    """Beyond the age limit the stub would point at something too far away."""
    target = tmp_path / "a.py"
    target.write_text("one\ntwo\n")
    te = _executor(tmp_path)

    first = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, first)
    for i in range(ToolExecutor._READ_MAX_AGE + 2):
        te.messages.append({"role": "assistant", "content": [{"type": "text", "text": f"chatter {i}"}]})

    out = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "one\ntwo" in out
    assert "unchanged" not in out


def test_view_range_reads_are_keyed_separately(tmp_path):
    """A ranged read is not the same content as the whole file, either way."""
    target = tmp_path / "a.py"
    target.write_text("l1\nl2\nl3\nl4\nl5\n")
    te = _executor(tmp_path)

    whole = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, whole)

    ranged = te._exec_multi_file_read({"files": [{"path": str(target), "view_range": [2, 3]}]})
    assert "unchanged" not in ranged, "a window is not the whole file"
    assert "l2" in ranged and "l3" in ranged

    _record(te, target, ranged, view_range=[2, 3])
    again = te._exec_multi_file_read({"files": [{"path": str(target), "view_range": [2, 3]}]})
    assert "unchanged since" in again
    assert "lines 2-3" in again


def test_attachment_failure_skips_rather_than_misattributes(tmp_path):
    """A body containing a ``--- x ---`` line breaks section splitting.

    Mis-pairing a stub with the wrong file would tell the model "you already
    have this" about content it never saw, so the ambiguous result is skipped.
    """
    target = tmp_path / "a.md"
    target.write_text("intro\n--- not a separator ---\noutro\n")
    te = _executor(tmp_path)

    first = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    _record(te, target, first)

    out = te._exec_multi_file_read({"files": [{"path": str(target)}]})
    assert "intro" in out, "must fall back to full text, never a wrong stub"
    assert "unchanged since" not in out


def test_multi_file_read_stubs_only_the_repeated_file(tmp_path):
    """Per-file keys, so a fresh file in the same bundle is still sent."""
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("aaa\nbbb\n")
    b.write_text("ccc\nddd\n")
    te = _executor(tmp_path)

    first = te._exec_multi_file_read({"files": [{"path": str(a)}]})
    _record(te, a, first)

    both = te._exec_multi_file_read({"files": [{"path": str(a)}, {"path": str(b)}]})
    assert "unchanged since" in both
    assert "ccc\nddd" in both, "the unread file must still arrive in full"


def test_non_utf8_and_missing_files_are_unaffected(tmp_path):
    """Dedup sits behind the existing existence/size guards, not in front."""
    te = _executor(tmp_path)
    out = te._exec_multi_file_read({"files": [{"path": str(tmp_path / "nope.py")}]})
    assert "file not found" in out
    assert "unchanged" not in out
