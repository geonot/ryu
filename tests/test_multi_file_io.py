"""multi_file_read / multi_file_edit: a result never describes a state that
differs from the state on disk."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor


@pytest.fixture
def te(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tools_json = Path(__file__).parent.parent / "ryu_ai" / "tools.json"
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=json.loads(tools_json.read_text()),
            data_root=tmp_path / ".ryu",
            dangerous_commands="warn",
            shell_timeout=30,
            permission_mode="yolo",
            sandbox_mode="off",
            read_dedup=False,
        ),
        api=None,
        messages=[],
        _undo_history={},
        project_root=tmp_path,
    )
    return ToolExecutor(agent)


def _edit(te, *edits, **kw):
    return te.exec_tool({"name": "multi_file_edit", "input": {"edits": list(edits), **kw}, "id": "e"})


def test_read_batch_survives_a_non_utf8_file_and_says_so(te, tmp_path):
    (tmp_path / "good.txt").write_text("hello\n")
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9\n")
    (tmp_path / "adir").mkdir()
    out = te.exec_tool(
        {
            "name": "multi_file_read",
            "input": {"files": [{"path": "good.txt"}, {"path": "latin.txt"}, {"path": "adir"}, {"path": "good.txt", "view_range": [1, 1]}]},
            "id": "r",
        }
    )
    assert "hello" in out
    assert "caf\ufffd" in out and "not valid UTF-8 (first bad byte at offset 3)" in out
    assert f"--- {tmp_path / 'adir'} ---\nError: IsADirectoryError" in out
    assert out.count("hello") == 2


def test_throw_mid_batch_reports_what_landed(te, tmp_path):
    (tmp_path / "a.txt").write_text("one\n")
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9\n")
    (tmp_path / "c.txt").write_text("x\n")
    out = _edit(
        te,
        {"path": "a.txt", "old_str": "one", "new_str": "two"},
        {"path": "latin.txt", "old_str": "caf", "new_str": "tea"},
        {"path": "c.txt", "old_str": "x", "new_str": "y"},
    )
    assert (tmp_path / "a.txt").read_text() == "two\n"
    assert (tmp_path / "latin.txt").read_bytes() == b"caf\xe9\n"
    assert (tmp_path / "c.txt").read_text() == "x\n"
    assert "Edit 1 (" in out and "): OK" in out
    assert "Edit 2 (" in out and "not applied: ValueError: cannot edit non-UTF-8 file (invalid bytes at offset 3)" in out
    assert out.splitlines()[-1] == "Applied 1 of 3 edits; edit 3 not attempted."


def test_throw_with_continue_on_error_counts_every_edit(te, tmp_path):
    (tmp_path / "a.txt").write_text("one\n")
    (tmp_path / "d").mkdir()
    out = _edit(
        te,
        {"path": "d", "old_str": "a", "new_str": "b"},
        {"path": "a.txt", "old_str": "one", "new_str": "two"},
        continue_on_error=True,
    )
    assert (tmp_path / "a.txt").read_text() == "two\n"
    assert "Edit 1 (" in out and "not applied: IsADirectoryError" in out
    assert out.splitlines()[-1] == "Applied 1 of 2 edits."


def test_all_applied_has_no_summary_line(te, tmp_path):
    (tmp_path / "a.txt").write_text("one\n")
    out = _edit(te, {"path": "a.txt", "old_str": "one", "new_str": "two"})
    assert "Applied" not in out


def test_crlf_file_keeps_crlf_through_replace_insert_and_undo(te, tmp_path):
    p = tmp_path / "w.txt"
    p.write_bytes(b"a\r\nb\r\nc\r\n")
    _edit(te, {"path": "w.txt", "old_str": "b\nc", "new_str": "B\nC"})
    assert p.read_bytes() == b"a\r\nB\r\nC\r\n"
    _edit(te, {"path": "w.txt", "command": "insert", "insert_line": 1, "new_str": "i1\ni2"})
    assert p.read_bytes() == b"a\r\ni1\r\ni2\r\nB\r\nC\r\n"
    _edit(te, {"path": "w.txt", "command": "undo"})
    assert p.read_bytes() == b"a\r\nB\r\nC\r\n"
    _edit(te, {"path": "w.txt", "command": "undo"})
    assert p.read_bytes() == b"a\r\nb\r\nc\r\n"


def test_mixed_endings_take_the_dominant_one_and_undo_restores_bytes(te, tmp_path):
    p = tmp_path / "m.txt"
    original = b"a\r\nb\r\nc\nd\r\n"
    p.write_bytes(original)
    _edit(te, {"path": "m.txt", "old_str": "a", "new_str": "A"})
    assert p.read_bytes() == b"A\r\nb\r\nc\r\nd\r\n"
    _edit(te, {"path": "m.txt", "command": "undo"})
    assert p.read_bytes() == original
    lf = tmp_path / "lf.txt"
    lf.write_bytes(b"a\nb\n")
    _edit(te, {"path": "lf.txt", "old_str": "a", "new_str": "A"})
    assert lf.read_bytes() == b"A\nb\n"


def test_empty_old_str_with_replace_all_is_refused(te, tmp_path):
    p = tmp_path / "e.txt"
    p.write_text("abc")
    out = _edit(te, {"path": "e.txt", "old_str": "", "new_str": "X", "replace_all": True})
    assert p.read_text() == "abc"
    assert "old_str is empty" in out and "'create'" in out and "'insert'" in out
    out = _edit(te, {"path": "e.txt", "old_str": " ", "new_str": "X"})
    assert "old_str is empty" not in out


def test_insert_after_last_line_without_newline_is_not_glued(te, tmp_path):
    p = tmp_path / "n.txt"
    p.write_text("abc")
    _edit(te, {"path": "n.txt", "command": "insert", "insert_line": 2, "new_str": "X"})
    assert p.read_text() == "abc\nX\n"
    q = tmp_path / "q.txt"
    q.write_text("abc\n")
    _edit(te, {"path": "q.txt", "command": "insert", "insert_line": 1, "new_str": "X"})
    assert q.read_text() == "abc\nX\n"
