"""Audit ``origin`` must say whether a pytest test is running, not whether pytest was imported.

Task 57: the eval guard run by finish/task_complete imports pytest into the live
process (evalcli.py:46). From the first ``finish`` at 22:09:56 every live call in
session 20261130T215520Z was tagged ``test``, including the 71 task_complete
calls for task 56, which made them look guard-driven when they were not.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from ryu_ai.evalcli import run_evals
from ryu_ai.tools import ToolExecutor

REPO = Path(__file__).resolve().parent.parent


def test_audit_session_matches_trace_file_so_effectiveness_can_join(tmp_path, monkeypatch):
    """The executor stamped audit rows with its own clock and the tracer named its
    file from another, seconds apart: 49 trace sessions, 0 joined, convergence n/a."""
    from types import SimpleNamespace

    from ryu_ai.effectiveness import collect
    from ryu_ai.trace import SessionTracer

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    tracer = SessionTracer(tmp_path / "trace")
    tracer.path = tracer.path.rename(tracer.path.with_name("session_19990101T000000Z.jsonl"))
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
        tracer=tracer,
    )
    te = ToolExecutor(agent)
    tracer.emit("api_call", input_tokens=1000, output_tokens=10)
    te._audit_log("bash", {"command": "ls"}, "ok")

    row = json.loads((tmp_path / "audit.log").read_text().splitlines()[-1])
    assert row["session"] == "19990101T000000Z"
    e = collect(audit_path=tmp_path / "audit.log", trace_dir=tmp_path / "trace", days=None)
    assert e._joined_ids == {"19990101T000000Z"}
    assert e.convergence is not None


def test_audit_rotation_happens_under_the_file_lock_and_loses_no_log(tmp_path):
    """Task 92: rotation ran before file_lock, so a writer could roll the log while
    another process held the lock, and two writers could each roll once (log lost)."""
    import threading
    import time
    from types import SimpleNamespace

    from ryu_ai.locking import file_lock

    audit = tmp_path / "audit.log"
    audit.write_text("OLD\n" * 1000)

    def executor():
        agent = SimpleNamespace(
            config=SimpleNamespace(tools=[], data_root=tmp_path),
            api=None,
            messages=[],
            context_mgr=None,
            _undo_history={},
            tracer=None,
        )
        te = ToolExecutor(agent)
        te._AUDIT_MAX_BYTES = 2000
        return te

    writers = [executor(), executor()]
    threads = [
        threading.Thread(target=te._audit_log, args=("bash", {"command": f"w{i}"}, "ok"))
        for i, te in enumerate(writers)
    ]
    with file_lock(audit):
        for t in threads:
            t.start()
        time.sleep(0.3)
        assert audit.read_text() == "OLD\n" * 1000, "log rotated while another holder had the lock"
        assert not audit.with_suffix(".log.1").exists()
    for t in threads:
        t.join(5)

    rolled = audit.with_suffix(".log.1").read_text()
    assert rolled == "OLD\n" * 1000
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    assert sorted(r["input"]["command"] for r in rows) == ["w0", "w1"]


def test_origin_is_live_when_pytest_is_imported_but_no_test_runs(monkeypatch):
    assert "pytest" in sys.modules
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert ToolExecutor._audit_origin() == "live"


def test_origin_is_test_inside_a_test():
    assert ToolExecutor._audit_origin() == "test"


@pytest.mark.skipif(not (REPO / "tests" / "eval").is_dir(), reason="needs the repo checkout")
def test_live_tool_call_after_the_eval_guard_is_tagged_live(tmp_path, monkeypatch):
    """Task 59: the origin of a live executor survives a guard run in the same process."""
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    marker = os.environ.pop("PYTEST_CURRENT_TEST", None)
    try:
        agent = SimpleNamespace(
            config=SimpleNamespace(tools=[], data_root=tmp_path), api=None, messages=[], context_mgr=None, _undo_history={}
        )
        te = ToolExecutor(agent)
    finally:
        if marker is not None:
            os.environ["PYTEST_CURRENT_TEST"] = marker
    rc, out = run_evals()
    assert rc == 0, out[-2000:]
    # Whatever the guard left behind -- pytest imported, PYTEST_CURRENT_TEST set --
    # the write-time state now says "test"; the live executor must not.
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "leaked by a guard")
    te.exec_tool({"name": "fetch_result", "input": {"id": "nope"}})
    entries = [json.loads(ln) for ln in (tmp_path / "audit.log").read_text().splitlines()]
    assert [e["origin"] for e in entries if e["tool"] == "fetch_result"] == ["live"]


@pytest.mark.skipif(not (REPO / "tests" / "eval").is_dir(), reason="needs the repo checkout")
def test_eval_guard_does_not_import_pytest_into_the_caller():
    import subprocess

    probe = "import sys; from ryu_ai.evalcli import run_evals; rc, _ = run_evals(); print(rc, 'pytest' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", probe], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert out.stdout.split() == ["0", "False"], out.stdout + out.stderr


def _task_complete_count(log: Path) -> int:
    if not log.exists():
        return 0
    n = 0
    for line in log.read_text(errors="replace").splitlines():
        try:
            n += json.loads(line).get("tool") == "task_complete"
        except ValueError:
            continue
    return n


@pytest.mark.skipif(not (REPO / "tests" / "eval").is_dir(), reason="needs the repo checkout")
def test_eval_guard_does_not_touch_the_live_repo():
    """The guard task_complete runs must not append to this repo's audit log or bump VERSION."""
    log = REPO / ".ryu" / "audit.log"
    version = (REPO / "VERSION").read_text()
    before = _task_complete_count(log)
    rc, out = run_evals()
    assert rc == 0, out[-2000:]
    assert _task_complete_count(log) == before
    assert (REPO / "VERSION").read_text() == version
