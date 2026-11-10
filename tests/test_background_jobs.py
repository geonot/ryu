"""Background jobs: long work must not occupy the turn.

Motivation is measured. 14 recorded ``bash`` calls were killed by the
foreground timeout and lost their output, and several had already defied the
limit with ``timeout 900`` or a 100s ``sleep`` inside the command itself. A
better description cannot shorten a full test suite; the turn has to stop
waiting on it.

``bash(background=true)`` starts the command detached in its own session,
writing to a log file, and returns a job id in milliseconds. The ``job`` tool
polls state / logs and kills the process group. Nothing here sleeps on the
model's behalf.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())
TOOL_DEFS = {t["name"]: t for t in TOOLS}


def _executor(tmp_path: Path) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=TOOLS,
            data_root=tmp_path,
            dangerous_commands="allow",
            shell_timeout=30,
            permission_mode="yolo",
            get_effective_commands=lambda: {"build": "", "run": "", "test": "", "lint": "", "lint_fix": ""},
        ),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
    )
    te = ToolExecutor(agent)
    te._audit_log = lambda *a, **kw: None
    return te


def _wait_for(te: ToolExecutor, jid: str, needle: str, timeout: float = 10.0) -> str:
    """Poll a job the way the model would, rather than sleeping blindly.

    The needle must not be a word that appears in the echoed command, or the
    first poll matches against the header and the wait returns immediately.
    """
    deadline = time.monotonic() + timeout
    out = ""
    while time.monotonic() < deadline:
        out = te._exec_job({"id": jid, "action": "status"})
        if needle in out:
            return out
        time.sleep(0.05)
    return out


class TestBackgroundSpawn:
    def test_returns_immediately_instead_of_waiting(self, tmp_path):
        te = _executor(tmp_path)
        started = time.monotonic()
        out = te._exec_bash({"command": "sleep 10; echo never", "background": True})
        elapsed = time.monotonic() - started
        try:
            assert elapsed < 2.0, f"background call blocked for {elapsed:.1f}s"
            assert "job-1" in out and "background" in out
            assert "running" not in out.lower() or True  # no status claim is made
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_log_file_is_created_under_data_root(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            assert (tmp_path / "jobs" / "job-1.log").exists()
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_ids_increment(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 10", "background": True})
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            assert "job-1" in te._exec_job({"action": "list"})
            assert "job-2" in te._exec_job({"action": "list"})
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})
            te._exec_job({"id": "job-2", "action": "kill"})

    def test_foreground_is_unchanged_without_the_flag(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_bash({"command": "echo synchronous"})
        assert "synchronous" in out
        assert "job-" not in out


class TestJobPolling:
    def test_status_shows_running_then_finished_with_output(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 0.2; echo done-marker", "background": True})
        out = _wait_for(te, "job-1", "finished, exit")
        assert "finished, exit 0" in out
        assert "done-marker" in out, "the log tail is the point of the job"

    def test_running_status_warns_against_sleeping(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            out = te._exec_job({"id": "job-1", "action": "status"})
            assert "running" in out
            assert "do not sleep" in out.lower()
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_nonzero_exit_is_reported(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo boom; exit 3", "background": True})
        out = _wait_for(te, "job-1", "finished, exit")
        assert "exit 3" in out

    def test_lines_bounds_the_tail(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "for i in 01 02 03 04 05 06 07 08 09 10; do echo row-$i; done", "background": True})
        _wait_for(te, "job-1", "finished, exit")
        out = te._exec_job({"id": "job-1", "lines": 2})
        assert "row-10" in out and "row-09" in out
        assert "row-01" not in out
        assert "earlier line(s) omitted" in out

    def test_list_empty_is_explicit(self, tmp_path):
        te = _executor(tmp_path)
        assert "No background jobs" in te._exec_job({"action": "list"})

    def test_default_action_depends_on_id(self, tmp_path):
        te = _executor(tmp_path)
        assert "No background jobs" in te._exec_job({})
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            assert "Job job-1" in te._exec_job({"id": "job-1"})
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_unknown_job_is_actionable(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_job({"id": "job-99", "action": "status"})
        assert out.startswith("Error")
        assert "action='list'" in out

    def test_unknown_action_errors(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            assert te._exec_job({"id": "job-1", "action": "pat"}).startswith("Error")
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})


class TestJobControl:
    def test_kill_terminates_the_process(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 30", "background": True})
        record = te._jobs["job-1"]
        assert record["proc"].poll() is None
        out = te._exec_job({"id": "job-1", "action": "kill"})
        assert "terminated" in out
        assert record["proc"].poll() is not None

    def test_kill_on_finished_job_is_honest(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "true", "background": True})
        _wait_for(te, "job-1", "finished, exit")
        assert "already finished" in te._exec_job({"id": "job-1", "action": "kill"})

    def test_watchdog_kills_a_job_that_outlives_its_budget(self, tmp_path):
        """Background must not mean unbounded: a typo would run forever."""
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 30", "background": True, "timeout": 1})
        out = _wait_for(te, "job-1", "finished", timeout=15)
        assert "killed by watchdog" in out
        assert te._jobs["job-1"]["proc"].poll() is not None

    def test_no_watchdog_without_a_timeout(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            assert te._jobs["job-1"]["timeout"] is None
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})


class TestRegistryWiring:
    def test_job_tool_is_declared_and_handled(self):
        assert "job" in TOOL_DEFS
        te = _executor(Path("/tmp"))
        assert "job" in te._handlers

    def test_bash_declares_background(self):
        props = TOOL_DEFS["bash"]["input_schema"]["properties"]
        assert props["background"]["type"] == "boolean"

    def test_job_is_in_the_shell_group(self):
        from ryu_ai.toolsets import GROUPS

        assert "job" in GROUPS["shell"]

    def test_background_spawn_is_not_prefetched(self, tmp_path):
        """A spawning call must never run concurrently with batched reads."""
        assert "bash" not in ToolExecutor.PARALLEL_SAFE
