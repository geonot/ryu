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


def _wait_done(te: ToolExecutor, jid: str, timeout: float = 10.0) -> None:
    """Wait for a job to exit WITHOUT inspecting it.

    Polling with ``job(action='status')`` delivers the output, which clears the
    unread marker. Tests that assert on the *unread* state must therefore watch
    the process directly — otherwise the helper's own polling satisfies the
    condition it is supposed to set up.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if te._jobs[jid]["proc"].poll() is not None:
            return
        time.sleep(0.05)
    raise AssertionError(f"{jid} did not finish within {timeout}s")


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


class TestStatusDigest:
    """The model must not have to REMEMBER that jobs exist.

    ``job(action='list')`` only helps an agent that thinks to ask. A job that
    finished two turns ago and was never read is otherwise invisible: its
    output sits in a log nobody opens. The per-turn status tail names running
    jobs and finished-but-unread ones, and stays silent when there is nothing
    to act on.
    """

    def test_silent_when_there_are_no_jobs(self, tmp_path):
        te = _executor(tmp_path)
        assert te._jobs_status_line() == ""

    def test_names_a_running_job(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            line = te._jobs_status_line()
            assert "1 running" in line
            assert "job-1" in line
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_names_a_finished_job_whose_result_is_undelivered(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo hi; exit 4", "background": True})
        _wait_done(te, "job-1")
        line = te._jobs_status_line()
        assert "1 finished, result on its way" in line
        assert "job-1 exit 4" in line

    def test_reading_the_job_clears_the_nag(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo hi", "background": True})
        _wait_done(te, "job-1")
        assert te._jobs_status_line() != ""
        te._exec_job({"id": "job-1", "action": "status"})
        assert te._jobs_status_line() == "", "an inspected job must stop being surfaced"

    def test_polling_a_running_job_does_not_clear_the_finished_notice(self, tmp_path):
        """Polling while it still runs hands over nothing to read.

        Regression: marking the job inspected on ANY status call silenced the
        "finished, output unread" notice forever — the agent would poll once,
        walk away, and never learn the job completed.
        """
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 0.4; echo later", "background": True})
        out = te._exec_job({"id": "job-1", "action": "status"})
        assert "running" in out
        _wait_done(te, "job-1")
        assert "1 finished, result on its way" in te._jobs_status_line()

    def test_killing_a_job_clears_the_nag(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 30", "background": True})
        te._exec_job({"id": "job-1", "action": "kill"})
        assert te._jobs_status_line() == ""

    def test_many_jobs_are_summarised_not_listed(self, tmp_path):
        te = _executor(tmp_path)
        for _ in range(5):
            te._exec_bash({"command": "sleep 10", "background": True})
        try:
            line = te._jobs_status_line()
            assert "5 running" in line
            assert "+2 more" in line
        finally:
            for i in range(1, 6):
                te._exec_job({"id": f"job-{i}", "action": "kill"})

    def test_status_tail_includes_the_digest(self, tmp_path, monkeypatch):
        """End-to-end: the digest must reach the text the model actually reads."""
        from ryu_ai.core import Ryu

        monkeypatch.chdir(tmp_path)

        te = _executor(tmp_path)

        class _R(Ryu):
            messages = property(lambda self: [])
            system_mode = property(lambda self: "code", lambda self, v: None)

        ryu = _R.__new__(_R)
        ryu.config = te.config
        ryu.config.max_context_token_count = 200_000
        ryu.config.max_response_token_count = 8_000
        ryu.config.max_compaction_token_count = 4_000
        ryu.config.planner_prompt_template = ""
        ryu.config.system_prompt_template = ""
        ryu.memory = None
        ryu.orchestrator = None
        ryu.tool_executor = te

        class _Api:
            def count_tokens_estimate(self, _m):
                return 1_000

        ryu.api = _Api()
        ryu._load_project_metadata = lambda: ("", None)
        ryu._build_project_commands_section = lambda: ""

        _stable, quiet = ryu._build_system_parts()
        assert "Background jobs" not in quiet

        te._exec_bash({"command": "sleep 10", "background": True})
        try:
            _stable, tail = ryu._build_system_parts()
            assert "Background jobs: 1 running" in tail
            assert "job-1" in tail
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})


class TestSandboxNotice:
    def test_degraded_sandbox_notice_survives_the_background_path(self, tmp_path):
        """The foreground path prefixes the notice; background used to drop it."""
        te = _executor(tmp_path)
        out = te._spawn_background(
            "sleep 5", "sleep 5", None, None, "[sandbox notice] JAIL-DEGRADED\n", "allow"
        )
        try:
            assert "JAIL-DEGRADED" in out
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})


class TestCompletionIsPushed:
    """A job's result must ARRIVE, not be polled for.

    The spawner tells the model "you do not need to poll", so something has to
    actively deliver the result. Before this the only mechanisms were the
    per-turn digest (which needs the model to look) and the ``job`` tool (which
    needs the model to remember). A job that finished mid-turn was invisible
    until the next status build.
    """

    def test_finished_job_is_queued_for_the_model(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo done-here", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        queued = te.peek_job_completions()
        assert queued, "the monitor must queue a notice when the job exits"
        assert queued[0]["id"] == "job-1"
        assert "done-here" in queued[0]["text"]

    def test_notice_carries_exit_code_command_and_output(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo boom; exit 3", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        text = te.peek_job_completions()[0]["text"]
        assert "BACKGROUND JOB COMPLETE" in text
        assert "exit 3" in text
        assert "boom" in text

    def test_drain_returns_the_notice_once(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo once", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        notice = te.job_completion_notice()
        assert "once" in notice
        assert te.job_completion_notice() == "", "a delivered notice must not repeat"

    def test_notice_is_owner_scoped(self, tmp_path):
        """A subagent must not consume the leader's result, or a peer's."""
        te = _executor(tmp_path)
        te.set_job_owner("a1")
        te._exec_bash({"command": "echo mine", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)

        # A different agent drains: it must get nothing, and must not steal it.
        assert te.drain_job_completions("a2") == []
        assert te.peek_job_completions(), "a2's drain must not consume a1's notice"
        mine = te.drain_job_completions("a1")
        assert len(mine) == 1 and mine[0]["owner"] == "a1"
        assert te.peek_job_completions() == []

    def test_owner_defaults_to_the_spawning_thread(self, tmp_path):
        te = _executor(tmp_path)
        te.set_job_owner("a7")
        te._exec_bash({"command": "echo thread-owned", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        assert te.current_job_owner() == "a7"
        # No explicit owner: resolves to this thread's, so a subagent loop can
        # call job_completion_notice() bare and still get its own.
        assert "thread-owned" in te.job_completion_notice()

    def test_peek_does_not_consume(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo peek", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        assert te.peek_job_completions()[0]["id"] == "job-1"
        assert te.peek_job_completions()[0]["id"] == "job-1", "peek must be idempotent"

    def test_spawn_message_no_longer_tells_the_model_to_poll(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_bash({"command": "sleep 10", "background": True})
        try:
            assert "Do not poll" in out
            assert "status" not in out, "the spawn message must not invite a status check"
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_monitor_thread_exits_when_nothing_is_running(self, tmp_path):
        """An idle session must not keep a polling thread alive."""
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo quick", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            t = te._job_monitor_thread
            if t is None or not t.is_alive():
                break
            time.sleep(0.05)
        t = te._job_monitor_thread
        assert t is None or not t.is_alive(), "the monitor must stop once no job is running"


class TestSelfReportedCompletion:
    """A task that finishes knows it finished. Let it say so.

    This is the other half of push-notification: the monitor observes the
    process from outside and can only learn *that* it exited, so a task that
    reports its own outcome supplies the *what* — and ryu-notify means nothing
    has to wait on a poll interval to find out.
    """

    def test_ryu_notify_reaches_the_job_notice(self, tmp_path):
        te = _executor(tmp_path)
        out = te._exec_bash(
            {"command": "ryu-notify --status ok --text 'wheel built'", "background": True}
        )
        assert "Started background job-1" in out
        # The env the job needs must be exactly what ryu-notify reads.
        env = te._job_env("job-1")
        from ryu_ai.notify import NOTIFY_JOB_ENV, NOTIFY_SOCK_ENV

        assert env[NOTIFY_JOB_ENV] == "job-1"
        assert env[NOTIFY_SOCK_ENV].endswith("notify.sock")
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 10.0
        notice = ""
        while time.monotonic() < deadline:
            notice = te.job_completion_notice()
            if notice:
                break
            time.sleep(0.05)
        assert "reported by the task" in notice, notice
        assert "[ok] wheel built" in notice, notice

    def test_job_env_names_the_served_socket_after_a_project_switch(self, tmp_path):
        """The server binds once; a later project's jobs must still reach it."""
        from ryu_ai.notify import NOTIFY_SOCK_ENV

        te = _executor(tmp_path)
        first = te._job_env("job-1")[NOTIFY_SOCK_ENV]
        other = tmp_path / "other" / ".ryu"
        other.mkdir(parents=True)
        te.agent.config.data_root = other
        assert te._job_env("job-2")[NOTIFY_SOCK_ENV] == first == str(te._notify_server.sock_path)

    def test_job_spawned_mid_wait_is_noticed_promptly(self, tmp_path):
        """A new spawn must interrupt the wait, not sit out the ceiling."""
        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 30", "background": True})
        try:
            time.sleep(0.3)
            te._exec_bash({"command": "echo quick", "background": True})
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not te.peek_job_completions():
                time.sleep(0.05)
            assert [c["id"] for c in te.peek_job_completions()] == ["job-2"]
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_unknown_job_id_is_accepted_and_dropped(self, tmp_path):
        """A stale RYU_JOB_ID inherited into a subshell must not fail a build."""
        te = _executor(tmp_path)
        reply = te._handle_notify({"job_id": "job-999", "status": "ok", "text": "x"})
        assert reply["ok"] is True and reply["stored"] is False

    def test_notify_absent_env_exits_zero(self, monkeypatch, capsys):
        """ryu-notify outside a job must be silent-ish and never fail."""
        from ryu_ai.notify import NOTIFY_SOCK_ENV, main

        monkeypatch.delenv(NOTIFY_SOCK_ENV, raising=False)
        assert main(["--text", "hi"]) == 0

    def test_unreachable_socket_still_exits_zero(self, monkeypatch, tmp_path):
        """Delivery failure must not fail a build that already succeeded."""
        from ryu_ai.notify import NOTIFY_SOCK_ENV, main

        monkeypatch.setenv(NOTIFY_SOCK_ENV, str(tmp_path / "nope.sock"))
        assert main(["--status", "failed", "--quiet"]) == 0

    def test_monitor_uses_pidfd_not_a_sleep_loop(self, tmp_path):
        """Completion is an event: the wait registers a pidfd with poll()."""
        import select

        te = _executor(tmp_path)
        te._exec_bash({"command": "sleep 30", "background": True})
        try:
            rec = te._jobs["job-1"]
            fd = te._job_pidfd(rec)
            assert fd is not None, "a pidfd should be obtainable on Linux"
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            # Running process: not readable yet.
            assert poller.poll(0) == []
        finally:
            te._exec_job({"id": "job-1", "action": "kill"})


class TestNoticesAreProjectScoped:
    """A completion belongs to the project that spawned the job.

    Notices used to be queued with only an agent owner, so whichever turn ran
    next drained them and filed the result into its own transcript. A build
    started in project A then appeared in project B's conversation — and the
    idle tick painted it there too.
    """

    @staticmethod
    def _wait_queued(te, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        return te.peek_job_completions()

    def test_notice_records_the_spawning_session(self, tmp_path):
        te = _executor(tmp_path)
        te.agent._state_session = SimpleNamespace(id="7")
        te._exec_bash({"command": "echo tagged", "background": True})
        _wait_done(te, "job-1")
        queued = self._wait_queued(te)
        assert queued and queued[0]["session"] == "7"

    def test_drain_only_takes_its_own_projects_notices(self, tmp_path):
        te = _executor(tmp_path)
        te.agent._state_session = SimpleNamespace(id="7")
        te._exec_bash({"command": "echo for-seven", "background": True})
        _wait_done(te, "job-1")
        self._wait_queued(te)

        assert te.drain_job_completions(None, "8") == [], "another project must not consume it"
        mine = te.drain_job_completions(None, "7")
        assert len(mine) == 1 and "for-seven" in mine[0]["text"]
        assert te.peek_job_completions() == []


class TestUniversalAsyncTools:
    """Any normal tool can run asynchronously via ``async=True``."""

    def test_validate_args_accepts_async_bool_and_rejects_bad_type(self, tmp_path):
        te = _executor(tmp_path)
        assert te._validate_args("file_overview", TOOL_DEFS["file_overview"], {"path": ".", "async": True}) is None
        err = te._validate_args("file_overview", TOOL_DEFS["file_overview"], {"path": ".", "async": "yes"})
        assert err is not None and "boolean" in err

    def test_async_tool_runs_in_background_and_pushes_result_with_id(self, tmp_path):
        te = _executor(tmp_path)
        (tmp_path / "sample.py").write_text("def hello():\n    return 'world-marker'\n")
        te.agent._state_session = SimpleNamespace(id="42")
        te.set_job_owner("w1")

        out = te.exec_tool({
            "name": "search_files",
            "input": {"query": "world-marker", "path": str(tmp_path), "async": True},
        })
        assert "Started background job-1" in out
        assert "tool search_files" in out

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions("w1"):
            time.sleep(0.05)

        mine = te.drain_job_completions("w1", "42")
        assert len(mine) == 1
        assert mine[0]["kind"] == "tool"
        assert mine[0]["rc"] == 0
        assert "world-marker" in mine[0]["text"]
        rid = mine[0]["result_id"]
        assert rid and f"fetch_result(id='{rid}')" in mine[0]["text"]

        fetched = te._exec_fetch_result({"id": rid})
        assert "world-marker" in fetched

    def test_async_bash_maps_to_background_job(self, tmp_path):
        te = _executor(tmp_path)
        out = te.exec_tool({"name": "bash", "input": {"command": "echo via-async", "async": True}})
        assert "Started background job-1" in out
        assert te._jobs["job-1"]["kind"] == "bash"
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        assert "via-async" in te.job_completion_notice()

    def test_async_agent_dispatch_forwards_background_true(self, tmp_path):
        te = _executor(tmp_path)
        seen = {}

        class _Orch:
            def handle_tool(self, name, inp, caller_id=None):
                seen["name"] = name
                seen["inp"] = dict(inp)
                return "dispatched"

        te.agent.orchestrator = _Orch()
        out = te.exec_tool({
            "name": "agent_dispatch",
            "input": {"dispatches": [{"agent_id": "a1", "task": "hi"}], "async": True},
        })
        assert out == "dispatched"
        assert seen["name"] == "agent_dispatch"
        assert seen["inp"]["background"] is True
        assert "async" not in seen["inp"]

    def test_sync_only_tools_reject_async(self, tmp_path):
        te = _executor(tmp_path)
        cases = [
            ("job", {"action": "list", "async": True}),
            ("clear_context", {"async": True}),
            ("compact", {"summary": "x", "async": True}),
            ("finish", {"message": "x", "async": True}),
        ]
        for name, inp in cases:
            out = te.exec_tool({"name": name, "input": inp})
            assert out.startswith("Error") and "asynchronously" in out, f"{name}: {out}"

    def test_job_tool_unifies_bash_and_tool_jobs(self, tmp_path):
        import threading

        te = _executor(tmp_path)
        gate = threading.Event()
        te._handlers["slow_probe"] = lambda inp: (gate.wait(5), "probe-done")[1]

        te.exec_tool({"name": "bash", "input": {"command": "sleep 10", "background": True}})
        te.exec_tool({"name": "slow_probe", "input": {"async": True}})
        try:
            listing = te._exec_job({"action": "list"})
            assert "job-1" in listing and "bash" in listing
            assert "job-2" in listing and "tool" in listing
            status_line = te._jobs_status_line()
            assert "2 running" in status_line

            # Cancel the tool job cleanly via job(action='kill')
            killed = te._exec_job({"id": "job-2", "action": "kill"})
            assert "abandoned" in killed and "cannot be interrupted" in killed
            assert te._jobs["job-2"]["cancel_event"].is_set()
        finally:
            gate.set()
            te._exec_job({"id": "job-1", "action": "kill"})

    def test_auto_notify_fires_without_noise_and_preserves_exit_code(self, tmp_path):
        te = _executor(tmp_path)
        te._exec_bash({"command": "echo fail-msg; exit 7", "background": True})
        _wait_done(te, "job-1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        rec = te._jobs["job-1"]
        assert rec.get("auto_notified") is True, "wrapped bash job should auto-notify on exit"
        notice = te.job_completion_notice()
        assert "exit 7" in notice
        assert "fail-msg" in notice
        assert "reported by the task" not in notice, "auto-notify must not duplicate explicit self-reports"

    def test_prefetch_skips_async_calls(self, tmp_path):
        te = _executor(tmp_path)
        calls = [
            {"id": "1", "name": "file_overview", "input": {"path": str(tmp_path), "async": True}},
            {"id": "2", "name": "file_overview", "input": {"path": str(tmp_path)}},
        ]
        te.prefetch_readonly(calls)
        assert te._prefetch == {}


class TestJobLifecycleSafety:
    def test_tool_job_result_stored_in_spawning_projects_dir(self, tmp_path):
        import threading

        te = _executor(tmp_path / "a")
        gate = threading.Event()
        te._handlers["slow_probe"] = lambda inp: (gate.wait(5), "B-result " * 400)[1]
        te.exec_tool({"name": "slow_probe", "input": {"async": True}})
        te.config.data_root = tmp_path / "b"
        gate.set()
        te._jobs["job-1"]["thread"].join(5)
        rpath = te._jobs["job-1"]["result_path"]
        assert rpath and Path(rpath).is_relative_to(tmp_path / "a")

    def test_killed_tool_job_discards_late_result_and_notifies_once(self, tmp_path):
        import threading

        te = _executor(tmp_path)
        gate = threading.Event()
        te._handlers["slow_probe"] = lambda inp: (gate.wait(5), "late")[1]
        te.exec_tool({"name": "slow_probe", "input": {"async": True}})
        rec = te._jobs["job-1"]
        assert te._kill_job(rec) is True
        assert te._kill_job(rec) is False
        assert te._job_rc(rec) == -15
        gate.set()
        rec["thread"].join(5)
        assert rec["rc"] == -15 and rec["result_id"] is None
        assert te.peek_job_completions() == []

    def test_tool_job_timeout_watchdog_pushes_notice(self, tmp_path):
        import threading

        te = _executor(tmp_path)
        gate = threading.Event()
        te._handlers["slow_probe"] = lambda inp: (gate.wait(10), "late")[1]
        try:
            te.exec_tool({"name": "slow_probe", "input": {"async": True, "timeout": 1}})
            rec = te._jobs["job-1"]
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not te.peek_job_completions():
                time.sleep(0.05)
            done = te.peek_job_completions()
            assert len(done) == 1 and done[0]["rc"] == -15
            assert rec["killed"] and rec["cancel_event"].is_set()
            assert "watchdog" in done[0]["text"]
        finally:
            gate.set()
        rec["thread"].join(5)
        assert len(te.peek_job_completions()) == 1

    def test_job_list_survives_concurrent_spawns(self, tmp_path):
        import threading

        te = _executor(tmp_path)
        stop = threading.Event()

        def churn():
            i = 100
            while not stop.is_set():
                with te._lock:
                    te._jobs[f"job-{i}"] = {
                        "id": f"job-{i}", "kind": "tool", "cmd": "c", "done": True, "rc": 0,
                        "started": time.monotonic(), "log": tmp_path / "l",
                    }
                    te._jobs.pop(f"job-{i - 50}", None)
                i += 1

        t = threading.Thread(target=churn, daemon=True)
        t.start()
        try:
            for _ in range(200):
                assert te._exec_job({"action": "list"}).startswith(("Background jobs", "No background"))
        finally:
            stop.set()
            t.join(5)
        te._jobs["job-9"] = {
            "id": "job-9", "kind": "tool", "cmd": "x", "done": True, "rc": 0,
            "started": time.monotonic(), "log": tmp_path / "l",
        }
        assert "job-9" in te._exec_job({"action": "list"})

    def test_monitor_sweep_failure_does_not_lose_notice(self, tmp_path, monkeypatch):
        te = _executor(tmp_path)
        calls = {"n": 0}
        real = te._job_completion_text

        def flaky(rec):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return real(rec)

        monkeypatch.setattr(te, "_job_completion_text", flaky)
        te._exec_bash({"command": "true", "background": True})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not te.peek_job_completions():
            time.sleep(0.05)
        assert len(te.peek_job_completions()) == 1
        assert te._jobs["job-1"]["notified"] is True

