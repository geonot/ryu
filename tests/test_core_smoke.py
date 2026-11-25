"""Smoke test: drive Ryu.send_user_message through a full tool loop.

We bypass ``Ryu.__init__`` (which loads ~/.ryu/config.yml and constructs a
live backend) and assemble a minimal instance backed by ``FakeBackend`` so
the test is hermetic and offline.  The goal is to prove the orchestration
loop — send -> tool_use -> tool_result -> send -> end_turn — works end to end
and produces a protocol-valid message list.
"""

from __future__ import annotations

from pathlib import Path

from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.sessions import SessionManager
from ryu_ai.tools import ToolExecutor

from .conftest import FakeBackend


def _make_ryu(base_config, responses) -> Ryu:
    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.allow_user_input = False
    ryu.api = FakeBackend(responses)
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = "SYSTEM"
    ryu._system_prompt_mtime = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    ryu._undo_history = {}
    ryu.system_mode = "code"
    ryu.tool_executor = ToolExecutor(ryu)
    return ryu


def test_smoke_plain_text_turn(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _make_ryu(
        base_config,
        [{"content": [{"type": "text", "text": "hello world"}], "stop_reason": "end_turn"}],
    )
    ryu.send_user_message("hi")
    assert ryu.messages[0]["role"] == "user"
    assert ryu.messages[-1]["role"] == "assistant"
    assert len(ryu.api.calls) == 1


def test_smoke_tool_loop(base_config, monkeypatch, chdir_tmp):
    """Model emits a bash tool_use, we feed back the result, model ends turn."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "echo hi"}},
            ],
            "stop_reason": "tool_use",
        },
        {"content": [{"type": "text", "text": "the command printed hi"}], "stop_reason": "end_turn"},
    ]
    ryu = _make_ryu(base_config, responses)
    ryu.send_user_message("run echo hi")

    assert len(ryu.api.calls) == 2

    has_tool_use = any(
        b.get("type") == "tool_use" for m in ryu.messages if isinstance(m.get("content"), list) for b in m["content"]
    )
    has_tool_result = any(
        b.get("type") == "tool_result" and b.get("tool_use_id") == "t1"
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
    )
    assert has_tool_use and has_tool_result
    assert ryu.messages[-1]["role"] == "assistant"


def test_smoke_finish_preserves_context(base_config, monkeypatch, chdir_tmp):
    """__FINISH__ must PRESERVE the message history (regression for the CLI
    bug where send_user_message wiped self.messages, diverging from the TUI
    and from _exec_finish's documented 'context preserved' semantics)."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "f1", "name": "finish", "input": {"message": "all done"}},
            ],
            "stop_reason": "tool_use",
        },
    ]
    ryu = _make_ryu(base_config, responses)
    monkeypatch.setattr(ryu.tool_executor, "exec_tool", lambda tu: "__FINISH__:Finished v1\ncommit: abc")
    ryu.send_user_message("wrap up")
    assert ryu.messages != []
    assert any(
        b.get("type") == "tool_result" and b.get("tool_use_id") == "f1"
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
    )


def test_finish_no_orphaned_tool_use(base_config, monkeypatch, chdir_tmp):
    """Regression: after finish, messages must NOT contain an orphaned tool_use.

    The bug (fixed in tui.py): the TUI's FINISH handler returned immediately
    without appending a tool_result for the finish tool_use, leaving the
    assistant turn's tool_use block unpaired.  The next API call then received
    a 400 error: "tool_use ids were found without tool_result blocks".

    This test verifies the invariant via the CLI path (core.py) and via
    ContextManager._sanitize_tool_pairs, which is now also called by the TUI
    before every API send as a defensive backstop.
    """
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "f_orphan", "name": "finish", "input": {"message": "done"}},
            ],
            "stop_reason": "tool_use",
        },
    ]
    ryu = _make_ryu(base_config, responses)
    monkeypatch.setattr(ryu.tool_executor, "exec_tool", lambda tu: "__FINISH__:v206 done")
    ryu.send_user_message("wrap up")

    tool_use_ids = {
        b.get("id")
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_use"
    }
    tool_result_ids = {
        b.get("tool_use_id")
        for m in ryu.messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    }
    assert tool_use_ids == tool_result_ids, f"Orphaned tool_use ids: {tool_use_ids - tool_result_ids}"

    sanitized = ryu.context_mgr._sanitize_tool_pairs(ryu.messages)
    assert sanitized == ryu.messages, "sanitize changed messages — orphan was present"


def test_smoke_clear_context_signal(base_config, monkeypatch, chdir_tmp):
    """clear_context tool wipes the message list and breaks the loop."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "c1", "name": "clear_context", "input": {}},
            ],
            "stop_reason": "tool_use",
        },
    ]
    ryu = _make_ryu(base_config, responses)
    ryu.send_user_message("clear it")
    assert ryu.messages == []


# ---------------------------------------------------------------------------
# Background-job completions are DELIVERED, not polled for.
#
# The spawner promises "you do not need to poll", so the result has to arrive
# on its own. Two windows matter: a job that finished while the session was
# idle (delivered with the next prompt) and one that finishes mid-round
# (delivered with that round's tool results).
# ---------------------------------------------------------------------------


def _job_entry(text: str = "[BACKGROUND JOB COMPLETE] job-1 — exit 0, 3s elapsed") -> dict:
    return {
        "id": "job-1",
        "cmd": "pytest -q",
        "rc": 0,
        "elapsed": "3s",
        "log": "/tmp/job-1.log",
        "owner": None,
        "text": text + "\n  $ pytest -q\n--- last output ---\n12 passed",
    }


def test_pending_job_notice_rides_with_the_users_message(base_config, monkeypatch, chdir_tmp):
    """A result that finished while idle must arrive with the next prompt.

    A turn that only answers a question makes no tool calls, so the
    end-of-round drain never fires — without this the result would sit queued
    and unread forever.
    """
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _make_ryu(
        base_config,
        [{"content": [{"type": "text", "text": "yes"}], "stop_reason": "end_turn"}],
    )
    ryu.tool_executor._job_completions.append(_job_entry())

    ryu.send_user_message("did it pass?")

    opening = ryu.api.calls[0]["messages"][0]["content"]
    texts = [b.get("text", "") for b in opening if b.get("type") == "text"]
    assert any("did it pass?" in t for t in texts), "the user's prompt must still be there"
    assert any("BACKGROUND JOB COMPLETE" in t for t in texts), "the result must ride along"
    assert ryu.tool_executor.peek_job_completions() == [], "and must not be queued again"


def test_job_notice_joins_the_tool_results_of_a_running_round(base_config, monkeypatch, chdir_tmp):
    """A job finishing mid-round is handed over with that round's results."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    responses = [
        {
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "pytest -q"}},
            ],
            "stop_reason": "tool_use",
        },
        {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
    ]
    ryu = _make_ryu(base_config, responses)
    te = ryu.tool_executor

    def fake_exec(_tool_use):
        # The job finished while this round was executing.
        te._job_completions.append(_job_entry())
        return "tool ran"

    te.exec_tool = fake_exec
    ryu.send_user_message("run the suite")

    # Search the whole request: `messages_with_status` appends a volatile tail,
    # so the tool-results message is not necessarily last.
    sent = ryu.api.calls[1]["messages"]
    joined = "\n".join(
        b.get("text", "")
        for m in sent
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "text"
    )
    assert "BACKGROUND JOB COMPLETE" in joined, "the notice must be in the next request"
    # The tool result itself must still be intact and paired.
    results = [
        b
        for m in sent
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    ]
    assert results and results[0]["tool_use_id"] == "t1"


# --- session kickoff briefing ------------------------------------------------
#
# A new interactive session opens with an orient→review→plan block so the first
# turn refines the request, cleans the task list and states the plan instead of
# charging at the code. Interactive only: a headless run (bench, eval, -x) gets
# its prompt and nothing else, or every measurement is taken against a harness
# that injected a turn the caller never wrote.


def _kickoff_ryu(base_config, responses, *, allow_user_input=True):
    ryu = _make_ryu(base_config, responses)
    ryu.allow_user_input = allow_user_input
    base_config.session_kickoff = True
    base_config.session_kickoff_template = (Path(__file__).resolve().parent.parent / "ryu_ai" / "templates" / "session_kickoff.txt").read_text()
    return ryu


def _opening_texts(ryu):
    """The text blocks of the first (user) message that was actually sent."""
    first = ryu.api.calls[0]["messages"][0]
    return [b.get("text", "") for b in first["content"] if isinstance(b, dict)]


def test_kickoff_rides_on_the_first_turn(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _kickoff_ryu(base_config, [{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}])
    ryu.send_user_message("do the thing")
    texts = _opening_texts(ryu)
    assert texts[0] == "do the thing", "the user's own words must stay first"
    assert any("Session start" in t for t in texts[1:])


def test_kickoff_only_on_the_first_turn(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _kickoff_ryu(
        base_config,
        [
            {"content": [{"type": "text", "text": "one"}], "stop_reason": "end_turn"},
            {"content": [{"type": "text", "text": "two"}], "stop_reason": "end_turn"},
        ],
    )
    ryu.send_user_message("first")
    ryu.send_user_message("second")
    second = ryu.api.calls[1]["messages"][-2]["content"]  # last user turn before the reply
    joined = "\n".join(b.get("text", "") for b in second if isinstance(b, dict))
    assert "Session start" not in joined


def test_kickoff_absent_in_headless_runs(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _kickoff_ryu(
        base_config,
        [{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}],
        allow_user_input=False,
    )
    ryu.send_user_message("benchmark prompt")
    assert _opening_texts(ryu) == ["benchmark prompt"]


def test_kickoff_kill_switch(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _kickoff_ryu(base_config, [{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}])
    ryu.config.session_kickoff = False
    ryu.send_user_message("hi")
    assert _opening_texts(ryu) == ["hi"]


def test_kickoff_is_filtered_to_the_active_tool_set(base_config, monkeypatch, chdir_tmp):
    """A `min` set must not be told to call a tool it does not have."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = _kickoff_ryu(base_config, [{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}])
    ryu.config.tools = [{"name": "task_list"}, {"name": "bash"}]
    ryu.config.all_tools = [{"name": t} for t in ("task_list", "bash", "finish")]
    ryu.config.session_kickoff_template = "- use `task_list` to review\n- use `finish` to stop\nplain prose survives\n"
    ryu.send_user_message("hi")
    brief = [t for t in _opening_texts(ryu) if "plain prose" in t][0]
    assert "`task_list`" in brief, "an active tool's bullet must be kept"
    assert "`finish`" not in brief, "an absent tool's bullet must be dropped"
