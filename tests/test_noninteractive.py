"""Non-interactive contract: step caps, exit codes, TurnResult, sticky cwd.

These cover H4 (scriptable UNIX citizen), task 18 (step cap + exit-code
contract) and task 16 (persistent shell cwd). They drive the REAL
``send_user_message`` loop with a faked backend, so a self-edit that breaks
the cap or the exit-code mapping fails here rather than in a benchmark run
three hours later.
"""

from __future__ import annotations

from typing import Any

import pytest

from ryu_ai.core import EXIT_CODES, NONINTERACTIVE_DEFAULT_MODELS, Ryu, StopReason, TurnResult

from .eval.conftest import assistant_turn, make_eval_ryu, tool_use


@pytest.fixture
def eval_ryu(base_config, monkeypatch, chdir_tmp):
    """Local copy of tests/eval's factory (that conftest is scoped to eval/)."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    base_config.data_root = chdir_tmp / ".ryu"

    def factory(responses: list[dict[str, Any]]) -> Ryu:
        return make_eval_ryu(base_config, responses)

    factory.tmp_path = chdir_tmp
    return factory


def _bash(cmd: str, tid: str = "t1") -> dict:
    return assistant_turn(tool_use("bash", tid, command=cmd))


def _text(msg: str) -> dict:
    return {"content": [{"type": "text", "text": msg}], "stop_reason": "end_turn"}


def test_clean_finish_exits_zero(eval_ryu):
    ryu = eval_ryu([_text("done")])
    res = ryu.send_user_message("hi", quiet=True)
    assert res.stop_reason is StopReason.END_TURN
    assert res.exit_code == 0
    assert res.ok and not res.truncated
    assert res.text == "done"
    assert res.turns == 1


def test_every_stop_reason_has_an_exit_code():
    """A new StopReason without a code would silently map to 1."""
    for reason in StopReason:
        assert reason in EXIT_CODES, f"{reason} missing from EXIT_CODES"


def test_success_reasons_are_zero_and_failures_are_not():
    assert EXIT_CODES[StopReason.END_TURN] == 0
    assert EXIT_CODES[StopReason.FINISH] == 0
    assert EXIT_CODES[StopReason.MAX_TURNS] != 0
    assert EXIT_CODES[StopReason.MAX_TOOL_CALLS] != 0
    assert EXIT_CODES[StopReason.API_ERROR] != 0
    assert EXIT_CODES[StopReason.INTERRUPTED] == 130


def test_turn_result_json_envelope_is_serialisable():
    import json

    d = TurnResult(stop_reason=StopReason.MAX_TURNS, turns=3, tool_calls=7).to_dict()
    json.loads(json.dumps(d))
    assert d["stop_reason"] == "max_turns"
    assert d["exit_code"] == 3
    assert d["truncated"] is True
    assert d["ok"] is False


def test_max_turns_stops_loop_and_reports_truncation(eval_ryu):
    ryu = eval_ryu([_bash("echo 1", "a"), _bash("echo 2", "b"), _bash("echo 3", "c"), _text("never reached")])
    res = ryu.send_user_message("go", max_turns=2, quiet=True)
    assert res.stop_reason is StopReason.MAX_TURNS
    assert res.truncated and res.exit_code == 3
    assert res.turns == 2


def test_max_tool_calls_caps_side_effects(eval_ryu):
    ryu = eval_ryu([_bash("echo 1", "a"), _bash("echo 2", "b"), _bash("echo 3", "c"), _text("done")])
    res = ryu.send_user_message("go", max_tool_calls=1, quiet=True)
    assert res.stop_reason is StopReason.MAX_TOOL_CALLS
    assert res.exit_code == 3
    assert res.tool_calls <= 1


def test_no_cap_by_default_preserves_historical_behaviour(eval_ryu):
    ryu = eval_ryu([_bash("echo 1", "a"), _text("finished")])
    res = ryu.send_user_message("go", quiet=True)
    assert res.stop_reason is StopReason.END_TURN
    assert res.tool_calls == 1


def test_message_list_stays_protocol_valid_after_cap(eval_ryu):
    """A capped run must leave a resumable, tool_use<->tool_result-paired list."""
    ryu = eval_ryu([_bash("echo 1", "a"), _bash("echo 2", "b"), _text("x")])
    ryu.send_user_message("go", max_turns=1, quiet=True)
    ids = set()
    for m in ryu.messages:
        for blk in m.get("content", []):
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                ids.add(blk["id"])
            elif isinstance(blk, dict) and blk.get("type") == "tool_result":
                ids.discard(blk["tool_use_id"])
    assert not ids, f"orphaned tool_use ids after cap: {ids}"


def test_quiet_suppresses_output(eval_ryu, capsys):
    ryu = eval_ryu([_text("hello")])
    ryu.send_user_message("hi", quiet=True)
    assert capsys.readouterr().out == ""


def test_non_quiet_still_prints(eval_ryu, capsys):
    ryu = eval_ryu([_text("hello")])
    ryu.send_user_message("hi")
    assert "hello" in capsys.readouterr().out


def test_claude_code_noninteractive_defaults_to_opus():
    assert NONINTERACTIVE_DEFAULT_MODELS["claude-code"] == "claude-opus-5"


def test_noninteractive_default_is_a_real_claude_code_alias():
    """Guard against the default drifting to a model the backend cannot serve."""
    from ryu_ai.config import MODEL_ALIASES

    aliases = MODEL_ALIASES["claude-code"]
    assert NONINTERACTIVE_DEFAULT_MODELS["claude-code"] in aliases.values()


def test_bare_cd_sets_persistent_cwd(eval_ryu, tmp_path):
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    sub = tmp_path / "sub"
    sub.mkdir()
    out = te._exec_bash({"command": f"cd {sub}"})
    assert "cwd is now" in out
    assert te._shell_cwd == str(sub.resolve())
    assert str(sub.resolve()) in te._exec_bash({"command": "pwd"})


def test_cd_prefix_persists_for_next_call(eval_ryu, tmp_path):
    """`cd X && cmd` is the dominant real pattern (1,170 of 2,314 calls)."""
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    sub = tmp_path / "work"
    sub.mkdir()
    te._exec_bash({"command": f"cd {sub} && echo hi"})
    assert te._shell_cwd == str(sub.resolve())
    assert str(sub.resolve()) in te._exec_bash({"command": "pwd"})


def test_cwd_change_is_reported_back_to_the_model(eval_ryu, tmp_path):
    """The sticky cwd was invisible state: it persisted correctly but was never
    echoed, so the agent could not confirm it and re-asserted `cd` defensively
    (96 of 121 cd-prefixed calls in the latest window were redundant)."""
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    sub = tmp_path / "reported"
    sub.mkdir()
    out = te._exec_bash({"command": f"cd {sub} && echo hi"})
    assert f"[cwd: {sub.resolve()}]" in out
    assert "hi" in out


def test_cwd_is_not_reported_when_unchanged(eval_ryu, tmp_path):
    """Only announce movement — a banner on every call is noise the model
    learns to ignore, which would defeat the point."""
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    sub = tmp_path / "quiet"
    sub.mkdir()
    te._exec_bash({"command": f"cd {sub} && echo one"})
    out = te._exec_bash({"command": "echo two"})
    assert "[cwd:" not in out
    assert out.strip() == "two"


def test_explicit_cwd_becomes_sticky(eval_ryu, tmp_path):
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    sub = tmp_path / "explicit"
    sub.mkdir()
    te._exec_bash({"command": "pwd", "cwd": str(sub)})
    assert te._shell_cwd == str(sub)


def test_subagent_cd_does_not_move_leader_or_peer_cwd(eval_ryu, tmp_path):
    """Dispatched subagents share one executor; a worker's `cd` used to move
    the leader's (and every peer's) next bare command."""
    import threading

    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    lead_dir = tmp_path / "lead"
    worker_dir = tmp_path / "worker"
    lead_dir.mkdir()
    worker_dir.mkdir()
    te._exec_bash({"command": f"cd {lead_dir}"})
    seen: dict[str, str | None] = {}

    def worker(agent_id: str) -> None:
        te.set_job_owner(agent_id)
        seen[f"{agent_id}-before"] = te._shell_cwd
        te._exec_bash({"command": f"cd {worker_dir}"})
        seen[agent_id] = te._exec_bash({"command": "pwd"}).strip()

    t = threading.Thread(target=worker, args=("a1",))
    t.start()
    t.join()
    assert seen["a1-before"] is None
    assert seen["a1"].endswith(str(worker_dir.resolve()))
    assert te._shell_cwd == str(lead_dir.resolve())
    assert te._exec_bash({"command": "pwd"}).strip() == str(lead_dir.resolve())


def test_first_cds_from_two_agents_both_survive(eval_ryu, tmp_path):
    """Lazy `if None: = {}` let two agents' first `cd` each build a dict;
    the later assignment dropped the earlier agent's entry."""
    import threading

    from ryu_ai.tools import ToolExecutor

    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    barrier = threading.Barrier(2, timeout=0.5)
    gate = {"armed": True}

    class Racy(ToolExecutor):
        @property
        def _shell_cwds(self):
            value = self.__dict__.get("_racy")
            if value is None and gate["armed"]:
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    pass
            return value

        @_shell_cwds.setter
        def _shell_cwds(self, value):
            gate["armed"] = False
            self.__dict__["_racy"] = value

    te.__class__ = Racy
    dirs = {aid: tmp_path / aid for aid in ("a1", "a2")}

    def worker(agent_id: str) -> None:
        te.set_job_owner(agent_id)
        dirs[agent_id].mkdir()
        te._exec_bash({"command": f"cd {dirs[agent_id]}"})

    threads = [threading.Thread(target=worker, args=(aid,)) for aid in dirs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert set(te.__dict__["_racy"]) == {"a1", "a2"}


def test_worker_forget_keeps_leader_cwd(eval_ryu, tmp_path):
    import threading

    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    lead_dir = tmp_path / "lead"
    worker_dir = tmp_path / "worker"
    lead_dir.mkdir()
    worker_dir.mkdir()
    te._exec_bash({"command": f"cd {lead_dir}"})
    seen: dict[str, str] = {}

    def worker() -> None:
        te.set_job_owner("a1")
        te._exec_bash({"command": f"cd {worker_dir}"})
        te.forget_sticky_cwd()
        seen["pwd"] = te._exec_bash({"command": "pwd"}).strip()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen["pwd"] == str(te.project_root)
    assert te._shell_cwd == str(lead_dir.resolve())


def test_cd_to_missing_dir_errors_and_does_not_change_cwd(eval_ryu, tmp_path):
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    before = te._shell_cwd
    out = te._exec_bash({"command": "cd /nonexistent_ryu_dir_xyz"})
    assert out.startswith("Error")
    assert te._shell_cwd == before


def test_bad_explicit_cwd_errors(eval_ryu):
    ryu = eval_ryu([_text("x")])
    out = ryu.tool_executor._exec_bash({"command": "pwd", "cwd": "/nope_xyz_123"})
    assert out.startswith("Error")


def test_stale_sticky_cwd_falls_back(eval_ryu, tmp_path):
    """A deleted sticky dir must not wedge every later bash call."""
    ryu = eval_ryu([_text("x")])
    te = ryu.tool_executor
    gone = tmp_path / "gone"
    gone.mkdir()
    te._exec_bash({"command": f"cd {gone}"})
    gone.rmdir()
    out = te._exec_bash({"command": "echo survived"})
    assert "survived" in out


def test_no_network_produces_unshare_net_wrapper(base_config):
    """SWE-bench forbids browsing to solutions; --no-network must enforce it.

    Asserts the EFFECT-bearing flag reaches the wrapper, not merely that a
    config field flipped — the recurring bug class in this codebase.
    """
    from ryu_ai.sandbox import SandboxPolicy

    base_config.sandbox_mode = "jail"
    base_config.sandbox_network = False
    policy = SandboxPolicy.from_config(base_config)
    cmd, _ = policy.wrap_bash("curl https://example.com", None)
    assert "--unshare-net" in cmd


def test_network_allowed_by_default(base_config):
    from ryu_ai.sandbox import SandboxPolicy

    base_config.sandbox_mode = "jail"
    base_config.sandbox_network = True
    policy = SandboxPolicy.from_config(base_config)
    cmd, _ = policy.wrap_bash("curl https://example.com", None)
    assert "--unshare-net" not in cmd


# ---------------------------------------------------------------------------
# Provider-side terminations (v-?): max_tokens / refusal / context_exceeded
# / pause_turn all used to decode to a clean ``end_turn`` at exit 0.
# ---------------------------------------------------------------------------


def _truncated(msg: str = "cut off mid-") -> dict:
    return {"content": [{"type": "text", "text": msg}], "stop_reason": "max_tokens"}


def test_max_tokens_is_reported_as_truncation_not_success(eval_ryu):
    """A reply cut off by the output cap must not claim the turn finished."""
    ryu = eval_ryu([_truncated()])
    res = ryu.send_user_message("hi", quiet=True)
    assert res.stop_reason is StopReason.MAX_TOKENS
    assert res.exit_code == 3
    assert res.truncated is True
    assert res.ok is False


def test_max_tokens_does_not_execute_a_half_formed_tool_call(eval_ryu):
    """The dangerous shape: truncation lands *after* a tool_use block.

    The decoded input of an unfinished tool call falls back to ``{}``/partial,
    so running it executes the tool with defaults. Nothing may run.
    """
    ryu = eval_ryu(
        [
            {
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "echo SHOULD_NOT_RUN"}},
                ],
                "stop_reason": "max_tokens",
            }
        ]
    )
    res = ryu.send_user_message("hi", quiet=True)
    assert res.stop_reason is StopReason.MAX_TOKENS
    assert res.tool_calls == 0
    # No dangling tool_use left behind for the next request.
    assert not any(
        b.get("type") == "tool_use" for m in ryu.messages for b in (m.get("content") or []) if isinstance(b, dict)
    )


def test_refusal_exits_nonzero(eval_ryu):
    ryu = eval_ryu([{"content": [{"type": "text", "text": ""}], "stop_reason": "refusal"}])
    res = ryu.send_user_message("hi", quiet=True)
    assert res.stop_reason is StopReason.REFUSAL
    assert res.exit_code == 4
    assert res.error


def test_context_window_exceeded_is_truncation(eval_ryu):
    ryu = eval_ryu([{"content": [{"type": "text", "text": "partial"}], "stop_reason": "context_exceeded"}])
    res = ryu.send_user_message("hi", quiet=True)
    assert res.stop_reason is StopReason.CONTEXT_EXCEEDED
    assert res.exit_code == 3
    assert res.truncated is True


def test_pause_turn_resumes_and_finishes(eval_ryu):
    """pause_turn is a continuation request: resend and let the model continue."""
    ryu = eval_ryu(
        [
            {"content": [{"type": "text", "text": "part one "}], "stop_reason": "pause_turn"},
            {"content": [{"type": "text", "text": "part two"}], "stop_reason": "end_turn"},
        ]
    )
    res = ryu.send_user_message("go", quiet=True)
    assert res.stop_reason is StopReason.END_TURN
    assert len(ryu.api.calls) == 2
    assert "part one" in res.text and "part two" in res.text


def test_pause_turn_resume_is_bounded(eval_ryu):
    """A server that pauses forever must not spin the agent forever."""
    from ryu_ai.core import _MAX_PAUSE_TURN_RESUMES

    ryu = eval_ryu([{"content": [{"type": "text", "text": "x"}], "stop_reason": "pause_turn"}] * 40)
    res = ryu.send_user_message("go", quiet=True)
    assert res.stop_reason is StopReason.MAX_TOKENS
    assert res.exit_code == 3
    assert len(ryu.api.calls) == _MAX_PAUSE_TURN_RESUMES + 1


def test_provider_truncation_counts_as_truncated_not_ok():
    assert TurnResult(stop_reason=StopReason.MAX_TOKENS).truncated
    assert TurnResult(stop_reason=StopReason.CONTEXT_EXCEEDED).truncated
    assert not TurnResult(stop_reason=StopReason.REFUSAL).truncated
    assert TurnResult(stop_reason=StopReason.REFUSAL).exit_code != 0

