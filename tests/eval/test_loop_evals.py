"""ryu-eval: end-to-end tool-loop regression scenarios.

Each scenario drives the REAL ``Ryu.send_user_message`` loop with a scripted
FakeBackend and asserts on the resulting message structure and side effects.
These are the guardrail for self-modification: if an edit to core.py,
tools.py, or agents.py breaks the send -> tool_use -> tool_result -> send
cycle, at least one of these must fail.

Constraints: hermetic (no network, no home-dir writes), deterministic, and
the whole module must run in well under 5 seconds.
"""

from __future__ import annotations

from pathlib import Path

from .conftest import (
    assert_protocol_valid,
    assistant_turn,
    end_turn,
    tool_results_of,
    tool_use,
)


# ── scenario 1: bash exec + output capture ────────────────────────────────

def test_eval_bash_roundtrip(eval_ryu):
    ryu = eval_ryu([
        assistant_turn(tool_use("bash", "b1", command="echo ryu-eval-marker")),
        end_turn("the command printed ryu-eval-marker"),
    ])
    ryu.send_user_message("run it")

    assert len(ryu.api.calls) == 2, "expected initial send + post-tool-result send"
    results = tool_results_of(ryu)
    assert "b1" in results, "bash tool_use never received a tool_result"
    assert "ryu-eval-marker" in results["b1"], (
        f"bash output not captured in tool_result: {results['b1']!r}"
    )
    assert_protocol_valid(ryu)


def test_eval_bash_error_does_not_wedge_loop(eval_ryu):
    """A failing command must produce a result and the loop must continue."""
    ryu = eval_ryu([
        assistant_turn(tool_use("bash", "b1", command="false")),
        end_turn("noted the failure"),
    ])
    ryu.send_user_message("run a failing command")

    assert len(ryu.api.calls) == 2
    results = tool_results_of(ryu)
    assert "b1" in results
    assert_protocol_valid(ryu)
    # Final assistant message must be the scripted end_turn — loop terminated.
    assert ryu.messages[-1]["role"] == "assistant"


# ── scenario 2: multi_file_read of a known file ───────────────────────────

def test_eval_multi_file_read(eval_ryu):
    target = Path("known_file.txt")
    target.write_text("alpha\nbeta\ngamma\n")
    ryu = eval_ryu([
        assistant_turn(
            tool_use("multi_file_read", "r1", files=[{"path": str(target)}]),
        ),
        end_turn("read it"),
    ])
    ryu.send_user_message("read the file")

    results = tool_results_of(ryu)
    assert "r1" in results
    body = results["r1"]
    for line in ("alpha", "beta", "gamma"):
        assert line in body, f"file content {line!r} missing from read result"
    assert_protocol_valid(ryu)


# ── scenario 3: task_create / task_list / task_complete round-trip ────────

def test_eval_task_lifecycle(eval_ryu):
    ryu = eval_ryu([
        assistant_turn(
            tool_use(
                "task_create", "t1",
                task_id="auto", title="Eval task",
                description="created by ryu-eval", atomic=True,
            ),
        ),
        assistant_turn(tool_use("task_list", "t2")),
        assistant_turn(tool_use("task_complete", "t3", task_id="1", result="done")),
        end_turn("task lifecycle complete"),
    ])
    ryu.send_user_message("exercise the task tools")

    results = tool_results_of(ryu)
    # create
    assert "t1" in results and "Task created" in results["t1"], results.get("t1")
    task_file = Path(".ryu/tasks/1.yml")
    if not task_file.exists():  # tolerate .yaml extension
        candidates = list(Path(".ryu/tasks").glob("1.*"))
        assert candidates, "task_create produced no task file on disk"
        task_file = candidates[0]
    # list — the new task must be visible
    assert "t2" in results and "Eval task" in results["t2"], results.get("t2")
    # complete — file must record completion
    assert "t3" in results and "Error" not in results["t3"], results.get("t3")
    assert "complete" in task_file.read_text().lower()
    assert_protocol_valid(ryu)


# ── scenario 4: memory set / get / search ─────────────────────────────────

def test_eval_memory_roundtrip(eval_ryu):
    ryu = eval_ryu([
        assistant_turn(
            tool_use(
                "memory", "m1", action="set", key="eval_probe",
                value="the capital of eval-land is regression",
                kind="fact", tags=["eval"],
            ),
        ),
        assistant_turn(tool_use("memory", "m2", action="get", key="eval_probe")),
        assistant_turn(tool_use("memory", "m3", action="search", value="eval-land capital")),
        end_turn("memory verified"),
    ])
    ryu.send_user_message("exercise memory")

    results = tool_results_of(ryu)
    assert "m1" in results and "Error" not in results["m1"], results.get("m1")
    assert "regression" in results.get("m2", ""), (
        f"memory get did not return stored value: {results.get('m2')!r}"
    )
    assert "eval_probe" in results.get("m3", ""), (
        f"memory search did not find the entry: {results.get('m3')!r}"
    )
    # Persistence: the store must have written to disk in the tmp .ryu dir.
    assert (ryu.config.data_root / "memory.json").exists()
    assert_protocol_valid(ryu)


# ── scenario 5: agent_create + agent_dispatch on a trivial task ───────────

def test_eval_subagent_dispatch(eval_ryu):
    # Response order: leader turn 1 (create), leader turn 2 (dispatch),
    # then the SUBAGENT loop consumes the next response (its end_turn),
    # then the leader gets its final end_turn.  Single dispatch runs on the
    # sequential path, so ordering is deterministic.
    ryu = eval_ryu([
        assistant_turn(
            tool_use(
                "agent_create", "a1", name="eval-worker",
                system_prompt="You are a trivial eval worker. Reply and stop.",
            ),
        ),
        assistant_turn(
            tool_use(
                "agent_dispatch", "a2",
                dispatches=[{"agent_id": "a1", "task": "say the magic word"}],
            ),
        ),
        end_turn("subagent-final-report: xyzzy"),  # consumed by the subagent loop
        end_turn("dispatch reviewed"),             # leader's final turn
    ])
    ryu.send_user_message("delegate trivially")

    results = tool_results_of(ryu)
    assert "a1" in results and "a1" in results["a1"], (
        f"agent_create did not return an agent id: {results.get('a1')!r}"
    )
    assert "a2" in results, "agent_dispatch never returned to the leader"
    assert "xyzzy" in results["a2"], (
        f"subagent report not aggregated into dispatch result: {results['a2']!r}"
    )
    assert "done" in results["a2"], "dispatch summary missing agent status"
    # 4 backend calls total: leader x3 + subagent x1
    assert len(ryu.api.calls) == 4
    assert_protocol_valid(ryu)


# ── scenario 6: unknown tool -> graceful error, loop survives ─────────────

def test_eval_unknown_tool_graceful(eval_ryu):
    ryu = eval_ryu([
        assistant_turn(tool_use("bash_exec_typo", "x1", command="echo hi")),
        end_turn("recovered"),
    ])
    ryu.send_user_message("call a nonexistent tool")

    results = tool_results_of(ryu)
    assert "x1" in results
    assert "Unknown tool" in results["x1"]
    assert len(ryu.api.calls) == 2, "loop must continue after an unknown tool"
    assert_protocol_valid(ryu)
