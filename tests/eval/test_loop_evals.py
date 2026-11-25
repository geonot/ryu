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

import pytest

from ryu_ai.core import Ryu

from ..conftest import FakeBackend
from .conftest import (
    StoreStub,
    WaterfallStub,
    assert_protocol_valid,
    assistant_turn,
    end_turn,
    history_signature,
    tool_results_of,
    tool_use,
)


def test_eval_bash_roundtrip(eval_ryu):
    ryu = eval_ryu(
        [
            assistant_turn(tool_use("bash", "b1", command="echo ryu-eval-marker")),
            end_turn("the command printed ryu-eval-marker"),
        ]
    )
    ryu.send_user_message("run it")

    assert len(ryu.api.calls) == 2, "expected initial send + post-tool-result send"
    results = tool_results_of(ryu)
    assert "b1" in results, "bash tool_use never received a tool_result"
    assert "ryu-eval-marker" in results["b1"], f"bash output not captured in tool_result: {results['b1']!r}"
    assert_protocol_valid(ryu)


def test_eval_bash_error_does_not_wedge_loop(eval_ryu):
    """A failing command must produce a result and the loop must continue."""
    ryu = eval_ryu(
        [
            assistant_turn(tool_use("bash", "b1", command="false")),
            end_turn("noted the failure"),
        ]
    )
    ryu.send_user_message("run a failing command")

    assert len(ryu.api.calls) == 2
    results = tool_results_of(ryu)
    assert "b1" in results
    assert_protocol_valid(ryu)
    assert ryu.messages[-1]["role"] == "assistant"


def test_eval_multi_file_read(eval_ryu):
    target = Path("known_file.txt")
    target.write_text("alpha\nbeta\ngamma\n")
    ryu = eval_ryu(
        [
            assistant_turn(
                tool_use("multi_file_read", "r1", files=[{"path": str(target)}]),
            ),
            end_turn("read it"),
        ]
    )
    ryu.send_user_message("read the file")

    results = tool_results_of(ryu)
    assert "r1" in results
    body = results["r1"]
    for line in ("alpha", "beta", "gamma"):
        assert line in body, f"file content {line!r} missing from read result"
    assert_protocol_valid(ryu)


def test_eval_task_lifecycle(eval_ryu):
    ryu = eval_ryu(
        [
            assistant_turn(
                tool_use(
                    "task_create",
                    "t1",
                    task_id="auto",
                    title="Eval task",
                    description="created by ryu-eval",
                    atomic=True,
                ),
            ),
            assistant_turn(tool_use("task_list", "t2")),
            assistant_turn(tool_use("task_complete", "t3", task_id="1", result="done")),
            end_turn("task lifecycle complete"),
        ]
    )
    ryu.send_user_message("exercise the task tools")

    results = tool_results_of(ryu)
    assert "t1" in results and "Task created" in results["t1"], results.get("t1")
    task_file = Path(".ryu/tasks/1.yml")
    if not task_file.exists():
        candidates = list(Path(".ryu/tasks").glob("1.*"))
        assert candidates, "task_create produced no task file on disk"
        task_file = candidates[0]
    assert "t2" in results and "Eval task" in results["t2"], results.get("t2")
    assert "t3" in results and "Error" not in results["t3"], results.get("t3")
    assert "complete" in task_file.read_text().lower()
    assert_protocol_valid(ryu)


def test_eval_memory_roundtrip(eval_ryu):
    ryu = eval_ryu(
        [
            assistant_turn(
                tool_use(
                    "memory",
                    "m1",
                    action="set",
                    key="eval_probe",
                    summary="eval-land capital fact",
                    data="the capital of eval-land is regression",
                    kind="fact",
                    tags=["eval"],
                ),
            ),
            assistant_turn(tool_use("memory_get", "m2", key="eval_probe")),
            assistant_turn(tool_use("memory_list", "m3", query="eval-land capital")),
            end_turn("memory verified"),
        ]
    )
    ryu.send_user_message("exercise memory")

    results = tool_results_of(ryu)
    assert "m1" in results and "Error" not in results["m1"], results.get("m1")
    assert "regression" in results.get("m2", ""), f"memory get did not return stored value: {results.get('m2')!r}"
    assert "eval_probe" in results.get("m3", ""), f"memory search did not find the entry: {results.get('m3')!r}"
    assert (ryu.config.data_root / "memory.json").exists()
    assert_protocol_valid(ryu)


def test_eval_subagent_dispatch(eval_ryu):
    ryu = eval_ryu(
        [
            assistant_turn(
                tool_use(
                    "agent_create",
                    "a1",
                    name="eval-worker",
                    system_prompt="You are a trivial eval worker. Reply and stop.",
                ),
            ),
            assistant_turn(
                tool_use(
                    "agent_dispatch",
                    "a2",
                    dispatches=[{"agent_id": "a1", "task": "say the magic word"}],
                ),
            ),
            end_turn("subagent-final-report: xyzzy"),
            end_turn("dispatch reviewed"),
        ]
    )
    ryu.send_user_message("delegate trivially")

    results = tool_results_of(ryu)
    assert "a1" in results and "a1" in results["a1"], f"agent_create did not return an agent id: {results.get('a1')!r}"
    assert "a2" in results, "agent_dispatch never returned to the leader"
    assert "xyzzy" in results["a2"], f"subagent report not aggregated into dispatch result: {results['a2']!r}"
    assert "done" in results["a2"], "dispatch summary missing agent status"
    assert len(ryu.api.calls) == 4
    assert_protocol_valid(ryu)


def test_eval_unknown_tool_graceful(eval_ryu):
    ryu = eval_ryu(
        [
            assistant_turn(tool_use("bash_exec_typo", "x1", command="echo hi")),
            end_turn("recovered"),
        ]
    )
    ryu.send_user_message("call a nonexistent tool")

    results = tool_results_of(ryu)
    assert "x1" in results
    assert "Unknown tool" in results["x1"]
    assert len(ryu.api.calls) == 2, "loop must continue after an unknown tool"
    assert_protocol_valid(ryu)


# ---------------------------------------------------------------------------
# Auto-eviction under pressure
# ---------------------------------------------------------------------------


def _fill_context(ryu: Ryu, ceiling: int, *, overshoot: bool = True) -> None:
    """Grow an old conversation until usage reaches ``ceiling`` tokens.

    Built from the real read-turn shape (user instruction + tool_use +
    tool_result + acknowledgement) because eviction indexes turns by exactly
    that structure; fabricated filler would not exercise the same path.

    ``overshoot=False`` stops before the *next* turn would cross the ceiling,
    which is what a below-threshold case needs -- a whole turn is ~10k tokens,
    so appending blind would jump straight past the trigger.
    """
    mgr = ryu.context_mgr
    ryu.messages = [
        {"role": "user", "content": [{"type": "text", "text": "seed instruction"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    ]
    i = 0
    while True:
        used = mgr.count_tokens(ryu.messages) + mgr.fixed_overhead()
        if used >= ceiling:
            return
        turn = [
            {"role": "user", "content": [{"type": "text", "text": f"read file {i}"}]},
            {
                "role": "assistant",
                "content": [tool_use("multi_file_read", f"r{i}", path=f"f{i}.py")],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"r{i}", "content": "z" * 20_000}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "read."}]},
        ]
        if not overshoot and used + mgr.backend.count_tokens_estimate(turn) > ceiling:
            return
        ryu.messages += turn
        i += 1
        assert i < 200, "filler never reached the ceiling"


def _placeholders(ryu: Ryu) -> list[str]:
    out = []
    for msg in ryu.messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                if block.get("text", "").startswith("[context evicted"):
                    out.append(block["text"])
    return out


def _assert_wire_payload_coherent(calls: list[dict]) -> None:
    """The history actually sent must be a legal request.

    A corrupt eviction can look fine in ``ryu.messages`` and still send a
    tool_result referencing a tool_use that no longer exists (or a first
    message that is a result turn) -- both are hard 400s from the provider.
    """
    sent = calls[-1]["messages"]
    assert sent, "nothing was sent to the backend"
    first = sent[0].get("content")
    blocks = first if isinstance(first, list) else [first]
    assert not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks), (
        "history sent to the backend begins with an orphan tool_result"
    )
    use_ids, result_ids = set(), set()
    for msg in sent:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                use_ids.add(block.get("id"))
            elif block.get("type") == "tool_result":
                result_ids.add(block.get("tool_use_id"))
    assert not (result_ids - use_ids), f"tool_result for an evicted tool_use: {result_ids - use_ids}"

    # User/assistant must still alternate across the collapse. A placeholder
    # that loses its assistant acknowledgement produces "user, user", which no
    # provider accepts -- and which the pairing checks above cannot see. The
    # ephemeral status tail is exempt: appending it to a user turn is by design.
    from ryu_ai.ir import is_status_message

    roles = [msg.get("role") for msg in sent if not is_status_message(msg)]
    for prev, nxt in zip(roles, roles[1:], strict=False):
        assert prev != nxt, f"history sent to the backend does not alternate roles: {roles}"


def test_eval_eviction_fires_at_the_advertised_point(eval_ryu):
    """Below the trigger nothing is rewritten; crossing it evicts in one shot."""
    below = eval_ryu([end_turn("noted")])
    avail = below.context_mgr._available_tokens()
    trigger = int(avail * below.context_mgr.AUTO_EVICT_TRIGGER)
    _fill_context(below, int(trigger * 0.95), overshoot=False)
    before_below = below.context_mgr.count_tokens(below.messages) + below.context_mgr.fixed_overhead()
    assert before_below < trigger, "filler overshot the trigger; the below-threshold case proves nothing"
    below.send_user_message("next step")
    assert _placeholders(below) == [], "evicted below the advertised 78% trigger"

    above = eval_ryu([end_turn("noted")])
    _fill_context(above, trigger + 20_000)
    before = above.context_mgr.count_tokens(above.messages) + above.context_mgr.fixed_overhead()
    assert before > trigger
    above.send_user_message("next step")

    after = above.context_mgr.count_tokens(above.messages) + above.context_mgr.fixed_overhead()
    assert _placeholders(above), "usage crossed the trigger and nothing was evicted"
    assert after < before, f"eviction freed nothing: {before} -> {after}"
    assert after <= trigger, f"eviction did not free enough: {after} still above the trigger {trigger}"


def test_eval_eviction_leaves_coherent_state(eval_ryu):
    """Post-eviction the loop still runs and the request is valid."""
    ryu = eval_ryu(
        [
            assistant_turn(tool_use("bash", "post1", command="echo after-eviction")),
            end_turn("eviction handled"),
        ]
    )
    avail = ryu.context_mgr._available_tokens()
    _fill_context(ryu, int(avail * ryu.context_mgr.AUTO_EVICT_TRIGGER) + 20_000)

    result = ryu.send_user_message("next step")

    assert _placeholders(ryu), "no eviction happened, so this scenario guards nothing"
    assert result.stop_reason.value == "end_turn", result.stop_reason
    assert len(ryu.api.calls) == 2, "the loop must keep going across an eviction"
    results = tool_results_of(ryu)
    assert "after-eviction" in results.get("post1", ""), (
        f"tool ran but its output never returned: {results.get('post1')!r}"
    )
    # The new instruction is what the model must still be able to answer.
    assert any("next step" in str(m.get("content")) for m in ryu.messages), "the live instruction was evicted"
    # A placeholder must never sit adjacent to a dangling tool pair.
    for text in _placeholders(ryu):
        assert "tools:" in text and "freed ~" in text, f"placeholder lost its provenance: {text!r}"
    assert_protocol_valid(ryu)
    _assert_wire_payload_coherent(ryu.api.calls)


# ---------------------------------------------------------------------------
# Streaming reaches the same final state as blocking
# ---------------------------------------------------------------------------


class StreamingEvalBackend(FakeBackend):
    """Emits the upcoming response's text in chunks, as the real SDK does.

    Chunks are derived from the scripted reply rather than hardcoded, so the
    streamed text and the final text agree the way they do on a real backend --
    otherwise a duplicated render could not be told apart from a stub artefact.
    """

    def __init__(self, responses=None) -> None:
        super().__init__(responses)
        self.tokens: list[str] = []

    def supports_streaming(self) -> bool:
        return True

    @staticmethod
    def _split(text: str) -> list[str]:
        step = max(1, len(text) // 3)
        return [text[i : i + step] for i in range(0, len(text), step)] or [text]

    def stream_message(self, messages, system=None, tools_override=None, on_token=None):
        upcoming = self.responses[0] if self.responses else {}
        text = "".join(b.get("text", "") for b in upcoming.get("content", []) if b.get("type") == "text")
        if on_token is not None and text:
            for chunk in self._split(text):
                self.tokens.append(chunk)
                on_token(chunk)
        return self.send_message(messages, system, tools_override)


def _rendered_texts(app) -> list[str]:
    """Assistant text blocks currently mounted in the conversation pane."""
    import tui

    pane = app.query_one("#conversation", tui.ConversationPane)
    return [str(getattr(c, "text", "") or "") for c in pane.children if isinstance(c, tui.MessageBlock)]


_SCRIPT = [
    assistant_turn({"type": "text", "text": "checking now"}, tool_use("bash", "s1", command="echo streamed-cool")),
    end_turn("streamed turn complete"),
]


def test_eval_streamed_turn_matches_blocking_turn(eval_ryu, eval_tui):
    """Same script, one driven through the streaming TUI path: same history.

    Streaming has its own copy of the tool loop in tui.py, so a broken streamed
    turn (duplicated text, dropped tool_use, missing tool_result) is invisible
    to a test that only drives ``send_user_message``.
    """
    import asyncio

    pytest.importorskip("textual")

    blocking = eval_ryu([dict(turn) for turn in _SCRIPT])
    blocking.send_user_message("run it")
    expected = history_signature(blocking)
    assert len(blocking.api.calls) == 2

    app, streamed_ryu = eval_tui([dict(turn) for turn in _SCRIPT], StreamingEvalBackend)
    rendered: list[str] = []

    async def drive():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app._process_message("run it").wait()
            await pilot.pause()
            rendered.extend(_rendered_texts(app))

    asyncio.run(drive())

    assert streamed_ryu.api.tokens, "the streamed path never emitted a token: not exercising streaming"
    assert history_signature(streamed_ryu) == expected, (
        f"streamed history diverged\nstreamed={history_signature(streamed_ryu)}\nblocking={expected}"
    )
    # The other half of the equivalence: what the user SEES. Streaming renders
    # the text as it arrives, so _handle_response rendering it again leaves the
    # history identical while doubling the reply on screen. Only the pane can
    # see that, which is why this scenario asserts on it and not just on state.
    for expected_text in ("checking now", "streamed turn complete"):
        assert rendered.count(expected_text) == 1, (
            f"{expected_text!r} rendered {rendered.count(expected_text)}x (expected once): {rendered}"
        )
    results = tool_results_of(streamed_ryu)
    assert "streamed-cool" in results.get("s1", ""), f"tool result lost on the streamed path: {results.get('s1')!r}"
    assert_protocol_valid(streamed_ryu)


# ---------------------------------------------------------------------------
# Free-model failover mid tool loop
# ---------------------------------------------------------------------------


class FlakyBackend(FakeBackend):
    """Serves the first turn, then 429s like a throttled provider."""

    class RateLimited(Exception):
        status_code = 429

    def __init__(self, responses) -> None:
        super().__init__(responses)
        self.send_count = 0

    def send_message(self, messages, system=None, tools_override=None):
        self.send_count += 1
        if self.send_count > 1:
            raise self.RateLimited("429 Too Many Requests")
        return super().send_message(messages, system, tools_override)

    @property
    def backend_name(self) -> str:
        return "venice"


def test_eval_free_failover_between_tool_calls(eval_ryu, monkeypatch):
    """A 429 between tool calls must fail over, not wedge or drop tool messages.

    The waterfall is scripted to return a *tool call* first and prose second,
    so the fallback has to drive the loop itself: the tool it asks for must be
    executed and its result carried into the next request. A fallback that only
    ever answers in prose would pass a weaker test while losing the turn's work.
    """
    ryu = eval_ryu([assistant_turn(tool_use("bash", "f1", command="echo before-failover"))])
    ryu.api = FlakyBackend(ryu.api.responses)
    ryu.context_mgr.backend = ryu.api
    ryu.config.free_auto_failover = True
    ryu.config.openrouter_api_key = "sk-or-eval"
    # A non-empty schema set: a fallback that forgets to carry tools cannot
    # call a tool at all, which would end the loop tool-less mid-task.
    ryu.config.tools = [{"name": "bash", "description": "run a command", "input_schema": {"type": "object"}}]
    ryu._freebie_store_cache = StoreStub()
    WaterfallStub.responses = [
        {
            "content": "",
            "tool_calls": [{"id": "f2", "name": "bash", "input": {"command": "echo via-fallback"}}],
            "finish_reason": "tool_calls",
        },
        {"content": "recovered after failover", "finish_reason": "stop"},
    ]
    WaterfallStub.last = None
    WaterfallStub.all_calls = []
    import ryu_ai.freebie as freebie_pkg

    monkeypatch.setattr(freebie_pkg, "FreebieClient", WaterfallStub)

    result = ryu.send_user_message("run a tool, then hit a throttle")

    assert ryu.api.send_count >= 2, "primary must be retried for the continuation before failing over"
    assert WaterfallStub.last is not None, "no failover happened: the 429 wedged the loop"
    assert len(WaterfallStub.all_calls) == 2, (
        f"expected two failover rounds (tool call, then prose), got {len(WaterfallStub.all_calls)}"
    )
    assert result.stop_reason.value == "end_turn", f"loop did not finish cleanly: {result.stop_reason}"
    assert "recovered after failover" in result.text, f"fallback text never reached the caller: {result.text!r}"

    # Both the pre-throttle tool and the tool the *fallback* asked for must have
    # run and returned into the history.
    results = tool_results_of(ryu)
    assert "before-failover" in results.get("f1", ""), f"tool output lost: {results.get('f1')!r}"
    assert "via-fallback" in results.get("f2", ""), f"a tool call served by the fallback never completed: {results}"

    # The request the waterfall received must still carry the conversation's
    # tool structure. Dropping it is how a fallback turns a recoverable
    # throttle into a tool-less turn.
    served = WaterfallStub.all_calls[-1]["messages"]
    flat = " ".join(str(m.get("content")) for m in served)
    assert "before-failover" in flat, "the fallback request lost the tool_result for the executed call"
    assert "via-fallback" in flat, "the fallback request lost the result of the tool IT asked for"
    assert any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in m.get("content", []))
        for m in served
    ), "the fallback request lost the assistant tool_use block"
    assert WaterfallStub.all_calls[-1]["tools"], "the fallback request dropped the tool schemas"
    assert_protocol_valid(ryu)
