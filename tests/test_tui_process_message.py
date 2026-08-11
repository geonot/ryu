"""Integration tests for the TUI's main interactive loop (_process_message).

This is the highest-risk previously-untested path in the repo: it owns the
tool-execution cycle, steering-queue drain, sentinel handling and cross-thread
UI updates.  These tests drive the REAL RyuTUI app via ``app.run_test()`` with
a hermetic Ryu (FakeBackend scripted responses) so a scripted sequence of
assistant turns — text, tool_use, multi-tool, error, backend exception — can
be replayed deterministically.

Covered (definition of done for task 30-4-3):
  * happy path: text turn and bash tool round-trip reach the conversation
    pane and the message list stays protocol-valid;
  * tool-error path: an unknown/failing tool does not wedge the input;
  * steering-message-during-processing: queued text is injected into the
    same user turn as the tool_results;
  * backend-exception path: an API error surfaces in the conversation and
    the processing flag is released.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("textual")
tui = pytest.importorskip("tui")

from ryu_ai.core import Ryu  # noqa: E402

from .conftest import FakeBackend  # noqa: E402
from .eval.conftest import make_eval_ryu  # noqa: E402


class ExplodingBackend(FakeBackend):
    """Raises on send — the TUI must surface the error and recover."""

    def send_message(self, messages, system=None, tools_override=None):
        raise RuntimeError("backend exploded (scripted)")


@pytest.fixture
def tui_app(base_config, monkeypatch, chdir_tmp):
    """Factory: tui_app(responses) -> RyuTUI wired to a hermetic Ryu.

    ``RyuTUI.__init__`` calls ``Ryu()`` (which reads ~/.ryu/config.yml and
    builds a live backend); we substitute a factory that assembles the same
    hermetic instance the eval harness uses.
    """
    monkeypatch.setenv("HOME", str(chdir_tmp))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", chdir_tmp / ".ryu" / "tui_settings.json")
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")

    def factory(responses: list[dict[str, Any]], backend_cls=None):
        ryu = make_eval_ryu(base_config, responses)
        if backend_cls is not None:
            api = backend_cls(responses)
            ryu.api = api
            # SessionManager's ContextManager captured the old api; the fake
            # context manager only uses it for token estimates, so swap it.
            ryu.context_mgr.api = api
        monkeypatch.setattr(tui, "Ryu", lambda *a, **k: ryu)
        app = tui.RyuTUI()
        assert app.ryu is ryu, "RyuTUI must adopt the injected hermetic Ryu"
        return app

    return factory


def _tool_results(ryu) -> dict[str, str]:
    out: dict[str, str] = {}
    for msg in ryu.messages:
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                out[block.get("tool_use_id", "?")] = str(block.get("content", ""))
    return out


def _assert_protocol_valid(ryu) -> None:
    use_ids, result_ids = set(), set()
    for msg in ryu.messages:
        if not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                use_ids.add(block.get("id"))
            elif block.get("type") == "tool_result":
                result_ids.add(block.get("tool_use_id"))
    assert not (use_ids - result_ids), f"orphaned tool_use ids: {use_ids - result_ids}"


def _conversation_texts(app) -> list[str]:
    pane = app.query_one("#conversation", tui.ConversationPane)
    texts = []
    for child in pane.children:
        if isinstance(child, tui.MessageBlock):
            texts.append(str(getattr(child, "text", "") or ""))
    return texts


async def _drive(app, text: str):
    """Run the app, submit ``text`` through the real worker, await completion."""
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        worker = app._process_message(text)
        # Await THIS worker only: interval-driven workers (navtree reload)
        # may be legitimately cancelled and would poison wait_for_complete().
        await worker.wait()
        await pilot.pause()
        yield_state = {
            "processing": app._processing,
            "input_disabled": app.query_one("#user-input").disabled,
            "input_readonly": app.query_one("#user-input").read_only,
        }
    return yield_state


def _run(coro):
    return asyncio.run(coro)


# ── happy path ───────────────────────────────────────────────────────────

def test_plain_text_turn_reaches_conversation(tui_app):
    async def main():
        app = tui_app([
            {"content": [{"type": "text", "text": "hello from the model"}],
             "stop_reason": "end_turn"},
        ])
        state = await _drive(app, "hi")
        ryu = app.ryu
        assert ryu.messages[0]["role"] == "user"
        assert ryu.messages[-1]["role"] == "assistant"
        assert not state["processing"], "processing flag must be released"
        assert not state["input_disabled"], "input must stay usable"
        return app

    app = _run(main())
    # The assistant text must have been rendered into the conversation pane.
    # (scrollback records survive app exit)
    texts = [r for r in app.ryu.sessions.active.scrollback or []]
    assert any("hello from the model" in str(r) for r in texts)


def test_bash_tool_roundtrip(tui_app):
    async def main():
        app = tui_app([
            {"content": [
                {"type": "tool_use", "id": "b1", "name": "bash",
                 "input": {"command": "echo tui-eval-marker"}},
            ], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "printed it"}],
             "stop_reason": "end_turn"},
        ])
        state = await _drive(app, "run echo")
        ryu = app.ryu
        assert len(ryu.api.calls) == 2, "initial send + post-tool-result send"
        results = _tool_results(ryu)
        assert "b1" in results and "tui-eval-marker" in results["b1"]
        _assert_protocol_valid(ryu)
        assert not state["processing"]

    _run(main())


def test_multi_tool_turn_all_get_results(tui_app):
    async def main():
        app = tui_app([
            {"content": [
                {"type": "tool_use", "id": "m1", "name": "bash",
                 "input": {"command": "echo one"}},
                {"type": "tool_use", "id": "m2", "name": "bash",
                 "input": {"command": "echo two"}},
            ], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "both ran"}],
             "stop_reason": "end_turn"},
        ])
        await _drive(app, "run both")
        results = _tool_results(app.ryu)
        assert "one" in results.get("m1", "") and "two" in results.get("m2", "")
        _assert_protocol_valid(app.ryu)

    _run(main())


# ── tool-error path ──────────────────────────────────────────────────────

def test_tool_error_does_not_wedge_input(tui_app):
    async def main():
        app = tui_app([
            {"content": [
                {"type": "tool_use", "id": "e1", "name": "no_such_tool",
                 "input": {}},
            ], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "recovered"}],
             "stop_reason": "end_turn"},
        ])
        state = await _drive(app, "call a bad tool")
        ryu = app.ryu
        results = _tool_results(ryu)
        assert "e1" in results and "Unknown tool" in results["e1"]
        # The loop must have continued to the scripted end_turn.
        assert len(ryu.api.calls) == 2
        _assert_protocol_valid(ryu)
        # And the input must not be wedged.
        assert not state["processing"]
        assert not state["input_disabled"]
        assert not state["input_readonly"]

    _run(main())


# ── steering-message-during-processing path ──────────────────────────────

def test_steering_message_injected_into_tool_results_turn(tui_app):
    async def main():
        app = tui_app([
            {"content": [
                {"type": "tool_use", "id": "s1", "name": "bash",
                 "input": {"command": "echo working"}},
            ], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "acknowledged the steer"}],
             "stop_reason": "end_turn"},
        ])
        # Queue steering BEFORE the run: the drain happens on the first
        # tool-results cycle, exactly as if the user typed mid-run.
        app._steering_queue.append("actually, stop and use plan B")
        await _drive(app, "start work")
        ryu = app.ryu

        # The steering note must ride in the SAME user turn as the
        # tool_results (protocol rule: no fake tool_result, no double-user).
        steering_turns = [
            msg for msg in ryu.messages
            if msg.get("role") == "user" and isinstance(msg.get("content"), list)
            and any(
                b.get("type") == "text" and "USER STEERING" in b.get("text", "")
                for b in msg["content"] if isinstance(b, dict)
            )
        ]
        assert len(steering_turns) == 1, "steering note must appear exactly once"
        turn = steering_turns[0]
        types = {b.get("type") for b in turn["content"]}
        assert "tool_result" in types, "steering must share the tool_results turn"
        note = next(
            b["text"] for b in turn["content"]
            if b.get("type") == "text" and "USER STEERING" in b.get("text", "")
        )
        assert "plan B" in note
        assert not app._steering_queue, "queue must be drained"
        _assert_protocol_valid(ryu)

    _run(main())


# ── backend-exception path ───────────────────────────────────────────────

def test_backend_exception_surfaces_and_recovers(tui_app):
    async def main():
        app = tui_app([], backend_cls=ExplodingBackend)
        state = await _drive(app, "trigger the explosion")
        ryu = app.ryu
        # The user turn is recorded but no assistant turn ever arrived.
        assert ryu.messages[0]["role"] == "user"
        assert all(m.get("role") != "assistant" for m in ryu.messages)
        # Processing must be released and input usable — the classic wedge.
        assert not state["processing"]
        assert not state["input_disabled"]
        return app

    app = _run(main())
    scrollback = [str(r) for r in app.ryu.sessions.active.scrollback or []]
    assert any("API error" in s and "backend exploded" in s for s in scrollback)


# ── mid-loop backend exception (after tool results) ──────────────────────

def test_backend_exception_after_tool_results_recovers(tui_app):
    class ExplodeOnSecond(FakeBackend):
        def send_message(self, messages, system=None, tools_override=None):
            if len(self.calls) >= 1:
                self.calls.append({})
                raise RuntimeError("second send exploded")
            return super().send_message(messages, system, tools_override)

    async def main():
        app = tui_app(
            [
                {"content": [
                    {"type": "tool_use", "id": "x1", "name": "bash",
                     "input": {"command": "echo pre-crash"}},
                ], "stop_reason": "tool_use"},
            ],
            backend_cls=ExplodeOnSecond,
        )
        state = await _drive(app, "work then crash")
        ryu = app.ryu
        # tool_result was recorded before the crash — protocol stays valid.
        results = _tool_results(ryu)
        assert "x1" in results and "pre-crash" in results["x1"]
        _assert_protocol_valid(ryu)
        assert not state["processing"], "processing flag must be released after mid-loop crash"
        return app

    app = _run(main())
    scrollback = [str(r) for r in app.ryu.sessions.active.scrollback or []]
    assert any("API error" in s for s in scrollback)
