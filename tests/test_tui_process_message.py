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
from pathlib import Path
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


def test_plain_text_turn_reaches_conversation(tui_app):
    async def main():
        app = tui_app(
            [
                {"content": [{"type": "text", "text": "hello from the model"}], "stop_reason": "end_turn"},
            ]
        )
        state = await _drive(app, "hi")
        ryu = app.ryu
        assert ryu.messages[0]["role"] == "user"
        assert ryu.messages[-1]["role"] == "assistant"
        assert not state["processing"], "processing flag must be released"
        assert not state["input_disabled"], "input must stay usable"
        return app

    app = _run(main())
    texts = list(app.ryu.sessions.active.scrollback or [])
    assert any("hello from the model" in str(r) for r in texts)


def test_bash_tool_roundtrip(tui_app):
    async def main():
        app = tui_app(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "b1", "name": "bash", "input": {"command": "echo tui-eval-marker"}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "printed it"}], "stop_reason": "end_turn"},
            ]
        )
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
        app = tui_app(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "m1", "name": "bash", "input": {"command": "echo one"}},
                        {"type": "tool_use", "id": "m2", "name": "bash", "input": {"command": "echo two"}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "both ran"}], "stop_reason": "end_turn"},
            ]
        )
        await _drive(app, "run both")
        results = _tool_results(app.ryu)
        assert "one" in results.get("m1", "") and "two" in results.get("m2", "")
        _assert_protocol_valid(app.ryu)

    _run(main())


def test_tool_error_does_not_wedge_input(tui_app):
    async def main():
        app = tui_app(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "e1", "name": "no_such_tool", "input": {}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "recovered"}], "stop_reason": "end_turn"},
            ]
        )
        state = await _drive(app, "call a bad tool")
        ryu = app.ryu
        results = _tool_results(ryu)
        assert "e1" in results and "Unknown tool" in results["e1"]
        assert len(ryu.api.calls) == 2
        _assert_protocol_valid(ryu)
        assert not state["processing"]
        assert not state["input_disabled"]
        assert not state["input_readonly"]

    _run(main())


def test_steering_message_injected_into_tool_results_turn(tui_app):
    async def main():
        app = tui_app(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "s1", "name": "bash", "input": {"command": "echo working"}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "acknowledged the steer"}], "stop_reason": "end_turn"},
            ]
        )
        app._steering_for(app.ryu.sessions.active.id).append("actually, stop and use plan B")
        await _drive(app, "start work")
        ryu = app.ryu

        steering_turns = [
            msg
            for msg in ryu.messages
            if msg.get("role") == "user"
            and isinstance(msg.get("content"), list)
            and any(
                b.get("type") == "text" and "USER STEERING" in b.get("text", "")
                for b in msg["content"]
                if isinstance(b, dict)
            )
        ]
        assert len(steering_turns) == 1, "steering note must appear exactly once"
        turn = steering_turns[0]
        types = {b.get("type") for b in turn["content"]}
        assert "tool_result" in types, "steering must share the tool_results turn"
        note = next(
            b["text"] for b in turn["content"] if b.get("type") == "text" and "USER STEERING" in b.get("text", "")
        )
        assert "plan B" in note
        assert not app._take_steering(app.ryu.sessions.active.id), "queue must be drained"
        _assert_protocol_valid(ryu)

    _run(main())


def test_backend_exception_surfaces_and_recovers(tui_app):
    async def main():
        app = tui_app([], backend_cls=ExplodingBackend)
        state = await _drive(app, "trigger the explosion")
        ryu = app.ryu
        assert ryu.messages[0]["role"] == "user"
        assert all(m.get("role") != "assistant" for m in ryu.messages)
        assert not state["processing"]
        assert not state["input_disabled"]
        return app

    app = _run(main())
    scrollback = [str(r) for r in app.ryu.sessions.active.scrollback or []]
    assert any("API error" in s and "backend exploded" in s for s in scrollback)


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
                {
                    "content": [
                        {"type": "tool_use", "id": "x1", "name": "bash", "input": {"command": "echo pre-crash"}},
                    ],
                    "stop_reason": "tool_use",
                },
            ],
            backend_cls=ExplodeOnSecond,
        )
        state = await _drive(app, "work then crash")
        ryu = app.ryu
        results = _tool_results(ryu)
        assert "x1" in results and "pre-crash" in results["x1"]
        _assert_protocol_valid(ryu)
        assert not state["processing"], "processing flag must be released after mid-loop crash"
        return app

    app = _run(main())
    scrollback = [str(r) for r in app.ryu.sessions.active.scrollback or []]
    assert any("API error" in s for s in scrollback)


# ---------------------------------------------------------------------------
# v315: streamed text repainted per TOKEN -> black flashing in the chat pane
# ---------------------------------------------------------------------------


def test_append_stream_does_not_repaint_per_token(tui_app):
    """_append_stream must BUFFER, not paint.

    The flicker: every token did block.load_text(full_text) +
    refresh(layout=True). MessageBlock is height:auto, so refresh forced
    get_content_height -> _force_wrap, re-wrapping the whole message and
    relayouting the entire ConversationPane -- once per token. The pane
    collapsed/re-expanded each time, and it got worse the longer the reply.
    """
    app = tui_app([{"content": [{"type": "text", "text": "done"}]}])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            block = app._begin_stream()
            await pilot.pause()  # let the mount complete
            painted = []
            block.load_text = lambda t: painted.append(t)  # type: ignore[assignment]
            block.insert = lambda t, **kw: painted.append(t)  # type: ignore[assignment]

            for tok in "hello world this is streamed":
                app._append_stream(tok)

            # No paint may have happened from appends alone.
            assert painted == [], f"repainted {len(painted)}x during buffering"
            # ...but the text is all buffered.
            assert app._stream_text == "hello world this is streamed"

            # One flush paints once, regardless of token count.
            app._flush_stream()
            assert len(painted) == 1, f"expected 1 paint, got {len(painted)}"

            # A second flush with no new tokens must be a no-op.
            app._flush_stream()
            assert len(painted) == 1, "flush repainted with no new text"
            app._discard_stream()

    _run(scenario())


def test_end_stream_paints_trailing_tokens(tui_app):
    """Tokens arriving inside the last flush interval MUST still be shown.

    This is the risk the coalescing introduces: if _end_stream did not do a
    final paint, the tail of every reply would be silently truncated on
    screen while being correct in scrollback.
    """
    app = tui_app([{"content": [{"type": "text", "text": "done"}]}])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            block = app._begin_stream()
            await pilot.pause()  # let the mount complete
            painted = []
            block.load_text = lambda t: painted.append(t)  # type: ignore[assignment]
            block.insert = lambda t, **kw: painted.append(t)  # type: ignore[assignment]

            app._append_stream("start")
            app._flush_stream()
            # These arrive after the last flush -- only _end_stream can save them.
            app._append_stream(" AND THE TAIL")

            text = app._end_stream()
            assert text == "start AND THE TAIL"
            assert painted[-1] == "start AND THE TAIL", f"tail dropped: painted={painted}"

    _run(scenario())


def test_stream_timer_is_stopped_on_end_and_discard(tui_app):
    """The coalescing timer must not leak one-per-turn."""
    app = tui_app([{"content": [{"type": "text", "text": "done"}]}])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()

            app._begin_stream()
            assert app._stream_timer is not None
            app._append_stream("x")
            app._end_stream()
            assert app._stream_timer is None, "timer leaked after _end_stream"

            app._begin_stream()
            assert app._stream_timer is not None
            app._discard_stream()
            assert app._stream_timer is None, "timer leaked after _discard_stream"

    _run(scenario())


def test_flush_after_block_unmounted_is_safe(tui_app):
    """A context clear can unmount the block mid-stream; flush must not raise."""
    app = tui_app([{"content": [{"type": "text", "text": "done"}]}])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            block = app._begin_stream()
            app._append_stream("partial")
            block.remove()
            await pilot.pause()
            app._flush_stream()  # must not raise
            app._discard_stream()

    _run(scenario())


def test_session_new_accepts_a_project_root(tui_app, tmp_path):
    """``/session new <name> <path>`` must root the session, not name it after the path.

    The TUI intercepts ``/session`` before core sees it, so this handler is the
    only thing standing between the user and the per-session project dimension.
    Splitting ``rest`` on the first space is what stops the path being swallowed
    into the session *name*.
    """
    other = tmp_path / "other-project"
    other.mkdir()
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app._handle_session_command(f"/session new api {other}")
            await pilot.pause()
            sess = app.ryu.sessions.active
            assert sess.name == "api"
            assert sess.project_root == str(other)
            # The active session moved, so tool state must follow it.
            assert app.ryu.project_root == other

    _run(scenario())


def test_task_panel_reads_from_the_session_project(tui_app, tmp_path):
    """Task tools write into the session's project, so the panel must read there.

    Before this, the panel used ``TaskManager()`` — which reads ``Path.cwd()`` —
    so a session rooted at another project showed an empty task list while the
    task tools happily wrote files somewhere the panel never looked.
    """
    other = tmp_path / "other"
    tasks_dir = other / ".ryu" / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "7.task").write_text(
        "title: 'Elsewhere task'\nstatus: pending\npriority: medium\natomic: false\n"
        "blocked_by: []\ndescription: 'from another project'\n"
    )
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.ryu.sessions.active.project_root = str(other)
            panel = app.query_one("#task-panel", tui.TaskPanel)
            panel._signature = None
            panel.refresh_tasks()
            await pilot.pause()
            assert "7" in panel._tasks
            assert panel._tasks["7"]["title"] == "Elsewhere task"

    _run(scenario())


def test_nav_tree_repoints_on_session_switch(tui_app, tmp_path):
    """The file browser must follow the session, not stay on the boot directory."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "marker.txt").write_text("x")
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            tree = app.query_one("#nav-tree", tui.NavTree)
            assert Path(tree.path).resolve() != other.resolve()
            app.ryu.sessions.active.project_root = str(other)
            app._repoint_file_tree()
            await pilot.pause()
            assert Path(tree.path).resolve() == other.resolve()

    _run(scenario())


def test_repoint_file_tree_is_a_noop_when_the_root_is_unchanged(tui_app):
    """Re-pointing on every switch would collapse expanded folders for nothing."""
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            tree = app.query_one("#nav-tree", tui.NavTree)
            before = tree.path
            app._repoint_file_tree()
            await pilot.pause()
            assert tree.path == before

    _run(scenario())


# ---------------------------------------------------------------------------
# Render cost: wrap measurements are cached, stream repaints back off.
#
# Textual asks every visible block for its height on every relayout, and
# ``_wrapped_height`` re-wrapped the whole document each time — so a keystroke
# in the input re-wrapped the entire conversation. The cache below is the fix;
# it must never return a stale height for changed text.
# ---------------------------------------------------------------------------


def test_wrapped_height_cache_skips_rewrap_for_unchanged_text(tui_app, monkeypatch):
    app = tui_app([])
    calls = []
    real = tui._force_wrap
    monkeypatch.setattr(tui, "_force_wrap", lambda area, w: (calls.append(w), real(area, w))[1])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            block = tui.MessageBlock("alpha beta gamma " * 40, "assistant")
            app.query_one("#conversation", tui.ConversationPane).mount(block)
            await pilot.pause()
            first = block.get_content_height(None, None, 80)
            n_after_first = len(calls)
            second = block.get_content_height(None, None, 80)
            assert second == first, "cached height must match the computed one"
            assert len(calls) == n_after_first, "a repeat query must not re-wrap"

    _run(scenario())


def test_wrapped_height_cache_invalidates_on_new_text(tui_app, monkeypatch):
    """A streaming block grows every flush — a stale height would clip it."""
    app = tui_app([])
    calls = []
    real = tui._force_wrap
    monkeypatch.setattr(tui, "_force_wrap", lambda area, w: (calls.append(w), real(area, w))[1])
    longer = "a much longer line that will certainly wrap differently\n" * 20

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            block = tui.MessageBlock("short", "assistant")
            app.query_one("#conversation", tui.ConversationPane).mount(block)
            await pilot.pause()
            first = block.get_content_height(None, None, 80)
            before = len(calls)
            block.load_text(longer)
            grown = block.get_content_height(None, None, 80)
            assert len(calls) > before, "changed text must re-measure"
            assert grown > first, "the taller text must report a taller block"

    _run(scenario())


def test_stream_interval_backs_off_as_text_grows():
    """Repaint cost is O(buffered text); the interval must grow with it."""
    # Both values live on the class, so an uninitialised instance is enough —
    # and avoids booting a full app just to read two constants.
    obj = object.__new__(tui.RyuTUI)
    ivals = [obj._stream_interval_for(n) for n in (0, 1_500, 5_000, 20_000, 500_000)]
    assert ivals == sorted(ivals), f"intervals must be non-decreasing, got {ivals}"
    assert ivals[0] < ivals[-1], "a huge reply must repaint less often than a small one"
    assert ivals[-1] <= obj._STREAM_FLUSH_SLOWEST


def test_status_bar_follows_the_view_not_the_pinned_turn(tui_app, tmp_path):
    """Navigating mid-turn must repoint the read-only views, not just the pane.

    The turn pins its session so its output and tools stay put. Everything the
    user *looks at* — status bar path, token count, file tree — must still
    describe the project they navigated to, or the UI silently lies about which
    project it is showing.
    """
    other = tmp_path / "elsewhere"
    other.mkdir()

    async def scenario():
        app = tui_app([{"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}])
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            origin_root = app._project_root()
            origin_session = app.ryu.sessions.active

            # Simulate the state a running turn leaves behind.
            app._pinned_turn_session = origin_session
            app.ryu._pinned_session = origin_session
            try:
                app.ryu.sessions.active.project_root = str(other)
                assert app._project_root() == other.resolve(), "the view must follow navigation"
                assert app._project_root() != origin_root
            finally:
                app._pinned_turn_session = None
                app.ryu._pinned_session = None

    _run(scenario())


# ── height:auto measurement ───────────────────────────────────────────────
# A MessageBlock wraps twice: once for its own document, once for the height it
# reports. Wrapping 4 cells narrower than Textual renders at turned every full
# line into two, so a 6-line message claimed 12 rows -- 8 blank rows of dead
# space inside its own border, and a scroll that visibly stuttered.


def test_wrapped_height_matches_what_textual_wraps_at():
    """The height must be measured at TextArea's own wrap width, not a guess."""
    line = "x" * 112
    block = tui.MessageBlock("\n".join([line] * 6), "assistant")
    width = 116  # content width; TextArea reserves 1 cell for the cursor

    assert tui._wrap_width_for(block, width) == width - block.gutter_width - 1
    assert tui._wrapped_height(block, width) == 6, "a line that fits must not be counted twice"


def test_wrapped_height_never_reports_less_than_the_document():
    block = tui.MessageBlock("short", "assistant")
    assert tui._wrapped_height(block, 80) >= 1


def test_mounted_blocks_are_capped_but_the_archive_is_not(tui_app):
    """Capping mounted widgets must not truncate the durable scrollback."""

    async def scenario():
        app = tui_app([])
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            pane = app.query_one("#conversation", tui.ConversationPane)
            app._MAX_MOUNTED_BLOCKS = 4
            for i in range(10):
                app._add_message(f"m{i}", "assistant")
            await pilot.pause()

            assert len(pane.children) == 4, f"expected 4 mounted blocks, got {len(pane.children)}"
            records = [r for r in app._scrollback() if r.get("kind") == "message"]
            assert len(records) == 10, "the archive must keep every record"
            assert [c.text for c in pane.children] == ["m6", "m7", "m8", "m9"]

    _run(scenario())


# ---------------------------------------------------------------------------
# Routing: a slash command is never steering, and the orchestration window owns
# its own text even mid-turn.
# ---------------------------------------------------------------------------


def test_slash_command_is_never_steered_while_a_turn_runs(tui_app, monkeypatch):
    """`/start ven` typed mid-turn used to reach the model as "USER STEERING".

    ``handle_submit`` checked ``_processing`` before it looked at the text, so
    every line submitted during a turn was folded into that turn as prose —
    including commands, which a model cannot execute. The command silently
    became a comment in a transcript and nothing happened.
    """
    app = tui_app([])
    calls = []

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            monkeypatch.setattr(
                app, "_handle_project_command", lambda name, arg: calls.append((name, arg))
            )
            app._processing = True
            try:
                await app._route_submitted_text("/start ven")
            finally:
                app._processing = False
            await pilot.pause()

            assert calls == [("start", "ven")], f"command was not dispatched: {calls}"
            assert not app._take_steering(app.ryu.sessions.active.id), (
                "a slash command must never be delivered as steering"
            )

    _run(scenario())


def test_plain_text_while_processing_is_still_steered(tui_app):
    """The fix must not stop genuine mid-turn steering from working."""
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app._processing = True
            try:
                await app._route_submitted_text("actually, use plan B")
            finally:
                app._processing = False
            await pilot.pause()
            queued = app._take_steering(app.ryu.sessions.active.id)
            assert queued == ["actually, use plan B"], queued

    _run(scenario())


def test_other_commands_while_busy_are_refused_not_steered(tui_app):
    """A command that needs a turn is deferred while THIS project's turn runs.

    "Busy" is per project now, so the test has to put the session in flight —
    not just flip the app-wide flag. A turn in *another* project must not defer
    a command here (see test_command_runs_while_a_peer_project_is_busy).
    """
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            sid = app.ryu.sessions.active.id
            app._turns_in_flight.add(sid)
            app._processing = True
            try:
                await app._route_submitted_text("/credits")
            finally:
                app._turns_in_flight.discard(sid)
                app._processing = False
            await pilot.pause()
            assert not app._take_steering(app.ryu.sessions.active.id), "command leaked into steering"

    _run(scenario())


def test_orchestration_text_reaches_the_orchestrator_during_a_peer_turn(tui_app, monkeypatch):
    """Typing into the orchestration window while a *peer* works must not steer.

    The busier path is the likelier one: the orchestrator is being written to
    precisely when its fleet is busy. Checking ``_processing`` first meant those
    messages were folded into whichever project's turn happened to be running.
    """
    app = tui_app([])
    sent = []

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            monkeypatch.setattr(app, "_viewing_orchestration", lambda: True)
            monkeypatch.setattr(app, "_submit_to_orchestrator", lambda text: sent.append(text))
            app._processing = True
            try:
                await app._route_submitted_text("check on the fleet")
            finally:
                app._processing = False
            await pilot.pause()
            assert sent == ["check on the fleet"], sent
            assert not app._take_steering(app.ryu.sessions.active.id)

    _run(scenario())


# ---------------------------------------------------------------------------
# Commands are per-project, and a no-turn command is never deferred.
# ---------------------------------------------------------------------------


def test_help_answers_while_a_turn_is_running(tui_app):
    """`/help` in the orchestrator said "a turn is running" and queued nothing.

    It renders the command registry and needs no turn, but it sat behind the
    same gate as commands that do — so mid-turn it was refused, and the gate
    existed because the command worker was ``exclusive=True`` on the *turn*
    group, where entering it would have CANCELLED the live turn.
    """
    from ryu_ai import commands as cmdreg

    assert not cmdreg._INDEX["help"].needs_turn, "the fix relies on this declaration"

    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            sid = app.ryu.sessions.active.id
            app._turns_in_flight.add(sid)
            app._processing = True
            try:
                await app._route_submitted_text("/help")
            finally:
                app._turns_in_flight.discard(sid)
                app._processing = False
            await pilot.pause()
            painted = "\n".join(_conversation_texts(app))
            assert "slash commands" in painted, f"/help never rendered: {painted[:400]!r}"

    _run(scenario())


def test_command_runs_while_a_peer_project_is_busy(tui_app, monkeypatch):
    """Another project's turn is not this project's turn.

    ``_processing`` is app-wide, so it said "busy" for a command written to an
    idle project whenever any peer was working — refusing work exactly when the
    fleet pane is most useful.
    """
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            ran: list[str] = []
            monkeypatch.setattr(app, "_process_slash_command", lambda text: ran.append(text))
            app._turns_in_flight.add("some-other-project-session")
            app._processing = True
            try:
                await app._route_submitted_text("/credits")
            finally:
                app._turns_in_flight.discard("some-other-project-session")
                app._processing = False
            await pilot.pause()
            assert ran == ["/credits"], f"a peer's turn blocked this project: {ran}"

    _run(scenario())


def _seed_tasks(root: Path, task_id: str, title: str) -> None:
    tasks = root / ".ryu" / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / f"{task_id}.task").write_text(
        f"title: '{title}'\nstatus: pending\npriority: medium\natomic: false\n"
        "blocked_by: []\ndescription: 'seeded'\n"
    )


def test_task_panel_follows_the_visible_project_not_the_pinned_turn(tui_app, tmp_path):
    """Tasks belong to the project on screen; a turn in another one must not swap them.

    The panel read ``ryu.project_root``, which follows the *pinned* turn while
    one runs — so a build in project A redrew this pane with A's tasks while the
    user was looking at B. The root is also part of the change signature now, so
    two projects whose task sets look identical still re-render on a switch.
    """
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    _seed_tasks(alpha, "1", "alpha task")
    _seed_tasks(beta, "1", "beta task")
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            panel = app.query_one("#task-panel", tui.TaskPanel)
            app.ryu.sessions.active.project_root = str(beta)
            panel._signature = None
            panel.refresh_tasks()
            await pilot.pause()
            assert panel._tasks["1"]["title"] == "beta task"

            # A turn pinned to alpha: the pane must keep describing beta.
            origin = app.ryu.sessions.active
            app.ryu._pinned_session = origin
            try:
                app.ryu.sessions.active.project_root = str(alpha)
                app.ryu.sessions.active.project_root = str(beta)
            finally:
                app.ryu._pinned_session = None
            panel._signature = None
            panel.refresh_tasks()
            await pilot.pause()
            assert panel._tasks["1"]["title"] == "beta task"

    _run(scenario())


def test_task_panel_rerenders_when_only_the_root_changes(tui_app, tmp_path):
    """Identical task ids/titles in two projects must still trigger a redraw."""
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    _seed_tasks(alpha, "1", "shared title")
    _seed_tasks(beta, "1", "shared title")
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            panel = app.query_one("#task-panel", tui.TaskPanel)
            app.ryu.sessions.active.project_root = str(alpha)
            panel._signature = None
            panel.refresh_tasks()
            await pilot.pause()
            first = panel._signature
            app.ryu.sessions.active.project_root = str(beta)
            panel.refresh_tasks()
            await pilot.pause()
            assert panel._signature != first, "the root must be part of the refresh signature"

    _run(scenario())


def test_agent_pane_shows_only_the_visible_projects_agents(tui_app):
    """Dispatched workers belong to the project that dispatched them."""
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            panel = app.query_one("#agent-panel", tui.AgentPanel)
            root = str(app._project_root())
            snapshot = [
                {"id": "a1", "name": "mine", "parent_id": None, "depth": 1, "leader": False,
                 "status": "running", "iterations": 1, "project": root},
                {"id": "a2", "name": "theirs", "parent_id": None, "depth": 1, "leader": False,
                 "status": "running", "iterations": 1, "project": "/somewhere/else"},
                {"id": "a3", "name": "untagged", "parent_id": None, "depth": 1, "leader": False,
                 "status": "done", "iterations": 1},
            ]
            panel.refresh_agents(snapshot)
            await pilot.pause()
            shown = [row.agent_id for row in panel.query_one("#agent-list", tui.ListView).children
                     if getattr(row, "agent_id", None)]
            assert shown == ["a1", "a3"], "foreign agents, and untagged ones dropped, is wrong"

            # The last snapshot must be the FILTERED one, or a resize re-adds them.
            assert [a["id"] for a in panel._last_snapshot] == ["a1", "a3"]

    _run(scenario())


def test_finished_job_is_filed_under_the_project_that_spawned_it(tui_app, tmp_path):
    """A completion notice must land in its own project's transcript.

    The idle tick drained every queued notice into whatever conversation was
    open, so a build started in project A appeared in project B — the report the
    user reads as "this project's work finished" described another one.
    """
    app = tui_app([])

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            viewer = app.ryu.sessions.active
            other = app.ryu.new_session(name="elsewhere", project_root=str(tmp_path / "elsewhere"))
            assert app.ryu.sessions.active is viewer

            queued = [{
                "id": "job-1",
                "owner": None,
                "session": other.id,
                "text": "[BACKGROUND JOB COMPLETE] job-1 — exit 0, 1s elapsed\n  elsewhere-build",
            }]
            app.ryu.tool_executor._job_completions = list(queued)
            app._check_jobs()
            await pilot.pause()

            assert not viewer.scrollback, "the notice must not be filed in the visible project"
            assert any(
                "elsewhere-build" in (r.get("content") or "") for r in other.scrollback
            ), "the spawning project's transcript must receive it"
            assert "job-1" in app._shown_job_notices

    _run(scenario())
