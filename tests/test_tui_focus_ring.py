"""Regression tests: Tab cycles PANES, not conversation blocks.

The bug: MessageBlock / ToolOutput / SummaryCard all subclass TextArea, which
is focusable by default. Textual's stock Tab handling walks every focusable
widget in DOM order, so in a long session Tab crawled through hundreds of chat
blocks one at a time ("tabbing lags") before ever reaching a real pane.

The fix is an explicit focus ring (RyuTUI._focus_ring):

    chat input -> [main pane, ONLY if it holds an open file] -> file tree
               -> tasks -> agent sessions -> wrap

Also covered: startup no longer replays history (that was the other half of the
slowness), and Tab still performs slash-command completion in the chat input.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from textual.widgets import ContentSwitcher

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tui


@pytest.fixture()
def project(tmp_path, monkeypatch):
    # These tests exercise app.ryu, so a real Ryu must construct. Config comes
    # from $HOME/.ryu/config.yml; point HOME at the tmp dir and write a minimal
    # one with a backend that needs no network at import time.
    #
    # POLLUTION GUARD: OpenRouterBackend.__init__ *globally* replaces
    # MODEL_ALIASES["openrouter"] from its on-disk model registry. That is
    # process-wide state, so without this snapshot/restore, merely constructing
    # a Ryu here breaks unrelated later tests (e.g. the fable-alias assertions
    # in test_slash_dispatch.py) depending on file order.
    from ryu_ai.config import MODEL_ALIASES
    saved_aliases = {k: dict(v) for k, v in MODEL_ALIASES.items()}

    home_cfg = tmp_path / ".ryu"
    home_cfg.mkdir(parents=True, exist_ok=True)
    (home_cfg / "config.yml").write_text(
        "backend: openrouter\n"
        "model: test-model\n"
        "openrouter_api_key: test-key\n"
        "project_name: focus-ring-test\n"
    )
    (tmp_path / "sample.py").write_text("print('hello')\n")
    tasks = tmp_path / ".ryu" / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / "1.task").write_text(
        "title: 'A task'\nstatus: pending\npriority: high\natomic: true\n"
        "blocked_by: []\ndescription: 'something'\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", tmp_path / ".ryu" / "tui_settings.json")
    try:
        yield tmp_path
    finally:
        MODEL_ALIASES.clear()
        MODEL_ALIASES.update(saved_aliases)


def _ring_ids(app) -> list[str]:
    return [w.id or type(w).__name__ for w in app._focus_ring()]


# ── the ring contents ─────────────────────────────────────────────────────


async def _test_chat_content_is_not_a_tab_stop(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        # Populate the conversation with many focusable-by-default blocks.
        for i in range(30):
            app._add_message(f"message {i}", "assistant")
        await pilot.pause()

        ring = app._focus_ring()
        assert not any(isinstance(w, tui.MessageBlock) for w in ring), (
            "conversation blocks must never be tab stops"
        )
        # Chat input, then the three right-column panes. No main pane: the
        # center is showing conversation content.
        assert _ring_ids(app) == ["user-input", "nav-tree", "task-list", "agent-list"]


async def _test_tab_cycles_panes_in_order(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        for i in range(20):
            app._add_message(f"m{i}", "assistant")
        await pilot.pause()

        app.query_one("#user-input", tui.ChatInput).focus()
        await pilot.pause()

        seen = []
        for _ in range(4):
            await pilot.press("tab")
            await pilot.pause()
            seen.append(app.focused.id)
        # One full lap: files -> tasks -> agents -> back to the input.
        assert seen == ["nav-tree", "task-list", "agent-list", "user-input"]


async def _test_shift_tab_reverses(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.query_one("#user-input", tui.ChatInput).focus()
        await pilot.pause()
        await pilot.press("shift+tab")
        await pilot.pause()
        # Backwards from the input wraps to the last pane in the ring.
        assert app.focused.id == "agent-list"


async def _test_open_file_joins_the_ring(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        editor = app.query_one("#editor", tui.FileEditorPanel)
        editor.load(project / "sample.py")
        await pilot.pause()
        assert app.query_one("#center", ContentSwitcher).current == "editor"

        ring = app._focus_ring()
        # The editor's text area is now the second stop, right after the input.
        assert isinstance(ring[1], tui.EditorArea)

        app.query_one("#user-input", tui.ChatInput).focus()
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert isinstance(app.focused, tui.EditorArea)


async def _test_collapsed_panes_are_skipped(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._collapsed_panes["task-panel"] = True
        app._apply_pane_collapse("task-panel")
        await pilot.pause()
        assert "task-list" not in _ring_ids(app)


async def _test_railed_column_leaves_only_the_input(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.enter_rail()
        await pilot.pause()
        assert _ring_ids(app) == ["user-input"]
        # Tab must not crash or move focus when the ring has one element.
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused.id == "user-input"


# ── Tab still completes slash commands ────────────────────────────────────


async def _test_tab_completes_slash_command(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        chat = app.query_one("#user-input", tui.ChatInput)
        chat.focus()
        chat.text = "/conv"
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        # Completion ran instead of moving focus.
        assert app.focused is chat
        assert chat.text.startswith("/conv")
        assert chat.text != "/conv"


async def _test_tab_moves_focus_when_not_a_slash_command(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        chat = app.query_one("#user-input", tui.ChatInput)
        chat.focus()
        chat.text = "regular text"
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused.id == "nav-tree"


# ── startup does not replay history ───────────────────────────────────────


async def _test_startup_starts_fresh(project):
    """A saved conversation must NOT be replayed into a new run."""
    convs = project / ".ryu" / "conversations"
    convs.mkdir(parents=True, exist_ok=True)
    (convs / "1.json").write_text(json.dumps({
        "meta": {"id": "1", "created_at": "2024-01-01T00:00:00+00:00",
                 "updated_at": "2024-01-01T00:00:00+00:00", "summary": "old"},
        "messages": [{"role": "user", "content": "ancient history"}],
        "scrollback": [{"kind": "message", "role": "user", "content": "ancient history"}],
    }))
    (convs / "index.json").write_text(json.dumps({"version": 1, "conversations": [
        {"id": "1", "created_at": "2024-01-01T00:00:00+00:00",
         "updated_at": "2024-01-01T00:00:00+00:00", "summary": "old",
         "name": "", "message_count": 1, "tokens": 5, "session_name": "main"},
    ]}))

    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert app.ryu.messages == []
        assert app._scrollback() == []
        # ...but the archive is still reachable.
        assert [m.id for m in app.ryu.conversations.list()] == ["1"]


async def _test_restore_brings_back_both_halves(project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.ryu.messages.append(
            {"role": "user", "content": [{"type": "text", "text": "work in progress"}]}
        )
        app._add_message("work in progress", "user")
        await pilot.pause()
        cid = app.ryu.save_conversation(name="wip")
        assert cid is not None

        # Simulate moving on to something else.
        app.ryu.messages = []
        app.ryu.sessions.active.scrollback = []
        app.ryu._active_conversation_id = None
        app._rebuild_conversation()
        await pilot.pause()

        app._restore_conversation(cid)
        await pilot.pause()
        assert len(app.ryu.messages) == 1
        assert app._scrollback()[0]["content"] == "work in progress"
        assert app.query_one("#center", ContentSwitcher).current == "conversation"


async def _test_restore_archives_current_work_first(project):
    """Restoring must never silently discard the live conversation."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.ryu.messages.append({"role": "user", "content": "first thread"})
        first = app.ryu.save_conversation(name="first")

        app.ryu.messages = [{"role": "user", "content": "second thread"}]
        app.ryu._active_conversation_id = None
        await pilot.pause()

        app._restore_conversation(first)
        await pilot.pause()
        summaries = [m.summary for m in app.ryu.conversations.list()]
        assert "second thread" in summaries, "unsaved work was lost on restore"


async def _test_legacy_scrollback_is_migrated(project):
    legacy = project / ".ryu" / "scrollback"
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / "session_0.json").write_text(json.dumps({
        "name": "main",
        "records": [{"kind": "message", "role": "user", "content": "from the old world"}],
    }))
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        await pilot.pause()
        entries = app.ryu.conversations.list()
        assert len(entries) == 1
        assert entries[0].name == "imported history"
        # It is archived, NOT loaded into the live session.
        assert app.ryu.messages == []


# ── sync wrappers ─────────────────────────────────────────────────────────


def test_chat_content_is_not_a_tab_stop(project):
    asyncio.run(_test_chat_content_is_not_a_tab_stop(project))


def test_tab_cycles_panes_in_order(project):
    asyncio.run(_test_tab_cycles_panes_in_order(project))


def test_shift_tab_reverses(project):
    asyncio.run(_test_shift_tab_reverses(project))


def test_open_file_joins_the_ring(project):
    asyncio.run(_test_open_file_joins_the_ring(project))


def test_collapsed_panes_are_skipped(project):
    asyncio.run(_test_collapsed_panes_are_skipped(project))


def test_railed_column_leaves_only_the_input(project):
    asyncio.run(_test_railed_column_leaves_only_the_input(project))


def test_tab_completes_slash_command(project):
    asyncio.run(_test_tab_completes_slash_command(project))


def test_tab_moves_focus_when_not_a_slash_command(project):
    asyncio.run(_test_tab_moves_focus_when_not_a_slash_command(project))


def test_startup_starts_fresh(project):
    asyncio.run(_test_startup_starts_fresh(project))


def test_restore_brings_back_both_halves(project):
    asyncio.run(_test_restore_brings_back_both_halves(project))


def test_restore_archives_current_work_first(project):
    asyncio.run(_test_restore_archives_current_work_first(project))


def test_legacy_scrollback_is_migrated(project):
    asyncio.run(_test_legacy_scrollback_is_migrated(project))
