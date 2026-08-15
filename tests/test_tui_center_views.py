"""Regression tests: tasks and settings render in the CENTER pane.

Bugs/changes covered here:
  1. Expanding a task in the right column never closed reliably — the inline
     ``#task-detail`` block was toggled by re-selecting the row, but any other
     interaction left it stuck open, and Esc only worked from some views.
  2. Task detail was truncated to 400 chars to fit a ~34-cell column.
  3. Settings lived in a ModalScreen whose 90%-height cap could push the Save
     button off-screen on short terminals.
  4. Only 2 of the 4 persisted settings (font_family, font_size) had any UI;
     right_width and right_rail were hotkey-only and undiscoverable.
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

LONG_DESC = "D" * 2000


@pytest.fixture()
def task_project(tmp_path, monkeypatch):
    tasks = tmp_path / ".ryu" / "tasks"
    tasks.mkdir(parents=True)
    (tasks / "1.task").write_text(
        "title: 'First task'\nstatus: pending\npriority: high\natomic: true\n"
        f"blocked_by: []\ndescription: '{LONG_DESC}'\n"
    )
    (tasks / "2.task").write_text(
        "title: 'Second task'\nstatus: complete\npriority: low\natomic: true\n"
        "blocked_by: []\ndescription: 'Second description'\nresult: 'all done'\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", tmp_path / ".ryu" / "tui_settings.json")
    return tmp_path


def _current(app) -> str:
    return app.query_one("#center", ContentSwitcher).current


# ── tasks open in the main panel ──────────────────────────────────────────────


async def _test_task_opens_and_closes(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)

        # Open.
        panel.toggle_detail("1")
        await pilot.pause()
        assert _current(app) == "task-view"
        assert app.query_one("#task-view", tui.TaskView).task_id == "1"

        # THE BUG: re-selecting the open task must close it.
        panel.toggle_detail("1")
        await pilot.pause()
        assert _current(app) == "conversation", "re-selecting an open task did not close it"
        assert panel._open_task_id is None


async def _test_esc_closes_task_view(task_project):
    """Esc must both leave the view AND clear the open marker, or the next
    click on that row would toggle *shut* instead of opening."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)

        panel.toggle_detail("1")
        await pilot.pause()
        assert _current(app) == "task-view"

        app.action_show_conversation()
        await pilot.pause()
        assert _current(app) == "conversation"
        assert panel._open_task_id is None

        # Selecting the same row again re-opens (does not toggle shut).
        panel.toggle_detail("1")
        await pilot.pause()
        assert _current(app) == "task-view", "row went dead after Esc"


async def _test_reselect_while_hidden_reveals(task_project):
    """If the task view is open but hidden behind another view, selecting the
    same row should REVEAL it, not close it (which would look like a no-op)."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)

        panel.toggle_detail("1")
        await pilot.pause()
        # Switch away without clearing _open_task_id.
        app._show_view("editor")
        await pilot.pause()

        panel.toggle_detail("1")
        await pilot.pause()
        assert _current(app) == "task-view", "re-select while hidden should reveal"


async def _test_switching_tasks_swaps_content(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        view = app.query_one("#task-view", tui.TaskView)

        panel.toggle_detail("1")
        await pilot.pause()
        assert "First task" in view.text

        panel.toggle_detail("2")
        await pilot.pause()
        assert _current(app) == "task-view"
        assert view.task_id == "2"
        assert "Second task" in view.text
        assert "all done" in view.text, "result section missing"


async def _test_full_description_not_truncated(task_project):
    """The center pane exists precisely so descriptions are not cut to 400."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.query_one("#task-panel", tui.TaskPanel).toggle_detail("1")
        await pilot.pause()
        view = app.query_one("#task-view", tui.TaskView)
        assert LONG_DESC in view.text, "description was truncated"


async def _test_open_row_is_marked_active(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        panel.toggle_detail("1")
        await pilot.pause()

        rows = {it.task_id: it for it in panel.query_one("#task-list").children}
        assert rows["1"].has_class("row-active")
        assert not rows["2"].has_class("row-active")


# ── settings render in the main pane ──────────────────────────────────────────


async def _test_settings_open_toggle_in_center(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()

        app.action_open_settings()
        await pilot.pause()
        assert _current(app) == "settings-view", "settings did not open in the center pane"

        # Same key toggles it away (matches ctrl+e for the editor).
        app.action_open_settings()
        await pilot.pause()
        assert _current(app) == "conversation"


async def _test_all_settings_present(task_project):
    """Every persisted key must have a control in the view."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.action_open_settings()
        await pilot.pause()

        view = app.query_one("#settings-view", tui.SettingsView)
        assert set(view.collect()) == {
            "font_family", "font_size", "right_width", "right_rail",
            "model", "tool_set",
        }
        # And each has a real widget backing it.
        view.query_one("#font-family-input")
        view.query_one("#font-size-radio")
        view.query_one("#width-value")
        view.query_one("#rail-checkbox")
        view.query_one("#model-radio")
        view.query_one("#toolset-radio")


async def _test_settings_save_persists_all_keys(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.action_open_settings()
        await pilot.pause()

        view = app.query_one("#settings-view", tui.SettingsView)
        view._font_size = "xl"
        view._model = "sonnet"
        view._tool_set = "min"
        view._nudge_width(tui.RyuTUI._RIGHT_STEP)
        expected_width = view._right_width
        view.action_save_settings()
        await pilot.pause()

        saved = json.loads((task_project / ".ryu" / "tui_settings.json").read_text())
        assert saved["font_size"] == "xl"
        assert saved["right_width"] == expected_width
        assert "right_rail" in saved and "font_family" in saved
        assert saved["model"] == "sonnet"
        assert saved["tool_set"] == "min"
        assert app._right_width == expected_width


async def _test_settings_cancel_reverts_live_layout(task_project):
    """Width applies live for feedback, so Cancel must put it back."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        original = app._right_width

        app.action_open_settings()
        await pilot.pause()
        view = app.query_one("#settings-view", tui.SettingsView)

        view._nudge_width(tui.RyuTUI._RIGHT_STEP)
        await pilot.pause()
        assert app._right_width != original, "width should apply live"

        view.action_dismiss_settings()
        await pilot.pause()
        assert app._right_width == original, "Cancel did not revert the width"
        assert _current(app) == "conversation"


async def _test_settings_resync_after_hotkey_change(task_project):
    """Hotkeys can change width while the view is mounted-but-hidden; reopening
    must show live values, or Save would silently revert them."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()

        app.action_open_settings()
        await pilot.pause()
        app.action_show_conversation()
        await pilot.pause()

        app.action_widen_right()
        await pilot.pause()
        live_width = app._right_width

        app.action_open_settings()
        await pilot.pause()
        view = app.query_one("#settings-view", tui.SettingsView)
        assert view.collect()["right_width"] == live_width

        view.action_save_settings()
        await pilot.pause()
        assert app._right_width == live_width, "Save clobbered the hotkey width"


async def _test_width_clamped_at_bounds(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app.action_open_settings()
        await pilot.pause()
        view = app.query_one("#settings-view", tui.SettingsView)

        for _ in range(50):
            view._nudge_width(tui.RyuTUI._RIGHT_STEP)
        assert view._right_width <= tui.RyuTUI._RIGHT_MAX_WIDTH

        for _ in range(50):
            view._nudge_width(-tui.RyuTUI._RIGHT_STEP)
        assert view._right_width >= tui.RyuTUI._RIGHT_MIN_WIDTH


# ── sync wrappers ─────────────────────────────────────────────────────────────


def test_task_opens_and_closes(task_project):
    asyncio.run(_test_task_opens_and_closes(task_project))


def test_esc_closes_task_view(task_project):
    asyncio.run(_test_esc_closes_task_view(task_project))


def test_reselect_while_hidden_reveals(task_project):
    asyncio.run(_test_reselect_while_hidden_reveals(task_project))


def test_switching_tasks_swaps_content(task_project):
    asyncio.run(_test_switching_tasks_swaps_content(task_project))


def test_full_description_not_truncated(task_project):
    asyncio.run(_test_full_description_not_truncated(task_project))


def test_open_row_is_marked_active(task_project):
    asyncio.run(_test_open_row_is_marked_active(task_project))


def test_settings_open_toggle_in_center(task_project):
    asyncio.run(_test_settings_open_toggle_in_center(task_project))


def test_all_settings_present(task_project):
    asyncio.run(_test_all_settings_present(task_project))


def test_settings_save_persists_all_keys(task_project):
    asyncio.run(_test_settings_save_persists_all_keys(task_project))


def test_settings_cancel_reverts_live_layout(task_project):
    asyncio.run(_test_settings_cancel_reverts_live_layout(task_project))


def test_settings_resync_after_hotkey_change(task_project):
    asyncio.run(_test_settings_resync_after_hotkey_change(task_project))


def test_width_clamped_at_bounds(task_project):
    asyncio.run(_test_width_clamped_at_bounds(task_project))
