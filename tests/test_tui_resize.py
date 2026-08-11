"""Regression tests: right-column panes must reflow their content on resize.

Bug fixed here: widening/narrowing the right column changed the pane geometry
but not the *text* inside it, because
  1. row labels truncated at hard-coded constants ([:26], [:16], [:18]),
  2. refresh_tasks/refresh_agents early-returned on an unchanged signature that
     did not include the width, so a resize never rebuilt the rows, and
  3. _apply_right_width never told the panes to re-render.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from textual.widgets import ListView

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tui


def _row_text(item) -> str:
    label = item.children[0]
    return str(getattr(label, "_content", None) or label.render())


def _rows(panel, list_id: str) -> list[str]:
    return [_row_text(it) for it in panel.query_one(list_id, ListView).children]


@pytest.fixture()
def task_project(tmp_path, monkeypatch):
    """A cwd with one long-titled task and an isolated HOME for settings."""
    tasks = tmp_path / ".ryu" / "tasks"
    tasks.mkdir(parents=True)
    (tasks / "1.task").write_text(
        "title: 'Implement the extremely long task title that should reflow'\n"
        "status: pending\npriority: high\natomic: true\nblocked_by: []\n"
        "description: 'A fairly long description that needs to soft wrap across "
        "the pane width whenever the right column is resized by the user.'\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", tmp_path / ".ryu" / "tui_settings.json")
    return tmp_path


def test_ellipsize_only_truncates_when_needed():
    assert tui._ellipsize("short", 40) == "short"
    assert tui._ellipsize("exactfit12", 10) == "exactfit12"
    assert tui._ellipsize("abcdefghij", 5) == "abcd…"
    assert tui._ellipsize("xyz", 1) == "…"
    assert tui._ellipsize("abc", 0) == ""


async def _test_task_rows_reflow_on_resize(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)

        app._right_width = 30
        app._apply_right_width()
        await pilot.pause()
        await pilot.pause()
        narrow = _rows(panel, "#task-list")

        app._right_width = 70
        app._apply_right_width()
        await pilot.pause()
        await pilot.pause()
        wide = _rows(panel, "#task-list")

        assert narrow != wide, "rows did not re-render after widening"
        assert "…" in narrow[0], "narrow row should be ellipsized"
        assert len(wide[0]) > len(narrow[0]), "wide row should show more text"


async def _test_task_detail_opens_in_center_pane(task_project):
    """Task detail lives in the CENTER pane now, so it is immune to right-column
    width changes — that is the whole point of moving it out of the 34-cell pane."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)

        panel.show_detail("1")
        await pilot.pause()

        switcher = app.query_one("#center", tui.ContentSwitcher)
        assert switcher.current == "task-view", "selecting a task did not open the center view"

        view = app.query_one("#task-view", tui.TaskView)
        assert view.task_id == "1"
        # Full description, not the old 400-char truncation.
        assert "description" in view.text

        # Narrowing the right column must not disturb the center task view.
        text_before = view.text
        app._right_width = 26
        app._apply_right_width()
        await pilot.pause()
        await pilot.pause()
        assert view.text == text_before, "center task view should not depend on pane width"


async def _test_agent_rows_reflow_on_resize(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#agent-panel", tui.AgentPanel)
        snapshot = [{
            "id": "a1", "name": "refactor-context-manager",
            "status": "running", "iterations": 3, "depth": 1, "leader": False,
        }]
        sessions = [{
            "id": "0", "name": "main coordination session",
            "active": True, "messages": 12, "main": True,
        }]

        app._right_width = 28
        app._apply_right_width()
        panel.refresh_agents(snapshot, sessions)
        await pilot.pause()
        await pilot.pause()
        narrow = _rows(panel, "#agent-list")

        app._right_width = 76
        app._apply_right_width()
        await pilot.pause()
        await pilot.pause()
        wide = _rows(panel, "#agent-list")

        assert narrow != wide, "agent rows did not re-render after widening"
        assert any("…" in row for row in narrow)
        assert len(wide[-1]) > len(narrow[-1])


async def _test_resize_keys_clamp_and_persist(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 45)) as pilot:
        await pilot.pause()
        start = app._right_width

        await pilot.press("f5")
        await pilot.pause()
        assert app._right_width == start - app._RIGHT_STEP

        await pilot.press("f6")
        await pilot.pause()
        assert app._right_width == start

        for _ in range(40):
            app.action_widen_right()
        assert app._right_width == app._RIGHT_MAX_WIDTH
        for _ in range(60):
            app.action_narrow_right()
        assert app._right_width == app._RIGHT_MIN_WIDTH

        saved = json.loads(tui._SETTINGS_PATH.read_text())
        assert saved["right_width"] == app._RIGHT_MIN_WIDTH


def test_task_rows_reflow_on_resize(task_project):
    asyncio.run(_test_task_rows_reflow_on_resize(task_project))


def test_task_detail_opens_in_center_pane(task_project):
    asyncio.run(_test_task_detail_opens_in_center_pane(task_project))


def test_agent_rows_reflow_on_resize(task_project):
    asyncio.run(_test_agent_rows_reflow_on_resize(task_project))


def test_resize_keys_clamp_and_persist(task_project):
    asyncio.run(_test_resize_keys_clamp_and_persist(task_project))


# ── right-column rail (minimise / restore) ────────────────────────────────


async def _test_collapsing_last_pane_enters_rail(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 45)) as pilot:
        await pilot.pause()
        assert not app._rail
        for pane in app._PANE_ORDER[:-1]:
            app.toggle_right_pane(pane)
            await pilot.pause()
            assert not app._rail, "railed too early"
        app.toggle_right_pane(app._PANE_ORDER[-1])
        await pilot.pause()
        assert app._rail, "collapsing the last pane should minimise the column"
        column = app.query_one("#right-panels")
        assert column.outer_size.width == app._RAIL_WIDTH

        # Header labels go vertical in rail mode.
        header = app.query_one("#task-panel", tui.TaskPanel).query_one(tui.PaneHeader)
        assert "\n" in header._label_text()


async def _test_rail_toggle_key_roundtrips(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 45)) as pilot:
        await pilot.pause()
        width = app._right_width

        await pilot.press("f9")
        await pilot.pause()
        assert app._rail
        assert app.query_one("#right-panels").outer_size.width == app._RAIL_WIDTH

        await pilot.press("f9")
        await pilot.pause()
        assert not app._rail
        assert app._right_width == width, "restoring must keep the chosen width"
        assert app.query_one("#right-panels").outer_size.width == width
        assert not any(app._collapsed_panes.values()), "panes should come back open"


async def _test_rail_click_opens_single_pane(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 45)) as pilot:
        await pilot.pause()
        app.enter_rail()
        await pilot.pause()
        app.toggle_right_pane("agent-panel")
        await pilot.pause()
        assert not app._rail
        assert app._collapsed_panes["agent-panel"] is False
        assert app._collapsed_panes["files-panel"] is True
        assert app._collapsed_panes["task-panel"] is True


async def _test_narrow_past_minimum_rails(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 45)) as pilot:
        await pilot.pause()
        for _ in range(60):
            app.action_narrow_right()
        await pilot.pause()
        assert app._right_width == app._RIGHT_MIN_WIDTH
        assert app._rail
        app.action_widen_right()
        await pilot.pause()
        assert not app._rail


def test_collapsing_last_pane_enters_rail(task_project):
    asyncio.run(_test_collapsing_last_pane_enters_rail(task_project))


def test_rail_toggle_key_roundtrips(task_project):
    asyncio.run(_test_rail_toggle_key_roundtrips(task_project))


def test_rail_click_opens_single_pane(task_project):
    asyncio.run(_test_rail_click_opens_single_pane(task_project))


def test_narrow_past_minimum_rails(task_project):
    asyncio.run(_test_narrow_past_minimum_rails(task_project))


async def _test_auto_rail_follows_terminal_width(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert not app._rail

        await pilot.resize_terminal(70, 30)
        await pilot.pause()
        assert app._rail and app._auto_rail, "narrow terminal should auto-rail"

        await pilot.resize_terminal(120, 30)
        await pilot.pause()
        assert not app._rail, "widening should restore an auto-railed column"
        assert app._right_width == 34

        # An explicit user rail must NOT be undone by a later resize.
        app.action_toggle_right_column()
        await pilot.pause()
        await pilot.resize_terminal(160, 30)
        await pilot.pause()
        assert app._rail, "user-requested rail must be sticky"


def test_auto_rail_follows_terminal_width(task_project):
    asyncio.run(_test_auto_rail_follows_terminal_width(task_project))
