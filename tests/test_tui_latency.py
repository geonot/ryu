"""TUI interaction-cost regression: mounted widgets drive latency.

Textual walks every mounted widget when it dispatches an event and when it
relayouts, so keystroke latency and scroll cost scale with how many widgets are
live — not with how many are *visible*.

Measured in this harness (which itself floors around 64ms/keystroke, so only the
deltas are meaningful):

    settings view mounted at startup   117 ms/keystroke   156 widgets
    settings view mounted on demand     87 ms/keystroke    51 widgets

The settings view is a hundred-odd widgets for a key most sessions never press.
Eagerly mounting it taxed every keystroke in the app. These tests pin that it is
mounted on first Ctrl+, and that the default DOM stays small enough that an
eager mount cannot creep back in unnoticed.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("textual")
tui = pytest.importorskip("tui")

from textual.css.query import NoMatches

from ryu_ai.core import Ryu  # noqa: E402

from .eval.conftest import make_eval_ryu  # noqa: E402


@pytest.fixture
def app(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setenv("HOME", str(chdir_tmp))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", chdir_tmp / ".ryu" / "tui_settings.json")
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = make_eval_ryu(base_config, [{"content": [{"type": "text", "text": "x"}]}])
    monkeypatch.setattr(tui, "Ryu", lambda *a, **k: ryu)
    return tui.RyuTUI()


def _run(coro):
    return asyncio.run(coro)


def test_settings_view_is_not_mounted_at_startup(app):
    """104 widgets nobody is looking at must not be in every event walk."""

    async def scenario():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            with pytest.raises(NoMatches):
                app.query_one("#settings-view")

    _run(scenario())


def test_settings_view_mounts_on_first_open(app):
    async def scenario():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.action_open_settings()
            await pilot.pause()
            view = app.query_one("#settings-view", tui.SettingsView)
            assert view is not None
            assert app.query_one("#center", tui.ContentSwitcher).current == "settings-view"
            # Fully composed, not an empty shell.
            assert len(list(view.walk_children())) > 50
            view.query_one("#font-family-input")
            view.query_one("#model-radio")

    _run(scenario())


def test_settings_toggle_still_closes_after_lazy_mount(app):
    """Toggling must work on the second press, not just the first."""

    async def scenario():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.action_open_settings()
            await pilot.pause()
            app.action_open_settings()
            await pilot.pause()
            assert app.query_one("#center", tui.ContentSwitcher).current == "conversation"

    _run(scenario())


def test_repeated_opens_do_not_accumulate_settings_views(app):
    """Lazy mounting must be idempotent, or every Ctrl+, adds another 104 widgets."""

    async def scenario():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            for _ in range(3):
                app.action_open_settings()
                await pilot.pause()
                app.action_open_settings()
                await pilot.pause()
            assert len(app.query(tui.SettingsView)) == 1

    _run(scenario())


def test_startup_widget_count_stays_bounded(app):
    """A ceiling on the default DOM, so an eager mount cannot creep back in."""

    async def scenario():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            n = len(list(app.screen.walk_children()))
            assert n < 80, (
                f"{n} widgets mounted at startup — something large is mounted eagerly; "
                "every extra widget taxes every keystroke and every scroll"
            )

    _run(scenario())
