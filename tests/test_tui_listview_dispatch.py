"""Regression tests: single-dispatch clicks and cheap poll ticks.

Two bugs, both user-visible as "the tab is slow and task selection is busted":

  1. DOUBLE DISPATCH. ``SafeListView`` overrode
     ``_on_list_item__child_clicked`` and called ``super()``. Textual's
     ``_get_dispatch_methods`` walks the entire MRO and invokes *every* class
     that defines the handler, so the base implementation ran twice and posted
     two ``Selected`` messages per click. Because task rows toggle, the second
     message immediately closed the task that the first had just opened — the
     view "flashed" and focus snapped back to the chat input.

  2. POLL-TICK COST. ``TaskPanel.refresh_tasks`` runs every 2s on the UI
     thread. It parsed every ``.task`` file with pure-Python YAML *before*
     comparing signatures, so the supposedly-cheap unchanged path cost ~25 ms
     with 30 tasks — a visible stutter while typing.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest
from textual.widgets import ContentSwitcher, ListView

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tui
from ryu_ai.sessions import Session
from ryu_ai.tasks import TaskManager


@pytest.fixture()
def task_project(tmp_path, monkeypatch):
    tasks = tmp_path / ".ryu" / "tasks"
    tasks.mkdir(parents=True)
    for i in range(1, 31):
        (tasks / f"{i}.task").write_text(
            f"title: 'Task {i}'\nstatus: pending\npriority: high\natomic: true\n"
            f"blocked_by: []\ndescription: '{'d' * 500}'\n"
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", tmp_path / ".ryu" / "tui_settings.json")
    return tmp_path


async def _test_click_dispatches_once(task_project, monkeypatch):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        lv = panel.query_one("#task-list", ListView)

        calls: list[str] = []
        original = tui.TaskPanel.toggle_detail

        def spy(self, task_id):
            calls.append(task_id)
            return original(self, task_id)

        monkeypatch.setattr(tui.TaskPanel, "toggle_detail", spy)

        await pilot.click(lv.children[0])
        await pilot.pause()
        await pilot.pause()

        assert calls == ["1"], f"click dispatched {len(calls)}x (double-dispatch): {calls}"


async def _test_click_opens_and_stays_open(task_project):
    """THE BUG: the task view flashed open then shut on a single click."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        lv = panel.query_one("#task-list", ListView)

        await pilot.click(lv.children[0])
        await pilot.pause()
        await pilot.pause()

        switcher = app.query_one("#center", ContentSwitcher)
        assert switcher.current == "task-view", "task view did not stay open after one click"
        assert panel._open_task_id == "1"
        assert app.query_one("#task-view", tui.TaskView).task_id == "1"


async def _test_second_click_closes(task_project):
    """Toggle semantics still hold: the *next* click closes."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        lv = panel.query_one("#task-list", ListView)

        await pilot.click(lv.children[0])
        await pilot.pause()
        assert app.query_one("#center", ContentSwitcher).current == "task-view"

        await pilot.click(lv.children[0])
        await pilot.pause()
        await pilot.pause()
        assert app.query_one("#center", ContentSwitcher).current == "conversation"
        assert panel._open_task_id is None


async def _test_click_other_row_swaps(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        lv = panel.query_one("#task-list", ListView)

        await pilot.click(lv.children[0])
        await pilot.pause()
        await pilot.click(lv.children[1])
        await pilot.pause()
        await pilot.pause()

        assert app.query_one("#center", ContentSwitcher).current == "task-view"
        assert app.query_one("#task-view", tui.TaskView).task_id == "2"


async def _test_stale_click_is_dropped(task_project):
    """The original SafeListView guard must survive the dispatch fix."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        lv = app.query_one("#task-list", ListView)
        from textual.widgets import ListItem

        orphan = ListItem()
        lv._on_list_item__child_clicked(ListItem._ChildClicked(orphan))
        await pilot.pause()


def test_unchanged_refresh_does_not_reparse(task_project, monkeypatch):
    """The steady-state path must not touch YAML at all."""
    panel = tui.TaskPanel()
    parses = {"n": 0}
    original = TaskManager.parse_task_file

    def counting_parse(self, path):
        parses["n"] += 1
        return original(self, path)

    monkeypatch.setattr(TaskManager, "parse_task_file", counting_parse)

    class _FakeList:
        index = None
        children: list = []

        def clear(self):
            pass

        def append(self, item):
            pass

        def __len__(self):
            return 0

    monkeypatch.setattr(
        tui.TaskPanel,
        "query_one",
        lambda self, *a, **k: _FakeList(),
    )
    monkeypatch.setattr(tui, "_pane_content_width", lambda w, fallback=34: 31)

    panel.refresh_tasks()
    first = parses["n"]
    assert first == 30, f"expected 30 parses on the cold path, got {first}"

    for _ in range(10):
        panel.refresh_tasks()
    assert parses["n"] == first, f"unchanged poll tick re-parsed {parses['n'] - first} task files"


def test_fingerprint_changes_when_task_changes(task_project):
    tm = TaskManager()
    before = tm.tasks_fingerprint()
    tm.get_tasks_dir().joinpath("1.task").write_text(
        "title: 'Renamed'\nstatus: complete\npriority: high\natomic: true\nblocked_by: []\ndescription: 'x'\n"
    )
    assert tm.tasks_fingerprint() != before, "fingerprint missed an edit"


def test_fingerprint_detects_new_and_removed(task_project):
    tm = TaskManager()
    before = tm.tasks_fingerprint()
    new = tm.get_tasks_dir() / "99.task"
    new.write_text("title: 'New'\nstatus: pending\ndescription: 'x'\n")
    added = tm.tasks_fingerprint()
    assert added != before
    new.unlink()
    assert tm.tasks_fingerprint() == before, "fingerprint missed a deletion"


def test_get_all_tasks_still_correct(task_project):
    tasks = TaskManager().get_all_tasks()
    assert len(tasks) == 30
    assert [t["id"] for t in tasks][:3] == ["1", "2", "3"]
    assert tasks[0]["title"] == "Task 1"
    assert len(tasks[0]["description"]) == 500


def test_malformed_task_still_recovers(task_project):
    """The C loader must not change the repair path's behaviour."""
    tm = TaskManager()
    bad = tm.get_tasks_dir() / "1.task"
    bad.write_text("title: 'Broken\nstatus: pending\ndescription: 'x'\n")
    task = tm.parse_task_file(bad)
    assert task["id"] == "1"
    assert task.get("status")


def test_session_summary_memoizes_token_count():
    calls = {"n": 0}

    def counting_estimate(messages):
        calls["n"] += 1
        return 123

    s = Session(id="0", name="main", context_mgr=None)
    s.messages = [{"role": "user", "content": "x" * 100} for _ in range(50)]

    assert s.summary(counting_estimate)["tokens"] == 123
    for _ in range(20):
        s.summary(counting_estimate)
    assert calls["n"] == 1, f"token estimate recomputed {calls['n']}x while idle"


def test_session_summary_recomputes_on_change():
    calls = {"n": 0}

    def counting_estimate(messages):
        calls["n"] += 1
        return len(messages)

    s = Session(id="0", name="main", context_mgr=None)
    s.messages = [{"role": "user", "content": "hi"}]
    assert s.summary(counting_estimate)["tokens"] == 1

    s.messages.append({"role": "assistant", "content": "yo"})
    assert s.summary(counting_estimate)["tokens"] == 2, "append not detected"

    s.messages[-1]["content"] = "yo, much longer output"
    s.summary(counting_estimate)
    assert calls["n"] == 3, "in-place mutation of the last message not detected"


def test_refresh_tasks_steady_state_is_fast(task_project, monkeypatch):
    """Guard the actual wall-clock budget of the 2s poll tick."""
    panel = tui.TaskPanel()

    class _FakeList:
        index = None
        children: list = []

        def clear(self):
            pass

        def append(self, item):
            pass

        def __len__(self):
            return 0

    monkeypatch.setattr(tui.TaskPanel, "query_one", lambda self, *a, **k: _FakeList())
    monkeypatch.setattr(tui, "_pane_content_width", lambda w, fallback=34: 31)

    panel.refresh_tasks()
    start = time.perf_counter()
    for _ in range(20):
        panel.refresh_tasks()
    per_call_ms = (time.perf_counter() - start) / 20 * 1000
    assert per_call_ms < 5.0, f"poll tick costs {per_call_ms:.2f} ms/call"


def test_click_dispatches_once(task_project, monkeypatch):
    asyncio.run(_test_click_dispatches_once(task_project, monkeypatch))


def test_click_opens_and_stays_open(task_project):
    asyncio.run(_test_click_opens_and_stays_open(task_project))


def test_second_click_closes(task_project):
    asyncio.run(_test_second_click_closes(task_project))


def test_click_other_row_swaps(task_project):
    asyncio.run(_test_click_other_row_swaps(task_project))


def test_stale_click_is_dropped(task_project):
    asyncio.run(_test_stale_click_is_dropped(task_project))


async def _test_refresh_updates_rows_in_place(task_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#task-panel", tui.TaskPanel)
        lv = panel.query_one("#task-list", ListView)
        before = list(lv.children)
        assert len(before) == 30
        (task_project / ".ryu" / "tasks" / "2.task").write_text(
            "title: 'Renamed'\nstatus: complete\npriority: high\natomic: true\nblocked_by: []\ndescription: 'x'\n"
        )
        (task_project / ".ryu" / "tasks" / "30.task").unlink()
        panel.refresh_tasks()
        await pilot.pause()
        after = list(lv.children)
        assert after == before[:29], "rows were rebuilt instead of reused"
        row = after[1]
        assert row.task_id == "2" and row.has_class("row-complete") and not row.has_class("row-pending")
        from textual.widgets import Label

        assert "Renamed" in str(row.query_one(Label).render())


def test_refresh_updates_rows_in_place(task_project):
    asyncio.run(_test_refresh_updates_rows_in_place(task_project))
