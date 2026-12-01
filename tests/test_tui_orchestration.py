"""`/orchestrate` in the TUI: switch to the orchestrator, send it the rest.

Driven through the real app, asserting what is visible: the active session,
the task pane's root, and whether a turn was started for the orchestrator.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("textual")
tui = pytest.importorskip("tui")

from ryu_ai import projects  # noqa: E402
from ryu_ai.config import MODEL_ALIASES  # noqa: E402


@pytest.fixture()
def app_env(tmp_path, monkeypatch):
    """Hermetic HOME + project so constructing a real RyuTUI is safe."""
    saved = {k: dict(v) for k, v in MODEL_ALIASES.items()}
    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\nproject_name: orch\n"
    )
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(projects, "_root", lambda: home / ".ryu")
    monkeypatch.setattr(tui, "_SETTINGS_PATH", home / ".ryu" / "tui_settings.json")
    try:
        yield work
    finally:
        MODEL_ALIASES.clear()
        MODEL_ALIASES.update(saved)


async def _bare_switches_the_whole_terminal(app_env):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        before = app.ryu.sessions.active
        app.post_message(tui.ChatInput.Submitted("/orchestrate"))
        await pilot.pause()
        space = (Path(app_env).parent / "home" / ".ryu" / "orchestration").resolve()
        assert app.ryu.sessions.active is not before
        assert Path(app._project_root()) == space
        assert Path(app.query_one("#nav-tree", tui.NavTree).path).resolve() == space
        assert Path(app.query_one("#task-panel", tui.TaskPanel)._task_root()).resolve() == space
        assert app.query_one("#center", tui.ContentSwitcher).current == "conversation"


async def _trailing_text_is_sent_to_the_orchestrator(app_env, monkeypatch):
    app = tui.RyuTUI()
    sent = []
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        monkeypatch.setattr(app, "_process_message", lambda text, session=None, claimed=False: sent.append((text, session)))
        app._handle_orchestrate_command("plan the release")
        await pilot.pause()
        orch = app.ryu.orchestrator_session()
        assert orch is app.ryu.sessions.active
        assert sent == [("plan the release", orch)]


def test_bare_switches_the_whole_terminal(app_env):
    asyncio.run(_bare_switches_the_whole_terminal(app_env))


def test_trailing_text_is_sent_to_the_orchestrator(app_env, monkeypatch):
    asyncio.run(_trailing_text_is_sent_to_the_orchestrator(app_env, monkeypatch))
