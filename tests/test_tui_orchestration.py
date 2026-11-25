"""The orchestration center pane: does `/orchestrate` actually open it?

The wiring is the part that rots silently. A view can exist, be styled, and be
mounted in the ContentSwitcher while `/orchestrate` still drops a wall of text
into the conversation and never reveals it — which is exactly the bug this file
exists to prevent. Each test drives the real app through a pilot and asserts the
*visible* pane, not just that a class exists.

The workflow files are real; command steps are `sys.executable -c` so nothing
depends on a shell builtin being present.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("textual")
tui = pytest.importorskip("tui")

from ryu_ai import projects  # noqa: E402
from ryu_ai.config import MODEL_ALIASES  # noqa: E402

PY = sys.executable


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


def _write(work: Path, name: str, text: str) -> None:
    directory = work / ".ryu" / "workflows"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.yaml").write_text(text)


def _current(app) -> str:
    return app.query_one("#center", tui.ContentSwitcher).current


async def _bare_opens_the_view(app_env):
    _write(
        app_env,
        "release",
        f"steps:\n  - name: build\n    command: ['{PY}', '-c', 'pass']\n",
    )
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert _current(app) == "conversation"
        app._handle_orchestrate_command("")
        await pilot.pause()
        assert _current(app) == "orchestration-view"
        text = app.query_one("#orchestration-view", tui.OrchestrationView).text
        assert "release" in text, "the view did not list the workflow file"


async def _check_shows_the_plan(app_env):
    _write(
        app_env,
        "release",
        f"steps:\n  - name: build\n    command: ['{PY}', '-c', 'pass']\n"
        "  - name: ship\n    project: alpha\n    prompt: 'go'\n    depends_on: [build]\n",
    )
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._handle_orchestrate_command("check release")
        await pilot.pause()
        assert _current(app) == "orchestration-view"
        view = app.query_one("#orchestration-view", tui.OrchestrationView)
        assert "plan · release" in view.text
        assert "ship" in view.text and "dispatch" in view.text
        assert "after build" in view.text


async def _show_sets_the_workflow_name(app_env):
    _write(app_env, "one", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._handle_orchestrate_command("show one")
        await pilot.pause()
        assert app.query_one("#orchestration-view", tui.OrchestrationView).workflow_name == "one"


async def _esc_returns_to_conversation(app_env):
    _write(app_env, "one", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._handle_orchestrate_command("")
        await pilot.pause()
        assert _current(app) == "orchestration-view"
        app.action_show_conversation()
        await pilot.pause()
        assert _current(app) == "conversation"


async def _slash_line_opens_the_view(app_env):
    """Through the real submit path, not a direct handler call."""
    _write(app_env, "one", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        inp = app.query_one("#user-input", tui.ChatInput)
        inp.text = "/orchestrate"
        app.post_message(tui.ChatInput.Submitted("/orchestrate"))
        await pilot.pause()
        assert _current(app) == "orchestration-view", "/orchestrate did not open the pane"


async def _alias_opens_the_view(app_env):
    _write(app_env, "one", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._handle_orchestrate_command("wf")  # alias resolves, arg passes through
        await pilot.pause()
        assert _current(app) == "orchestration-view"


async def _invalid_workflow_renders_an_error_in_the_view(app_env):
    _write(app_env, "broken", "steps:\n  - name: a\n    command: ['true']\n    depends_on: [ghost]\n")
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._handle_orchestrate_command("check broken")
        await pilot.pause()
        view = app.query_one("#orchestration-view", tui.OrchestrationView)
        assert "error" in view.text.lower(), "an invalid plan must explain itself in the pane"


async def _run_renders_the_report(app_env, monkeypatch):
    _write(
        app_env,
        "demo",
        "steps:\n"
        f"  - name: ok\n    command: ['{PY}', '-c', 'pass']\n"
        f"  - name: bad\n    command: ['{PY}', '-c', 'raise SystemExit(1)']\n"
        "    depends_on: [ok]\n",
    )
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        # Run deterministically on the app thread, then apply the result the
        # same way the worker's completion callback does.
        path, report = app.ryu.execute_workflow("demo")
        app._finish_workflow_run(path.name, report)
        await pilot.pause()
        assert _current(app) == "orchestration-view"
        view = app.query_one("#orchestration-view", tui.OrchestrationView)
        assert "last run" in view.text
        assert "✓ ok" in view.text and "✗ bad" in view.text
        texts = [b.text for b in app.query(tui.MessageBlock)]
        assert any("Workflow demo.yaml" in t for t in texts), "the run must also be echoed"


async def _view_is_in_the_focus_ring(app_env):
    _write(app_env, "one", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._handle_orchestrate_command("")
        await pilot.pause()
        ids = [w.id or type(w).__name__ for w in app._focus_ring()]
        assert "orchestration-view" in ids


def test_bare_opens_the_view(app_env):
    asyncio.run(_bare_opens_the_view(app_env))


def test_check_shows_the_plan(app_env):
    asyncio.run(_check_shows_the_plan(app_env))


def test_show_sets_the_workflow_name(app_env):
    asyncio.run(_show_sets_the_workflow_name(app_env))


def test_esc_returns_to_conversation(app_env):
    asyncio.run(_esc_returns_to_conversation(app_env))


def test_slash_line_opens_the_view(app_env):
    asyncio.run(_slash_line_opens_the_view(app_env))


def test_alias_opens_the_view(app_env):
    asyncio.run(_alias_opens_the_view(app_env))


def test_invalid_workflow_renders_an_error(app_env):
    asyncio.run(_invalid_workflow_renders_an_error_in_the_view(app_env))


def test_run_renders_the_report(app_env, monkeypatch=None):
    asyncio.run(_run_renders_the_report(app_env, monkeypatch))


def test_view_is_in_the_focus_ring(app_env):
    asyncio.run(_view_is_in_the_focus_ring(app_env))


async def _space_switches_the_whole_terminal(app_env):
    """`/orchestrate space` loads the virtual project, not just a message.

    The point of the space is that you *stay* there and talk to the
    orchestrator, so the session, the task pane and the file tree all have to
    move — a toast plus an unchanged terminal is the failure this guards.
    """
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        before = app.ryu.sessions.active
        app._handle_orchestrate_command("space")
        await pilot.pause()
        space = (Path(app_env).parent / "home" / ".ryu" / "orchestration").resolve()
        assert app.ryu.sessions.active is not before
        assert Path(app.ryu.project_root) == space
        assert Path(app._project_root()) == space
        assert Path(app.query_one("#nav-tree", tui.NavTree).path).resolve() == space
        panel = app.query_one("#task-panel", tui.TaskPanel)
        assert Path(panel._task_root()).resolve() == space
        assert _current(app) == "conversation", "the space is a conversation, not a view"


def test_space_switches_the_whole_terminal(app_env):
    asyncio.run(_space_switches_the_whole_terminal(app_env))
