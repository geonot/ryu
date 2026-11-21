"""Projects sidebar + cross-instance control channel.

The user runs one ryu terminal per project. These tests cover the two halves
that make that useful: the transport (`ryu_ai.ipc`) and the registry that finds
siblings (`ryu_ai.projects`), then the TUI surface that reads both.

The failure modes worth locking down are all "silently wrong" rather than
"loudly broken": a stale socket that steals a live instance's channel, a crashed
terminal leaving a phantom row, an ambiguous project name resolving to the wrong
window, and a probe on the UI thread stuttering typing because a *sibling* hung.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from ryu_ai import ipc, projects

pytest.importorskip("textual")
tui = pytest.importorskip("tui")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own ~/.ryu so the real registry is never touched."""
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _echo_handler(payload):
    op = payload.get("op")
    if op == "status":
        return {"ok": True, "project": "demo", "processing": False, "model": "m", "tokens": 7}
    if op == "send":
        return {"ok": True, "queued": True, "text": payload.get("text")}
    if op == "boom":
        raise RuntimeError("handler exploded")
    return {"ok": False, "error": f"unknown op {op!r}"}


# ── transport ────────────────────────────────────────────────────────────


def test_request_round_trip_and_reply(tmp_path):
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        assert ipc.ping(sock)
        assert ipc.probe(sock)["project"] == "demo"
        assert ipc.request(sock, {"op": "send", "text": "hi"})["text"] == "hi"
    finally:
        srv.stop()


def test_socket_is_private(tmp_path):
    """The socket is an execution channel; group/other must have no access."""
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        assert (os.stat(sock).st_mode & 0o077) == 0
    finally:
        srv.stop()


def test_multiline_payload_survives(tmp_path):
    """Length-prefixed framing exists because prompts contain newlines.

    A line-delimited protocol would silently truncate at the first \\n.
    """
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        text = "line one\nline two\n\nline four"
        assert ipc.request(sock, {"op": "send", "text": text})["text"] == text
    finally:
        srv.stop()


def test_stop_removes_socket_and_unbinds(tmp_path):
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    assert sock.exists()
    srv.stop()
    assert not sock.exists()
    assert not ipc.ping(sock)


def test_stale_socket_is_reclaimed(tmp_path):
    """A killed process leaves a socket file with nothing behind it."""
    sock = tmp_path / "a.sock"
    sock.parent.mkdir(parents=True, exist_ok=True)
    sock.write_text("")  # a dead socket inode
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        assert ipc.ping(sock)
    finally:
        srv.stop()


def test_live_socket_is_never_stolen(tmp_path):
    """Two instances in one project must not fight over the channel.

    Unlinking a live instance's socket would orphan a running terminal — it
    keeps serving on an inode nobody can reach. Refusing is the safe answer.
    """
    sock = tmp_path / "a.sock"
    first = ipc.ControlServer(sock, _echo_handler)
    first.start()
    second = ipc.ControlServer(sock, _echo_handler)
    try:
        with pytest.raises(ipc.IpcError):
            second.start()
        assert ipc.ping(sock), "the first server must still be reachable"
    finally:
        second.stop()
        first.stop()


def test_handler_exception_does_not_kill_server(tmp_path):
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, _echo_handler)
    srv.start()
    try:
        reply = ipc.request(sock, {"op": "boom"})
        assert reply["ok"] is False and "RuntimeError" in reply["error"]
        assert ipc.ping(sock), "server died after a handler exception"
    finally:
        srv.stop()


def test_probe_returns_none_when_nothing_listens(tmp_path):
    assert ipc.probe(tmp_path / "nope.sock") is None
    assert ipc.ping(tmp_path / "nope.sock") is False


# ── registry ─────────────────────────────────────────────────────────────


def test_socket_path_fits_sun_path(isolated_home):
    """Project paths routinely exceed the 108-byte unix socket limit."""
    deep = isolated_home / ("d" * 60) / ("e" * 60) / ("f" * 60)
    path = projects.socket_path_for(deep)
    assert len(str(path)) < 108


def test_instance_key_is_stable_and_path_specific(tmp_path):
    a = projects.instance_key(tmp_path / "one")
    assert a == projects.instance_key(tmp_path / "one")
    assert a != projects.instance_key(tmp_path / "two")


def test_registry_lifecycle(isolated_home):
    project = isolated_home / "proj"
    project.mkdir()
    reg = projects.InstanceRegistry(project, "demo")
    reg.start(_echo_handler)
    try:
        assert reg.serving
        (inst,) = projects.discover()
        assert inst.name == "demo" and inst.alive and inst.model == "m"
    finally:
        reg.stop()
    (inst,) = projects.discover()
    assert not inst.alive, "a stopped instance must not claim to be live"
    assert inst.name == "demo", "the project is still remembered after exit"


def test_dead_presence_file_is_reaped(isolated_home):
    """A crashed terminal must not leave a phantom entry forever."""
    project = isolated_home / "proj"
    project.mkdir()
    presence = projects._presence_path(project)
    presence.parent.mkdir(parents=True, exist_ok=True)
    presence.write_text(json.dumps({"path": str(project), "name": "ghost", "pid": 999_999_999}))
    names = [i.name for i in projects.discover()]
    assert "ghost" not in names
    assert not presence.exists()


def test_send_prompt_resolves_by_name(isolated_home):
    project = isolated_home / "proj"
    project.mkdir()
    reg = projects.InstanceRegistry(project, "demo")
    reg.start(_echo_handler)
    try:
        assert projects.send_prompt("demo", "do it")["text"] == "do it"
        assert projects.send_prompt(str(project), "by path")["text"] == "by path"
    finally:
        reg.stop()


def test_ambiguous_name_is_refused(isolated_home, tmp_path_factory):
    """Two checkouts can share a dirname; guessing would dispatch to the wrong
    window, which is worse than failing."""
    a = isolated_home / "x" / "proj"
    b = isolated_home / "y" / "proj"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    regs = [projects.InstanceRegistry(a, "proj"), projects.InstanceRegistry(b, "proj")]
    for r in regs:
        r.start(_echo_handler)
    try:
        reply = projects.send_prompt("proj", "hi")
        assert reply["ok"] is False and "No running instance" in reply["error"]
    finally:
        for r in regs:
            r.stop()


def test_send_to_offline_project_reports_clearly(isolated_home):
    project = isolated_home / "proj"
    project.mkdir()
    projects.record_project(project, "gone")
    reply = projects.send_prompt(str(project), "hi")
    assert reply["ok"] is False
    assert "No running instance" in reply["error"]


# ── TUI surface ──────────────────────────────────────────────────────────


@pytest.fixture()
def tui_project(tmp_path, monkeypatch):
    """Hermetic project + home for a real RyuTUI.

    Constructing a Ryu instance mutates the global ``MODEL_ALIASES`` table, so
    it is snapshotted and restored — otherwise a later test asserting on that
    table fails for reasons unrelated to itself.
    """
    from ryu_ai.config import MODEL_ALIASES

    saved = {k: dict(v) for k, v in MODEL_ALIASES.items()}
    home = tmp_path / "home"
    home.mkdir()
    cfg = home / ".ryu"
    cfg.mkdir(parents=True)
    (cfg / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\n"
        "project_name: orchestrator\n"
    )
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", cfg / "tui_settings.json")
    try:
        yield work
    finally:
        MODEL_ALIASES.clear()
        MODEL_ALIASES.update(saved)


async def _test_projects_pane_is_present_and_live(tui_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one("#projects-panel", tui.ProjectPanel)
        assert panel.query_one("#project-list")
        # This instance published itself, so it must find at least one project.
        assert app._instance_registry is not None
        assert app._instance_registry.serving, app._instance_registry.error
        rows = [it for it in panel.query_one("#project-list").children if getattr(it, "project_path", None)]
        assert rows, "the running instance did not list itself"


async def _test_selecting_a_project_opens_the_view(tui_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        target = next(i for i in app._project_instances if i.alive)
        panel = app.query_one("#projects-panel", tui.ProjectPanel)
        item = next(it for it in panel.query_one("#project-list").children if it.project_path == target.path)
        panel.query_one("#project-list", tui.SafeListView).index = list(
            panel.query_one("#project-list").children
        ).index(item)
        app.post_message(tui.ListView.Selected(panel.query_one("#project-list"), item, 0))
        await pilot.pause()
        assert app.query_one("#center", tui.ContentSwitcher).current == "project-view"
        assert app.query_one("#project-view", tui.ProjectView).project_path == target.path


async def _test_remote_prompt_runs_as_a_turn(tui_project, monkeypatch):
    """A dispatched prompt must reach the real turn path, not a dead-end."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        seen: list[str] = []
        monkeypatch.setattr(app, "_process_message", lambda text: seen.append(text))
        app._dispatch_remote_prompt("fix the build")
        await pilot.pause()
        assert seen == ["fix the build"]


async def _test_escalates_to_steering_while_busy(tui_project, monkeypatch):
    """A prompt arriving mid-turn must be steered into it, not raced."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        calls: list[str] = []
        monkeypatch.setattr(app, "_process_message", lambda text: calls.append(text))
        app._processing = True
        app._dispatch_remote_prompt("also check the docs")
        await pilot.pause()
        assert calls == [], "a second exclusive worker must not be started"
        assert list(app._steering_queue) == ["also check the docs"]


def test_projects_pane_is_in_the_focus_ring(tui_project):
    async def _run():
        app = tui.RyuTUI()
        async with app.run_test(size=(160, 45)) as pilot:
            await pilot.pause()
            ids = [w.id or type(w).__name__ for w in app._focus_ring()]
            assert "project-list" in ids

    asyncio.run(_run())


def test_alt_p_toggles_projects(tui_project):
    async def _run():
        app = tui.RyuTUI()
        async with app.run_test(size=(160, 45)) as pilot:
            await pilot.pause()
            app._collapsed_panes["projects-panel"] = True
            app._apply_pane_collapse("projects-panel")
            await pilot.pause()
            app.action_toggle_projects()
            await pilot.pause()
            assert not app._collapsed_panes["projects-panel"]

    asyncio.run(_run())


def test_hotkey_resolves_for_alt_p():
    class _Event:
        key = "alt+p"
        character = None
        meta = False
        alt = False

    assert tui.RyuTUI.resolve_hotkey(_Event()) == "toggle_projects"


def test_projects_pane_lists_the_running_instance(tui_project):
    asyncio.run(_test_projects_pane_is_present_and_live(tui_project))


def test_selecting_opens_view(tui_project):
    asyncio.run(_test_selecting_a_project_opens_the_view(tui_project))
