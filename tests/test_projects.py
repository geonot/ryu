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
    # The autouse conftest fixture redirects the registry root to its own tmp
    # dir; point it at this test's HOME so ``tmp_path/.ryu`` is the real one.
    monkeypatch.setattr(projects, "_root", lambda: tmp_path / ".ryu")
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


@pytest.mark.parametrize(
    "handler,needle",
    [
        (lambda p: ["not", "a", "dict"], "not an object"),
        (lambda p: {"value": object()}, "not serialisable"),
    ],
    ids=["non_dict", "unserialisable"],
)
def test_bad_handler_reply_returns_error_frame(tmp_path, handler, needle):
    sock = tmp_path / "a.sock"
    srv = ipc.ControlServer(sock, handler)
    srv.start()
    try:
        reply = ipc.request(sock, {"op": "x"})
        assert reply["ok"] is False and needle in reply["error"]
        assert ipc.ping(sock)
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


def test_malformed_presence_pid_is_reaped_not_fatal(isolated_home):
    """One bad presence file must not take down discovery for every project."""
    project = isolated_home / "proj"
    project.mkdir()
    presence = projects._presence_path(project)
    presence.parent.mkdir(parents=True, exist_ok=True)
    presence.write_text(json.dumps({"path": str(project), "pid": "12x", "started": "soon"}))
    projects.discover()
    assert not presence.exists()


def test_unparseable_presence_never_evicts_a_live_instance(isolated_home):
    """Corrupt pid/started must not make a reachable peer disappear."""
    project = isolated_home / "proj"
    project.mkdir()
    reg = projects.InstanceRegistry(project, "live")
    reg.start(_echo_handler)
    try:
        presence = projects._presence_path(project)
        data = json.loads(presence.read_text())
        data["started"] = "garbage"
        presence.write_text(json.dumps(data))
        assert [i.name for i in projects.discover() if i.alive] == ["live"]
        assert presence.exists()
        data["pid"] = "12x"
        presence.write_text(json.dumps(data))
        assert [i.name for i in projects.discover() if i.alive] == ["live"]
        assert presence.exists()
    finally:
        reg.stop()


def test_known_projects_cap_keeps_most_recent(isolated_home, monkeypatch):
    """The 50-entry cap must drop the stalest project, not the one just opened."""
    clock = iter(range(1, 100))
    monkeypatch.setattr(projects.time, "time", lambda: float(next(clock)))
    for i in range(51):
        d = isolated_home / f"b{i:02d}"
        d.mkdir()
        projects.record_project(d)
    newest = isolated_home / "aaa"
    newest.mkdir()
    projects.record_project(newest)
    names = [p["name"] for p in projects.known_projects()]
    assert len(names) == 50
    assert "aaa" in names and "b00" not in names and "b01" not in names
    assert names == sorted(names)


def test_docstrings_match_code():
    """record_project is locked+atomic; sessions lists each owned field once."""
    from ryu_ai import sessions

    assert "non-atomic" not in (projects.record_project.__doc__ or "")
    assert (sessions.__doc__ or "").count("``scrollback`` snapshot") == 1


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


def test_duplicate_instance_does_not_clobber_owner(isolated_home):
    """A second terminal in one project must not steal the owner's presence.

    It cannot bind the socket (correctly), so it must also not publish itself:
    the presence file names the pid that owns the channel.  Overwriting it
    pointed every sibling at a process with no socket.
    """
    project = isolated_home / "proj"
    project.mkdir()
    owner = projects.InstanceRegistry(project, "proj")
    owner.start(_echo_handler)
    presence = projects._presence_path(project)
    owner_pid = json.loads(presence.read_text())["pid"]
    dup = projects.InstanceRegistry(project, "proj")
    try:
        dup.start(_echo_handler)
        assert not dup.serving and "already listening" in dup.error
        assert json.loads(presence.read_text())["pid"] == owner_pid, "duplicate overwrote the owner's presence"
        dup.stop()
        assert presence.exists(), "duplicate unlinked the owner's presence"
        (inst,) = [i for i in projects.discover() if i.alive]
        assert inst.pid == owner_pid
    finally:
        dup.stop()
        owner.stop()


def test_known_projects_prunes_vanished_directories(isolated_home):
    """A deleted checkout must not linger as a phantom offline project."""
    real = isolated_home / "real"
    gone = isolated_home / "gone"
    real.mkdir()
    gone.mkdir()
    projects.record_project(real, "real")
    projects.record_project(gone, "gone")
    assert {p["name"] for p in projects.known_projects()} == {"real", "gone"}
    gone.rmdir()
    assert [p["name"] for p in projects.known_projects()] == ["real"]
    # And the next write purges the stale entry from disk, not just the view.
    projects.record_project(real, "real")
    assert [p["name"] for p in json.loads((isolated_home / ".ryu" / "projects.json").read_text())["projects"]] == ["real"]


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
    monkeypatch.setattr(projects, "_root", lambda: home / ".ryu")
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


async def _test_selecting_a_local_project_switches_the_terminal(tui_project):
    """A local row is a project open *in this process*, so selecting it switches.

    The row for the terminal's own project used to open the remote transcript
    view because every row was a socket sibling. Now that this process can host
    several projects, its own rows are a different kind: they switch.

    A *second* project is opened first so the assertion cannot pass vacuously —
    if the handler never ran, the active session would still be the boot one.
    """
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        second = tui_project.parent / "second"
        second.mkdir()
        ok, detail = app.ryu.open_project(str(second))
        assert ok, detail
        app._refresh_projects()
        await pilot.pause()

        panel = app.query_one("#projects-panel", tui.ProjectPanel)
        listview = panel.query_one("#project-list", tui.SafeListView)
        item = next(
            it
            for it in listview.children
            if getattr(it, "project_kind", None) == "local"
            and getattr(it, "project_path", None) == str(second.resolve())
        )
        listview.index = list(listview.children).index(item)
        app.post_message(tui.ListView.Selected(listview, item, 0))
        await pilot.pause()

        assert app.query_one("#center", tui.ContentSwitcher).current == "conversation"
        assert app.ryu.sessions.active.project_root == str(second.resolve())
        assert app.ryu.project_root == second.resolve()


async def _test_selecting_a_remote_project_opens_the_view(tui_project, monkeypatch):
    """A socket sibling keeps the dispatch view: it is another process.

    ``discover`` is stubbed to return the peer: selecting a row kicks a fresh
    discovery pass, and a synthetic instance with no real socket would be
    reported gone on the next tick — which is correct behaviour (see the
    vanished-row test) but not what this test is about.
    """
    from types import SimpleNamespace

    from ryu_ai.projects import ProjectInstance

    remote = ProjectInstance(
        path=str(tui_project.parent / "elsewhere"),
        name="elsewhere",
        pid=12345,
        socket="/tmp/nope.sock",
        alive=True,
        status={"model": "m"},
    )
    monkeypatch.setattr(tui, "discover", lambda *a, **k: [remote])
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._project_instances = [remote]
        item = SimpleNamespace(project_path=remote.path, project_kind="remote")
        app._on_project_selected(SimpleNamespace(item=item))
        await pilot.pause()
        assert app.query_one("#center", tui.ContentSwitcher).current == "project-view"
        assert app.query_one("#project-view", tui.ProjectView).project_path == remote.path


async def _test_clicking_a_vanished_remote_row_does_not_open_it_locally(tui_project):
    """A stale ``remote`` row must not be treated as an offline project.

    Discovery replaces the row set on a tick, so a click can land on a row whose
    peer has since exited. Opening it locally would be wrong twice over: the
    path may not exist, and the user asked for a terminal they no longer have.
    """
    from types import SimpleNamespace

    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app._project_instances = []
        stale = SimpleNamespace(project_path=str(tui_project.parent / "gone"), project_kind="remote")
        app._on_project_selected(SimpleNamespace(item=stale))
        await pilot.pause()
        assert app.query_one("#center", tui.ContentSwitcher).current == "conversation"
        assert app._project_path is None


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
        sid = app.ryu.sessions.active.id
        assert app._take_steering(sid) == ["also check the docs"]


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


async def _test_remote_steering_renders_like_local(tui_project, monkeypatch):
    """Bug: a prompt from a sibling showed bare text, while a locally typed
    steering message showed ``[steering] …``. Both must render identically."""
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        monkeypatch.setattr(app, "_process_message", lambda text: None)
        app._processing = True
        app._dispatch_remote_prompt("also check the docs")
        await pilot.pause()
        texts = [block.text for block in app.query(tui.MessageBlock)]
        assert "[steering] also check the docs" in texts, texts


async def _test_discovery_pass_does_not_cancel_the_turn(tui_project, monkeypatch):
    """Bug: discovery and the chat turn shared Textual's *default* worker group.

    ``@work(exclusive=True)`` cancels every worker in its group, so the 2s
    ``_refresh_panels`` tick silently killed whatever turn was in flight — the
    terminal looked frozen when a second instance appeared.
    """
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        log: list[str] = []

        async def slow_send(system):
            log.append("start")
            try:
                for _ in range(12):
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                log.append("cancelled")
                raise
            log.append("done")
            return {"content": [{"type": "text", "text": "ok"}], "usage": {}}

        monkeypatch.setattr(app, "_send_streaming", slow_send)
        app._process_message("hello")
        await asyncio.sleep(0.15)
        app._discover_worker()  # exactly what the 2s pane tick runs
        await asyncio.sleep(0.35)
        assert log == ["start"], f"the discovery pass interfered with the turn: {log}"
        assert app._processing, "the turn ended when discovery ran"
        # Let the turn finish: tearing the app down mid-turn queries widgets
        # that no longer exist and masks the real failure.
        await asyncio.sleep(1.0)
        assert log == ["start", "done"], log


def test_remote_steering_renders_like_local(tui_project, monkeypatch):
    asyncio.run(_test_remote_steering_renders_like_local(tui_project, monkeypatch))


def test_discovery_pass_does_not_cancel_the_turn(tui_project, monkeypatch):
    asyncio.run(_test_discovery_pass_does_not_cancel_the_turn(tui_project, monkeypatch))


async def _test_remote_prompt_reports_back(tui_project, monkeypatch):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        monkeypatch.setattr(app, "_process_message", lambda text: None)
        sent: list[tuple] = []
        monkeypatch.setattr(projects, "send_report", lambda reply_to, text, **_: sent.append((reply_to, text)) or True)
        app._dispatch_remote_prompt("fix the build", {"socket": "/tmp/o.sock", "session": "7"})
        await pilot.pause()
        sess = app.ryu.sessions.active
        sess.messages.append({"role": "assistant", "content": [{"type": "text", "text": "build fixed"}]})
        assert app.ryu.flush_replies(sess) == 1
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(0.02)
        assert sent[0][0]["socket"] == "/tmp/o.sock"
        assert sent[0][1].startswith("[PROJECT REPORT]") and "build fixed" in sent[0][1]
        assert "Tasks: " in sent[0][1] and "projects(action='next'" in sent[0][1], "sibling reports carry the next step"


async def _test_report_op_wakes_the_dispatcher(tui_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        sid = str(app.ryu.sessions.active.id)
        reply = app._handle_ipc_request({"op": "report", "session": sid, "text": "[PROJECT REPORT] api — done"})
        assert reply == {"ok": True}
        queued = app.ryu.tool_executor.peek_job_completions()
        assert queued and queued[-1]["session"] == sid and "api" in queued[-1]["text"]
        assert not app._handle_ipc_request({"op": "report", "text": ""})["ok"]


async def _test_hosted_dispatch_runs_in_the_peer_pane(tui_project, monkeypatch):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        runs: list[tuple] = []
        monkeypatch.setattr(app, "_process_message", lambda text, session=None, claimed=False: runs.append((text, session)))
        sess = app.ryu.sessions.active
        got: list[str] = []
        app._host_dispatched_turn(sess, "[Dispatched by orchestration]\ngo", lambda body, stop="done", cost=None: got.append(body))
        await pilot.pause()
        assert runs and runs[0][1] is sess and "go" in runs[0][0]
        assert app.ryu.flush_replies(sess) == 1


async def _test_rebuild_mounts_recent_then_backfills(tui_project):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        records = [{"kind": "message", "role": "user", "content": f"m{i}"} for i in range(60)]
        app.ryu.sessions.active.scrollback = records
        app._rebuild_conversation()
        pane = app.query_one("#conversation", tui.ConversationPane)
        assert len(pane.children) == app._REBUILD_EAGER, "switch must not mount the whole window"
        for _ in range(60):
            if len(pane.children) == 60:
                break
            pane.scroll_end(animate=False)
            await pilot.pause()
            pane.scroll_home(animate=False)
            await pilot.pause()
        assert [c.text for c in pane.children] == [f"m{i}" for i in range(60)], "backfill keeps record order"

        gen = app._rebuild_gen
        app._rebuild_conversation()
        await pilot.pause()
        before = len(pane.children)
        app._backfill_conversation(gen, records[:5])
        assert app._rebuild_gen == gen + 1
        assert len(pane.children) == before, "a stale backfill is dropped"


async def _test_rebuild_backfills_on_scroll_not_timer(tui_project):
    """A switch mounts only what fills the viewport; older records wait for scroll-up.

    Backfilling the whole window on a timer ran a full relayout per chunk for
    ~1.5s after every switch and left ~200 widgets for the next switch to
    tear down (gen-2 GC stalls of 200-400ms on the UI thread).
    """
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        body = "line\n" * 10
        records = [{"kind": "message", "role": "user", "content": f"m{i}\n{body}"} for i in range(150)]
        app.ryu.sessions.active.scrollback = records
        app._rebuild_conversation()
        pane = app.query_one("#conversation", tui.ConversationPane)
        await asyncio.sleep(0.6)
        await pilot.pause()
        settled = len(pane.children)
        assert settled < 40, f"idle pane kept backfilling: {settled} mounted"
        assert pane.max_scroll_y > pane.BACKFILL_MARGIN

        pane.scroll_home(animate=False)
        await pilot.pause()
        await pilot.pause()
        assert len(pane.children) == settled + app._REBUILD_CHUNK, "scroll to top pulls one older chunk"
        assert pane.scroll_y > 0, "prepending keeps the reader's place instead of jumping to the new top"
        assert pane.children[-1].text.startswith("m149")


def test_rebuild_backfills_on_scroll_not_timer(tui_project):
    asyncio.run(_test_rebuild_backfills_on_scroll_not_timer(tui_project))


async def _test_rebuild_reuses_widgets_per_kind(tui_project):
    """A rebuild re-points mounted blocks of the same kind instead of constructing new ones.

    Reuse is bucketed by kind and role: a user block never shows an assistant
    record, a tool record is always built fresh from its (possibly mutated)
    record, and the live stream block is never handed to another record.
    """
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        pane = app.query_one("#conversation", tui.ConversationPane)
        sess = app.ryu.sessions.active
        a = [{"kind": "message", "role": "user" if i % 2 else "assistant", "content": f"a{i}"} for i in range(6)]
        a.append({"kind": "divider", "label": "ctx A"})
        tool = {"kind": "tool", "tool_name": "bash(ls)", "output": None, "full_command": "ls"}
        a.append(tool)
        sess.scrollback = a
        app._rebuild_conversation()
        await pilot.pause()
        first = list(pane.children)
        old_tool = first[-1]
        assert isinstance(old_tool, tui.ToolBlock) and old_tool.output is None

        b = [{"kind": "message", "role": "assistant", "content": f"b{i}"} for i in range(3)]
        b.append({"kind": "message", "role": "user", "content": "b-user"})
        b.append({"kind": "divider", "label": "ctx B"})
        sess.scrollback = b
        app._rebuild_conversation()
        await pilot.pause()
        kids = list(pane.children)
        assert len(kids) == 5
        assert all(k in first for k in kids), "same-kind widgets are reused, not rebuilt"
        for k, rec in zip(kids[:4], b[:4], strict=True):
            assert type(k) is tui.MessageBlock and k.text == rec["content"]
            assert k.has_class(rec["role"]) and not k.has_class("user" if rec["role"] == "assistant" else "assistant")
            assert str(k.border_title) == rec["role"]
        assert "ctx B" in str(kids[4].render())
        assert old_tool not in kids, "tool blocks are never pooled"

        tool["output"] = "file.py"
        stream = tui.MessageBlock("partial", "assistant")
        pane.mount(stream)
        app._stream().block = stream
        sess.scrollback = a
        app._rebuild_conversation()
        await pilot.pause()
        kids = list(pane.children)
        assert [k.text for k in kids[:6]] == [f"a{i}" for i in range(6)]
        assert stream not in kids and stream.text == "partial", "the live stream block is never re-pointed"
        new_tool = kids[-1]
        assert isinstance(new_tool, tui.ToolBlock) and new_tool is not old_tool
        assert new_tool.output == "file.py" and new_tool._record is tool, "tool blocks rebuild from the mutated record"
        app._stream().block = None


def test_rebuild_reuses_widgets_per_kind(tui_project):
    asyncio.run(_test_rebuild_reuses_widgets_per_kind(tui_project))


async def _test_autosave_runs_off_the_event_loop(tui_project, monkeypatch):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        import threading

        threads: list[str] = []
        real = app.ryu.conversation_saver

        def saver(*a, **k):
            save = real(*a, **k)

            def run():
                threads.append(threading.current_thread().name)
                return save()

            return run

        monkeypatch.setattr(app.ryu, "conversation_saver", saver)
        app.ryu.messages.append({"role": "user", "content": "hello"})
        app._persist_scrollback(background=True)
        for _ in range(100):
            if app._persisted_mark is not None:
                break
            await asyncio.sleep(0.02)
        assert threads == ["ryu-autosave"]
        assert app.ryu._active_conversation_id
        app._persist_scrollback(background=True)
        await asyncio.sleep(0.05)
        assert threads == ["ryu-autosave"], "an unchanged conversation is not re-encoded"


async def _test_autosave_failure_is_logged_and_warned_once(tui_project, monkeypatch, caplog):
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        added: list[str] = []
        monkeypatch.setattr(app, "_add_message", lambda text, *a, **k: added.append(text))

        def saver(*a, **k):
            def run():
                raise OSError("disk full")

            return run

        monkeypatch.setattr(app.ryu, "conversation_saver", saver)
        for i in range(2):
            app.ryu.messages.append({"role": "user", "content": f"hello {i}"})
            with caplog.at_level("ERROR", logger="ryu"):
                app._persist_scrollback(background=True)
                for _ in range(100):
                    if not app._persisting:
                        break
                    await asyncio.sleep(0.02)
            await pilot.pause()
        assert sum("autosave failed" in r.getMessage() for r in caplog.records) == 2
        warnings = [t for t in added if "Autosave failed" in t]
        assert len(warnings) == 1 and "disk full" in warnings[0]


def test_autosave_failure_is_logged_and_warned_once(tui_project, monkeypatch, caplog):
    asyncio.run(_test_autosave_failure_is_logged_and_warned_once(tui_project, monkeypatch, caplog))


def test_rebuild_mounts_recent_then_backfills(tui_project):
    asyncio.run(_test_rebuild_mounts_recent_then_backfills(tui_project))


def test_autosave_runs_off_the_event_loop(tui_project, monkeypatch):
    asyncio.run(_test_autosave_runs_off_the_event_loop(tui_project, monkeypatch))


def test_remote_prompt_reports_back(tui_project, monkeypatch):
    asyncio.run(_test_remote_prompt_reports_back(tui_project, monkeypatch))


def test_report_op_wakes_the_dispatcher(tui_project):
    asyncio.run(_test_report_op_wakes_the_dispatcher(tui_project))


def test_hosted_dispatch_runs_in_the_peer_pane(tui_project, monkeypatch):
    asyncio.run(_test_hosted_dispatch_runs_in_the_peer_pane(tui_project, monkeypatch))


def test_remote_prompt_runs_as_a_turn(tui_project, monkeypatch):
    asyncio.run(_test_remote_prompt_runs_as_a_turn(tui_project, monkeypatch))


def test_remote_prompt_escalates_to_steering_while_busy(tui_project, monkeypatch):
    asyncio.run(_test_escalates_to_steering_while_busy(tui_project, monkeypatch))


def test_projects_pane_lists_the_running_instance(tui_project):
    asyncio.run(_test_projects_pane_is_present_and_live(tui_project))


def test_selecting_opens_view(tui_project):
    asyncio.run(_test_selecting_a_local_project_switches_the_terminal(tui_project))


def test_selecting_remote_opens_view(tui_project, monkeypatch):
    asyncio.run(_test_selecting_a_remote_project_opens_the_view(tui_project, monkeypatch))


def test_vanished_remote_row_is_not_opened_locally(tui_project):
    asyncio.run(_test_clicking_a_vanished_remote_row_does_not_open_it_locally(tui_project))


# ── orchestration: fleet status + fan-out dispatch ───────────────────────


def _status_handler(payload):
    op = payload.get("op")
    if op == "status":
        return {
            "ok": True,
            "project": "worker",
            "processing": True,
            "model": "m",
            "tokens": 10,
            "task": {"id": "2", "title": "fix auth", "done": 1, "total": 3},
            "steering": 2,
            "last_activity": __import__("time").time() - 30,
        }
    if op == "send":
        return {"ok": True, "queued": True}
    return {"ok": False, "error": "nope"}


def test_project_report_shows_task_progress_and_steering(isolated_home):
    """A peer row must answer "what is it doing", not just "it exists"."""
    project = isolated_home / "worker"
    project.mkdir()
    reg = projects.InstanceRegistry(project, "worker")
    reg.start(_status_handler)
    try:
        (inst,) = [i for i in projects.discover() if i.alive]
        assert inst.busy and inst.steering == 2
        assert (inst.task["done"], inst.task["total"]) == (1, 3)
        report = projects.project_report([inst])
        assert "worker" in report and "working" in report
        assert "1/3 fix auth" in report
        assert "2 steering" in report
    finally:
        reg.stop()


def test_dispatch_fans_out_and_skips_self(isolated_home, monkeypatch):
    """One instruction, N terminals, one receipt each — and never to self."""
    a, b = isolated_home / "a", isolated_home / "b"
    a.mkdir()
    b.mkdir()
    regs = [projects.InstanceRegistry(a, "alpha"), projects.InstanceRegistry(b, "beta")]
    for r in regs:
        r.start(_echo_handler)
    try:
        results = projects.dispatch(["alpha", "beta"], "run the tests")
        assert {r["project"] for r in results} == {"alpha", "beta"}
        assert all(r["ok"] for r in results)
        # Dispatching to this very process must be refused, not looped.
        monkeypatch.chdir(a)
        monkeypatch.setattr(projects.os, "getpid", lambda: regs[0]._presence_owner())
        self_dispatch = projects.dispatch(["alpha"], "hi")
        assert self_dispatch[0]["skipped"] is True and not self_dispatch[0]["ok"]
    finally:
        for r in regs:
            r.stop()


def test_dispatch_reports_per_target_failure(isolated_home):
    """A missing peer must not hide behind a successful sibling."""
    a = isolated_home / "a"
    a.mkdir()
    reg = projects.InstanceRegistry(a, "alpha")
    reg.start(_echo_handler)
    try:
        results = projects.dispatch(["alpha", "ghost"], "go")
        by_name = {r["project"]: r for r in results}
        assert by_name["alpha"]["ok"]
        assert by_name["ghost"]["ok"] is False and "No running instance" in by_name["ghost"]["error"]
    finally:
        reg.stop()


def test_projects_tool_lists_and_dispatches(isolated_home, monkeypatch, tmp_path):
    """The model reaches the fleet through the same registry the TUI uses."""
    from types import SimpleNamespace

    from ryu_ai.tools import ToolExecutor

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    a = isolated_home / "a"
    a.mkdir()
    reg = projects.InstanceRegistry(a, "alpha")
    reg.start(_echo_handler)
    try:
        agent = SimpleNamespace(
            config=SimpleNamespace(tools=[], data_root=tmp_path, plugin_handlers={}),
            api=None,
            messages=[],
            context_mgr=None,
            _undo_history={},
        )
        te = ToolExecutor(agent)
        assert "alpha" in te._exec_projects({"action": "list"})
        out = te._exec_projects({"action": "dispatch", "projects": ["alpha"], "prompt": "go"})
        assert "1/1" in out and "alpha" in out
        assert te._exec_projects({"action": "dispatch", "prompt": "no target"}).startswith("Error:")
        unknown = te._exec_projects({"action": "nope", "project": "alpha"})
        assert unknown.startswith("Error:")
    finally:
        reg.stop()


def test_projects_capability_is_read_except_dispatch():
    from ryu_ai.permissions import capability_of

    assert capability_of("projects", {"action": "list"}) == "read"
    assert capability_of("projects", {"action": "local"}) == "read"
    assert capability_of("projects", {}) == "read"
    assert capability_of("projects", {"action": "dispatch"}) == "spawn"
    assert capability_of("projects", {"action": "deliver"}) == "spawn"
    assert capability_of("projects", {"action": "task"}) == "state"
    assert capability_of("projects", {"action": "drop"}) == "state"
    assert capability_of("projects", {"action": "open"}) == "state"
    assert capability_of("projects", {"action": "queue"}) == "state"
    assert capability_of("projects", {"action": "mark"}) == "state"


def test_projects_tool_task_drop_and_local_actions(tmp_path):
    from types import SimpleNamespace

    from ryu_ai.tasks import TaskManager
    from ryu_ai.tools import ToolExecutor

    peer = tmp_path / "peer_proj"
    peer.mkdir()
    opened = []
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path / ".ryu", plugin_handlers={}),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
        local_projects=lambda: [{"name": "peer_proj", "path": str(peer), "session": "s1", "sessions": 1, "active": True}],
        open_project=lambda target: (opened.append(target) or True, f"Opened {target}"),
    )
    te = ToolExecutor(agent)
    assert "peer_proj" in te._exec_projects({"action": "local"})
    assert "Opened" in te._exec_projects({"action": "open", "project": str(peer)})
    assert opened == [str(peer)]

    # queue + drop
    te._exec_projects({"action": "queue", "project": "peer_proj", "prompt": "do X"})
    assert "do X" in te._exec_projects({"action": "pending"})
    out_drop = te._exec_projects({"action": "drop", "project": "peer_proj"})
    assert "Dropped 1" in out_drop
    assert te._exec_projects({"action": "pending"}) == "Nothing queued."

    # task writes directly into peer/.ryu/tasks
    out_task = te._exec_projects(
        {"action": "task", "project": str(peer), "title": "Fix bug", "description": "Details"}
    )
    assert "Task 1 added to peer_proj: Fix bug" in out_task
    tasks = TaskManager(peer).get_all_tasks()
    assert len(tasks) == 1 and tasks[0]["title"] == "Fix bug"


def test_projects_slash_command_shapes(tui_project):
    """`/projects` is the human half of the same surface."""
    from ryu_ai.core import Ryu

    ryu = Ryu(allow_user_input=False)
    out = ryu._cmd_projects("")
    assert "Projects:" in out or "No projects known" in out
    assert "Usage:" in ryu._cmd_projects("dispatch")
    assert "Usage:" in ryu._cmd_projects("show")
    assert "Usage:" in ryu._cmd_projects("transcript")


def test_every_fleet_subcommand_is_declared(tui_project):
    """A handler branch with no ``Sub`` entry is unreachable via a slash command.

    ``resolve_sub`` only recognises names declared in ``Command.subs``; anything
    else falls through to the default branch. ``drop`` was implemented in the
    handler but never declared, so ``/projects drop api`` printed the project
    list instead of dropping the queued work.
    """
    from ryu_ai import commands as cmdreg
    from ryu_ai.core import Ryu

    cmd = cmdreg.get("projects")
    declared = {s.name for s in cmd.subs}
    for name in (
        "list",
        "local",
        "open",
        "go",
        "task",
        "show",
        "transcript",
        "dispatch",
        "forward",
        "queue",
        "pending",
        "deliver",
        "history",
        "mark",
        "drop",
    ):
        assert name in declared, f"{name} is handled but not declared"
        # And the resolver must actually route it.
        sub, _rest = cmdreg.resolve_sub(cmd, f"{name} arg")
        assert sub == name or name in ("list",), (name, sub)

    ryu = Ryu(allow_user_input=False)
    # A declared subcommand must not silently render the default fleet list.
    out = ryu._cmd_projects("drop nothing-queued")
    assert "Dropped" in out


async def _test_steering_is_scoped_to_the_turns_session(tui_project):
    """Steering must be delivered to the session whose turn is running.

    With several projects open in one process, typing while project B works used
    to file the receipt (and drain the queue) against whichever session was
    visible. A "I told it X" receipt then pointed at the wrong project.
    """
    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        ryu = app.ryu
        other = tui_project / "other"
        other.mkdir(exist_ok=True)
        ok, detail = ryu.open_project(str(other))
        assert ok, detail
        active_before = ryu.sessions.active.id

        # Pin the turn to the *other* project, as a mid-turn switch would.
        other_sess = ryu._session_for_root(other)
        assert other_sess is not None
        app._pinned_turn_session = other_sess
        app._processing = True
        app._dispatch_remote_prompt("check the other project")
        await pilot.pause()
        app._pinned_turn_session = None

        assert app._take_steering(other_sess.id) == ["check the other project"]
        assert app._take_steering(active_before) == [], "must not leak into the visible session"


def test_steering_is_scoped_to_the_turns_session(tui_project):
    asyncio.run(_test_steering_is_scoped_to_the_turns_session(tui_project))


async def _test_check_in_lands_on_the_orchestrator_not_the_visible_project(tui_project):
    """A check-in about project B must not appear in project A's transcript.

    The reported bug: a "no movement" note turned up in two unrelated
    conversations at once, because the note was painted into whatever session
    was active rather than the party responsible for acting on it.
    """
    from ryu_ai import fleet

    app = tui.RyuTUI()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        ryu = app.ryu
        meta = tui_project / "fleet"
        meta.mkdir()
        ok, detail = fleet.scaffold(meta)
        assert ok, detail
        ryu.open_project(str(meta))
        orch = ryu._session_for_root(meta)
        assert orch is not None

        visible_before = len(ryu.sessions.active.scrollback)
        app._note_to_project(str(tui_project), "api: no movement — worth a look")
        await pilot.pause()

        texts = [r.get("content", "") for r in orch.scrollback if r.get("kind") == "message"]
        assert any("no movement" in t for t in texts), texts
        assert len(ryu.sessions.active.scrollback) == visible_before, (
            "the visible project's transcript must be untouched"
        )


def test_check_in_lands_on_the_orchestrator_not_the_visible_project(tui_project):
    asyncio.run(_test_check_in_lands_on_the_orchestrator_not_the_visible_project(tui_project))
