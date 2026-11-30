"""Many projects, one ryu process.

The premise this file pins down: a project is a *bundle* (config, backend,
``.ryu``, task store), and a session is a bundle plus a conversation. So "work
on another folder" is a session switch, not a second process — and that means
opening, switching and handing out work must all move the bundle, not just a
``cwd``.

The failure modes worth locking down are the quiet ones:

* ``open_project`` returning the existing session but rebuilding its context
  against the *wrong* project;
* ``switch_project`` moving ``project_root`` while ``data_root`` stays behind, so
  the terminal reads one project's tasks and writes another's memory;
* ``give_task`` writing into the project the terminal is on rather than the one
  named, which looks like success and silently loses the work.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ryu_ai import projects
from ryu_ai.core import Ryu


@pytest.fixture()
def ryu(tmp_path, monkeypatch):
    """A real Ryu in a hermetic home, booted in ``boot/`` with siblings ready."""
    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\n"
        "project_name: boot\n"
    )
    boot = tmp_path / "boot"
    boot.mkdir()
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(boot)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(projects, "_root", lambda: home / ".ryu")
    return Ryu(allow_user_input=False)


def test_boot_project_is_the_only_local_project(ryu):
    local = ryu.local_projects()
    assert len(local) == 1
    assert local[0]["active"] is True
    assert local[0]["path"] == str(ryu.project_root)


def test_open_project_adds_a_session_without_switching(ryu, tmp_path):
    alpha = tmp_path / "alpha"
    ok, detail = ryu.open_project(str(alpha))
    assert ok, detail
    assert ryu.project_root != alpha.resolve(), "opening must not switch"
    assert {e["name"] for e in ryu.local_projects()} == {"boot", "alpha"}
    assert next(e for e in ryu.local_projects() if e["active"])["name"] == "boot"


def test_open_project_reuses_an_existing_session(ryu, tmp_path):
    alpha = tmp_path / "alpha"
    ryu.open_project(str(alpha))
    before = len(ryu.sessions)
    ok, detail = ryu.open_project(str(alpha))
    assert ok
    assert "already open" in detail
    assert len(ryu.sessions) == before, "re-opening must not duplicate the session"


def test_open_project_rejects_a_non_directory(ryu, tmp_path):
    ok, detail = ryu.open_project(str(tmp_path / "nope"))
    assert not ok
    assert "not a directory" in detail


def test_opened_session_carries_the_targets_bundle(ryu, tmp_path):
    """An unswitched session is never run through ``_on_session_switched``.

    It therefore has to be *built* against the target's config/backend, or it
    would run on the boot project's bundle for as long as it sat in the
    background — reading one project's config while working in another.
    """
    alpha = tmp_path / "alpha"
    ryu.open_project(str(alpha))
    sess = next(s for s in ryu.sessions.ordered() if s.project_root == str(alpha.resolve()))
    assert Path(sess.context_mgr.config.data_root) == alpha.resolve() / ".ryu"


def test_switch_project_moves_root_and_bundle(ryu, tmp_path):
    alpha = tmp_path / "alpha"
    ok, detail = ryu.switch_project(str(alpha))
    assert ok, detail
    assert ryu.project_root == alpha.resolve()
    # The bundle is the half that is easy to miss: tasks and memory live under
    # data_root, so a switch that leaves it behind writes to the wrong project.
    assert Path(ryu.config.data_root) == alpha.resolve() / ".ryu"
    assert next(e for e in ryu.local_projects() if e["active"])["path"] == str(alpha.resolve())


def test_switch_project_opens_it_when_needed(ryu, tmp_path):
    beta = tmp_path / "beta"
    assert not any(e["name"] == "beta" for e in ryu.local_projects())
    ok, detail = ryu.switch_project(str(beta))
    assert ok, detail
    assert ryu.project_root == beta.resolve()


def test_switch_by_name_resolves_a_sibling_path(ryu, tmp_path):
    ryu.open_project(str(tmp_path / "alpha"))
    ok, detail = ryu.switch_project("alpha")
    assert ok, detail
    assert ryu.project_root == (tmp_path / "alpha").resolve()


def test_switch_by_name_resolves_a_known_project(ryu, tmp_path):
    """A folder ryu has run in before is switchable without opening it first."""
    projects.record_project(tmp_path / "beta", "beta")
    ok, detail = ryu.switch_project("beta")
    assert ok, detail
    assert ryu.project_root == (tmp_path / "beta").resolve()


def test_switch_to_unknown_project_fails_loudly(ryu):
    ok, detail = ryu.switch_project("definitely-not-a-project")
    assert not ok
    assert "No project matching" in detail


def test_switch_to_current_project_is_a_noop(ryu):
    before = len(ryu.sessions)
    ok, detail = ryu.switch_project(str(ryu.project_root))
    assert ok
    assert "Already on" in detail
    assert len(ryu.sessions) == before


def test_give_task_writes_into_the_named_project_only(ryu, tmp_path):
    alpha = tmp_path / "alpha"
    # A project is addressable by name once ryu knows it: either because a
    # terminal has run there (which is what this records) or because it is open
    # here. Guessing at unregistered sibling folders is exactly what the name
    # resolver refuses to do.
    projects.record_project(alpha, "alpha")
    ok, detail = ryu.give_task("alpha", "add retries", "retry on 500")
    assert ok, detail
    task_files = sorted((alpha / ".ryu" / "tasks").glob("*.task"))
    assert len(task_files) == 1
    body = task_files[0].read_text()
    assert "add retries" in body
    assert "retry on 500" in body
    # The boot project must be untouched: writing there would look identical in
    # the reply while silently putting the work in the wrong folder.
    assert not (ryu.project_root / ".ryu" / "tasks").exists()


def test_give_task_rejects_an_unknown_project(ryu):
    ok, detail = ryu.give_task("never-heard-of-it", "do something")
    assert not ok
    assert "No project matching" in detail


def test_give_task_requires_a_title(ryu, tmp_path):
    projects.record_project(tmp_path / "alpha", "alpha")
    ok, detail = ryu.give_task("alpha", "   ")
    assert not ok
    assert "title" in detail.lower()
    # A blank title must be reported as such, not as a project-resolution
    # failure — the two send the user looking in completely different places.
    assert "No project" not in detail


def test_give_task_numbering_continues_per_project(ryu, tmp_path):
    projects.record_project(tmp_path / "alpha", "alpha")
    projects.record_project(tmp_path / "beta", "beta")
    ryu.give_task("alpha", "first")
    ryu.give_task("alpha", "second")
    ok, detail = ryu.give_task("beta", "unrelated")
    assert ok, detail
    assert "Task 1" in detail, "task ids are per project, not global"


# ── the slash surface ───────────────────────────────────────────────────


def test_projects_local_lists_what_is_open(ryu, tmp_path):
    ryu.open_project(str(tmp_path / "alpha"))
    out = ryu._cmd_projects("local")
    assert "Projects open here (2)" in out
    assert "alpha" in out
    assert "▸" in out, "the active project must be marked"


def test_projects_go_switches(ryu, tmp_path):
    out = ryu._cmd_projects(f"go {tmp_path / 'beta'}")
    assert "Switched to beta" in out, out
    assert ryu.project_root == (tmp_path / "beta").resolve()


def test_projects_open_does_not_switch(ryu, tmp_path):
    out = ryu._cmd_projects(f"open {tmp_path / 'alpha'}")
    assert "Opened alpha" in out, out
    assert ryu.project_root == Path.cwd().resolve()


def test_projects_task_writes_the_task(ryu, tmp_path):
    projects.record_project(tmp_path / "alpha", "alpha")
    out = ryu._cmd_projects("task alpha fix the thing")
    assert "Task 1 added to alpha" in out, out
    assert (tmp_path / "alpha" / ".ryu" / "tasks" / "1.task").exists()


def test_new_subcommands_are_declared_and_routable():
    """A handler branch with no ``Sub`` entry is unreachable — a real bug here.

    ``resolve_sub`` only recognises declared names; anything else falls through
    to the default branch and silently prints the fleet instead of doing the
    job. So every branch added to ``_cmd_projects`` must also be declared.
    """
    from ryu_ai import commands as cmdreg

    cmd = cmdreg.get("projects")
    for name in ("local", "open", "go", "task"):
        assert any(s.name == name for s in cmd.subs), f"{name} is handled but not declared"
        sub, _rest = cmdreg.resolve_sub(cmd, f"{name} arg")
        assert sub == name, (name, sub)


# ---------------------------------------------------------------------------
# Mid-turn navigation: the turn's session is PINNED.
#
# Navigating to another project while a turn runs used to be refused outright
# ("wait for the current turn to finish"). Lifting that guard is only safe if
# the in-flight turn keeps writing — and keeps running its tools — in the
# conversation and project it started in. These pin that contract.
# ---------------------------------------------------------------------------


def test_pinned_session_holds_messages_across_a_switch(ryu, tmp_path):
    """A mid-turn project switch must not redirect the reply into the new chat."""
    ryu.open_project(str(tmp_path / "alpha"))
    origin = ryu.sessions.active
    ryu._pinned_session = origin
    try:
        ryu.messages.append({"role": "user", "content": "work for boot"})
        ok, detail = ryu.switch_project(str(tmp_path / "alpha"))
        assert ok, detail
        assert ryu.sessions.active is not origin, "the view should have moved"
        # ... but the turn still appends to the conversation it started in.
        ryu.messages.append({"role": "assistant", "content": "reply for boot"})
        assert [m["content"] for m in origin.messages] == ["work for boot", "reply for boot"]
        assert ryu.sessions.active.messages == [], "nothing leaks into the new project"
    finally:
        ryu._pinned_session = None


def test_pinned_session_holds_project_root(ryu, tmp_path):
    """Tool calls mid-turn must act in the project the turn began in.

    ``project_root`` is what every filesystem tool resolves against, so if it
    followed the live active session a mid-turn switch would silently run bash
    and edits in the wrong tree.
    """
    alpha = tmp_path / "alpha"
    ryu.open_project(str(alpha))
    boot_root = ryu.project_root
    origin = ryu.sessions.active
    ryu._pinned_session = origin
    try:
        ok, _ = ryu.switch_project(str(alpha))
        assert ok
        assert ryu.sessions.active.project_root == str(alpha.resolve())
        assert ryu.project_root == boot_root, "the turn's tools must stay in its own project"
    finally:
        ryu._pinned_session = None


def test_pin_release_restores_live_session(ryu, tmp_path):
    """Clearing the pin is what makes the UI follow navigation again."""
    alpha = tmp_path / "alpha"
    ryu.open_project(str(alpha))
    ryu._pinned_session = ryu.sessions.active
    ok, _ = ryu.switch_project(str(alpha))
    assert ok
    ryu._pinned_session = None
    assert ryu.messages is ryu.sessions.active.messages
    assert ryu.project_root == alpha.resolve()
    assert ryu.context_mgr is ryu.sessions.active.context_mgr


def test_context_mgr_is_pinned_too(ryu, tmp_path):
    """Context eviction mid-turn must prune the turn's conversation, not the view's."""
    ryu.open_project(str(tmp_path / "alpha"))
    origin = ryu.sessions.active
    ryu._pinned_session = origin
    try:
        ryu.switch_project(str(tmp_path / "alpha"))
        assert ryu.context_mgr is origin.context_mgr
        assert ryu.context_mgr is not ryu.sessions.active.context_mgr
    finally:
        ryu._pinned_session = None


def test_switch_moves_the_executors_project_state(ryu, tmp_path):
    """The executor is built once; three of its fields are per project.

    A session switched to a project with a wider ``tool_set`` must be able to
    call the tools that project offers, and must run under *that* project's
    ``permission_mode`` rather than the grant it booted with.
    """
    alpha = tmp_path / "alpha"
    (alpha / ".ryu").mkdir(parents=True)
    (alpha / ".ryu" / "config.yml").write_text(
        "project_name: alpha\ntool_set: complete\npermission_mode: plan\n"
    )
    boot_tools = len(ryu.config.tools)
    boot_mode = ryu.tool_executor.permissions.mode
    assert boot_mode != "plan", "fixture assumption: boot is not already plan"

    assert ryu.switch_project(str(alpha))[0]
    executor = ryu.tool_executor

    assert len(ryu.config.tools) != boot_tools, "fixture assumption: alpha differs"
    assert len(executor._tool_def_index) == len(ryu.config.tools)
    assert executor.permissions.mode == "plan"
    assert executor.task_mgr.root == alpha.resolve()


def test_switch_rebuilds_the_tool_index_even_when_the_count_matches(ryu, tmp_path):
    """A same-size tool set must still be re-indexed, not just a different one.

    The index used to be rebuilt only when the list *length* changed, so two
    projects with different tools but the same count kept the boot index for
    the life of the process.
    """
    alpha = tmp_path / "alpha"
    (alpha / ".ryu").mkdir(parents=True)
    boot_set = ryu.config.tool_set
    (alpha / ".ryu" / "config.yml").write_text(f"project_name: alpha\ntool_set: {boot_set or 'min'}\n")
    before = dict(ryu.tool_executor._tool_def_index)
    assert ryu.switch_project(str(alpha))[0]
    after = ryu.tool_executor._tool_def_index
    assert after is not before, "index object must be replaced on switch"
    assert set(after) == {t.get("name") for t in ryu.config.tools if t.get("name")}


def test_orchestration_space_is_a_virtual_project_of_its_own(ryu, tmp_path, monkeypatch):
    """`/orchestrate space` must not park the orchestrator in a real checkout.

    Coordinating projects is not work on one of them, so its tasks, agents and
    ``.ryu`` get a home under ``~/.ryu/orchestration`` — outside every project —
    and re-entering it is a plain switch, not a second scaffold.
    """
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    ok, message, sess = ryu.enter_orchestration_space()
    assert ok, message
    space = home / ".ryu" / "orchestration"
    assert ryu.project_root == space.resolve()
    assert sess is not None and Path(sess.project_root) == space.resolve()
    assert (space / ".ryu" / "system_prompt.txt").is_file(), "the persona must be scaffolded"
    assert ryu.tool_executor.task_mgr.get_tasks_dir() == space.resolve() / ".ryu" / "tasks"

    ok, again, sess2 = ryu.enter_orchestration_space()
    assert ok and sess2 is sess, f"re-entry must reuse the session: {again}"
    assert again.startswith("Already on")


def test_task_store_follows_the_turn_not_the_visible_project(ryu, tmp_path):
    """Two concurrent turns must write tasks into their OWN projects.

    The executor cached one ``TaskManager`` and re-pointed it on switch, which
    is process-wide state: a turn pinned to B rebound it while A's in-flight
    ``task_create`` was running, so A's task landed in B's store.
    """
    alpha = tmp_path / "alpha"
    ryu.open_project(str(alpha))
    boot = ryu.sessions.active
    ryu._pinned_session = boot
    try:
        assert ryu.switch_project(str(alpha))[0]
        # The pinned turn is still on boot, so its task store must be boot's.
        assert ryu.tool_executor.task_mgr.get_tasks_dir() == Path(boot.project_root or tmp_path).resolve() / ".ryu" / "tasks"
    finally:
        ryu._pinned_session = None
    assert ryu.tool_executor.task_mgr.get_tasks_dir() == alpha.resolve() / ".ryu" / "tasks"


@pytest.fixture()
def orch_ryu(tmp_path, monkeypatch):
    """A Ryu booted the way `ryu` launches: rooted in the orchestration space."""
    from ryu_ai.fleet import ensure_orchestration_space

    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\n"
    )
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "alpha")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(projects, "_root", lambda: home / ".ryu")
    ok, root, created = ensure_orchestration_space()
    assert ok and created, root
    return Ryu(allow_user_input=False, project_root=root)


def test_boot_root_is_the_orchestration_space_not_the_cwd(orch_ryu, tmp_path):
    space = (tmp_path / "home" / ".ryu" / "orchestration").resolve()
    assert orch_ryu.project_root == space
    assert Path(orch_ryu.config.data_root) == space / ".ryu"
    assert orch_ryu.config.tool_set == "orchestrator"
    assert orch_ryu.orchestrator_session() is orch_ryu.sessions.active
    ok, again, _ = orch_ryu.enter_orchestration_space()
    assert ok and again.startswith("Already on"), again


def test_close_from_inside_a_project_returns_to_the_orchestrator(orch_ryu, tmp_path):
    alpha = (tmp_path / "alpha").resolve()
    assert orch_ryu.switch_project(str(alpha))[0]
    orch_ryu.messages.append({"role": "user", "content": "remember me"})
    ok, detail = orch_ryu.close_project()
    assert ok, detail
    assert orch_ryu.sessions.active is orch_ryu.orchestrator_session()
    assert {e["name"] for e in orch_ryu.local_projects()} == {"orchestration"}
    assert orch_ryu._workspaces.get(alpha) is None, "a closed project must reload its config on reopen"
    from ryu_ai.conversations import ConversationStore

    assert ConversationStore(alpha / ".ryu" / "conversations").list(), "conversation archived in the project"


def test_close_named_project_from_the_orchestrator(orch_ryu, tmp_path):
    assert orch_ryu.open_project(str(tmp_path / "alpha"))[0]
    assert orch_ryu.open_project(str(tmp_path / "beta"))[0]
    before = orch_ryu.sessions.active_id
    assert "Closed alpha" in orch_ryu._cmd_close("alpha")
    assert orch_ryu.sessions.active_id == before
    assert {e["name"] for e in orch_ryu.local_projects()} == {"orchestration", "beta"}
    out = orch_ryu.tool_executor._exec_projects({"action": "close", "project": "beta"})
    assert out == "Closed beta.", out


def test_close_refuses_the_orchestrator_and_busy_projects(orch_ryu, tmp_path):
    assert orch_ryu._cmd_close("").startswith("Error: The orchestrator cannot be closed")
    assert orch_ryu.open_project(str(tmp_path / "alpha"))[0]
    sess = orch_ryu._session_for_root((tmp_path / "alpha").resolve())
    orch_ryu.__dict__.setdefault("_busy_sessions", set()).add(sess.id)
    assert "mid-turn" in orch_ryu._cmd_close("alpha")
    assert orch_ryu._session_for_root((tmp_path / "alpha").resolve()) is sess
    assert orch_ryu._cmd_close("nope").startswith("Error: No open project")


def test_launch_refuses_a_second_orchestrator(tmp_path, monkeypatch):
    import tui
    from ryu_ai.ipc import ControlServer

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tui._orchestrator_boot_root()
    assert root == (tmp_path / "home" / ".ryu" / "orchestration").resolve()
    server = ControlServer(projects.socket_path_for(root), lambda payload: {"ok": True})
    server.start()
    try:
        with pytest.raises(SystemExit) as exc:
            tui._orchestrator_boot_root()
        assert exc.value.code == 1
    finally:
        server.stop()


def test_orchestration_space_becomes_the_orchestrator_session(ryu, tmp_path, monkeypatch):
    """Check-ins are addressed to the meta project, so the space must be findable.

    ``orchestrator_session`` scans open sessions for a scaffolded meta project.
    If `/orchestrate space` produced a session it could not recognise, a stalled
    project would have nobody to report to and the note would be dropped.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ok, message, _sess = ryu.enter_orchestration_space()
    assert ok, message
    assert ryu.orchestrator_session() is not None
