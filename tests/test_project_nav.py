"""`/open`, `/goto` and `/start` — navigate, create, and keep tabs.

The contract these three verbs exist to hold:

* ``/goto`` is a single step whatever was typed — a known name, a folder ryu
  has never seen, or a name that does not exist yet — and it ends with the
  terminal *on* that project;
* ``/open`` is the same without leaving, so it must never move the terminal;
* ``/start`` is a goto that puts the project to work, and then reports on it.

Two failure modes are worth pinning down because both look like success:

* a name that does not exist being resolved to some *other* existing folder
  (prefix matching, or the workspace dir swallowing a typo in a path);
* a check-in that fires every tick with "still idle", which trains the user
  to ignore check-ins entirely. Silence has to be the default.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import ryu_ai.core as core
from ryu_ai import projects
from ryu_ai.core import Ryu
from ryu_ai.tasks import TaskManager


@pytest.fixture()
def ryu(tmp_path, monkeypatch):
    """A real Ryu in a hermetic home, booted in ``boot/``, with a workspace."""
    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\n"
        "project_name: boot\n"
    )
    boot = tmp_path / "boot"
    boot.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(boot)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("RYU_WORKSPACE", str(workspace))
    monkeypatch.setattr(projects, "_root", lambda: home / ".ryu")
    return Ryu(allow_user_input=False)


def _complete_first_task(root: Path) -> None:
    """Mark one task complete the way the task tool would."""
    tm = TaskManager(root)
    task = tm.get_all_tasks()[0]
    tm.write_task_file(
        task["id"],
        task.get("title", "t"),
        task.get("description", ""),
        atomic=bool(task.get("atomic")),
        status="complete",
        priority=task.get("priority", "medium"),
    )


# ── the workspace directory ─────────────────────────────────────────────


def test_workspace_falls_back_to_env_then_home(ryu, tmp_path, monkeypatch):
    assert ryu.workspace_root() == (tmp_path / "workspace").resolve()
    monkeypatch.delenv("RYU_WORKSPACE")
    assert ryu.workspace_root() == (Path.home() / "projects").resolve()


def test_workspace_dir_in_config_wins_over_env(ryu, tmp_path, monkeypatch):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    ryu.config.workspace_dir = str(chosen)
    monkeypatch.setenv("RYU_WORKSPACE", str(tmp_path / "ignored"))
    assert ryu.workspace_root() == chosen.resolve()


# ── /goto ───────────────────────────────────────────────────────────────


def test_goto_unknown_name_creates_opens_and_switches(ryu, tmp_path):
    """The headline promise: one step, from nothing to working there."""
    ok, detail = ryu.goto_project("brand-new")
    assert ok, detail
    target = (tmp_path / "workspace" / "brand-new").resolve()
    assert target.is_dir(), "the folder must actually exist"
    assert ryu.project_root == target, "the terminal must be ON it, not merely able to"
    assert (target / ".ryu" / "config.yml").exists()
    assert "Created new project" in detail


def test_goto_known_project_does_not_create_anything(ryu, tmp_path):
    alpha = tmp_path / "alpha"
    alpha.mkdir()
    projects.record_project(alpha, "alpha")
    before = sorted(p.name for p in (tmp_path / "workspace").iterdir())
    ok, detail = ryu.goto_project("alpha")
    assert ok, detail
    assert ryu.project_root == alpha.resolve()
    assert sorted(p.name for p in (tmp_path / "workspace").iterdir()) == before


def test_goto_path_with_missing_parent_refuses_to_invent_it(ryu, tmp_path):
    """/goto ~/nowhere is a typo in a path the user believes is real.

    Creating it would turn "I got the path wrong" into a silently empty
    project, which is the mistake hiding rather than being reported.
    """
    ok, detail = ryu.goto_project(str(tmp_path / "no-such-parent" / "proj"))
    assert not ok
    assert "does not exist to create it in" in detail
    assert not (tmp_path / "no-such-parent").exists()


def test_goto_path_with_existing_parent_is_created_there(ryu, tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    ok, detail = ryu.goto_project(str(parent / "child"))
    assert ok, detail
    assert (parent / "child").is_dir()
    assert ryu.project_root == (parent / "child").resolve()


def test_goto_creates_only_under_the_workspace_not_in_cwd(ryu, tmp_path):
    """A bare name must not scatter a folder into whatever the cwd happens to be."""
    ok, detail = ryu.goto_project("scattered")
    assert ok, detail
    assert (tmp_path / "workspace" / "scattered").is_dir()
    assert not (tmp_path / "boot" / "scattered").exists()


def test_goto_file_path_is_refused(ryu, tmp_path):
    afile = tmp_path / "afile"
    afile.write_text("x")
    ok, detail = ryu.goto_project(str(afile))
    assert not ok
    assert "not a directory" in detail


def test_goto_already_there_is_a_noop(ryu):
    before = len(ryu.sessions)
    ok, detail = ryu.goto_project(str(ryu.project_root))
    assert ok
    assert len(ryu.sessions) == before


def test_ambiguous_name_is_refused_not_created(ryu, tmp_path):
    """`None` from the resolver means both "absent" and "ambiguous".

    Creation must only fill in a genuinely unknown name. Reading "matches two
    checkouts" as "does not exist" would build a third folder beside the two
    the user was choosing between — and report success.
    """
    for parent in ("a", "b"):
        d = tmp_path / parent / "web"
        d.mkdir(parents=True)
        projects.record_project(d, "web")
    before = sorted(p.name for p in (tmp_path / "workspace").iterdir())
    ok, detail = ryu.goto_project("web")
    assert not ok
    assert "matches more than one" in detail
    assert sorted(p.name for p in (tmp_path / "workspace").iterdir()) == before


def test_unique_prefix_still_resolves(ryu, tmp_path):
    alpha = tmp_path / "alphabet"
    alpha.mkdir()
    projects.record_project(alpha, "alphabet")
    ok, detail = ryu.goto_project("alph")
    assert ok, detail
    assert ryu.project_root == alpha.resolve()


# ── /open ───────────────────────────────────────────────────────────────


def test_open_does_not_switch(ryu, tmp_path):
    ok, detail = ryu.open_project_any("elsewhere")
    assert ok, detail
    assert (tmp_path / "workspace" / "elsewhere").is_dir()
    assert ryu.project_root == Path.cwd().resolve(), "opening must not move the terminal"


def test_open_path_can_be_reopened_by_name_after_restart(ryu, tmp_path):
    external = tmp_path / "src" / "api"
    external.mkdir(parents=True)
    ok, detail = ryu.open_project_any("../src/api")
    assert ok, detail

    (Path.cwd() / "api").mkdir()
    fresh = Ryu(allow_user_input=False)
    ok, detail = fresh.open_project_any("api")
    assert ok, detail
    assert str(external) in {p["path"] for p in fresh.local_projects()}
    assert not (fresh.workspace_root() / "api").exists()


def test_open_unknown_name_uses_workspace_even_with_cwd_match(ryu):
    (Path.cwd() / "api").mkdir()
    ok, detail = ryu.open_project_any("api")
    assert ok, detail
    assert str(ryu.workspace_root() / "api") in {p["path"] for p in ryu.local_projects()}


def test_open_reuses_an_open_session(ryu, tmp_path):
    ryu.open_project_any("reused")
    before = len(ryu.sessions)
    ok, detail = ryu.open_project_any("reused")
    assert ok
    assert "already open" in detail
    assert len(ryu.sessions) == before


def test_open_creation_message_says_it_created(ryu):
    ok, detail = ryu.open_project_any("fresh")
    assert ok
    assert "Created new project" in detail


# ── /start ──────────────────────────────────────────────────────────────


def test_start_writes_the_goal_as_a_task(ryu, tmp_path):
    ok, detail = ryu.start_project("starter", "add a health endpoint")
    assert ok, detail
    root = (tmp_path / "workspace" / "starter").resolve()
    assert ryu.project_root == root
    tasks = TaskManager(root).get_all_tasks()
    assert len(tasks) == 1
    assert "add a health endpoint" in tasks[0]["title"]
    assert "Watching it now" in detail


def test_start_without_a_goal_arms_no_watch(ryu):
    """Nothing to track means no stall notice 30s later saying nothing happened."""
    ok, detail = ryu.start_project("idle-one")
    assert ok, detail
    assert "Nothing to run yet" in detail
    assert ryu._watches == {}


def test_start_switches_and_creates(ryu, tmp_path):
    ok, detail = ryu.start_project("from-scratch", "build the thing")
    assert ok, detail
    assert (tmp_path / "workspace" / "from-scratch" / ".ryu" / "tasks" / "1.task").exists()


def test_start_without_a_goal_still_watches_existing_tasks(ryu, tmp_path):
    """The resume case: a project that already has tasks is already "started".

    Refusing to watch it because the goal was omitted would mean `/start` on a
    project you are returning to silently does nothing.
    """
    root = tmp_path / "workspace" / "resumed"
    root.mkdir(parents=True)
    TaskManager(root).write_task_file("1", "existing work", "", atomic=True)
    ok, detail = ryu.start_project("resumed")
    assert ok, detail
    assert "Nothing to run yet" not in detail
    assert str(root.resolve()) in ryu._watches


# ── the check-in ────────────────────────────────────────────────────────


def test_watch_is_silent_while_nothing_changes(ryu):
    ryu.start_project("quiet", "do the work")
    assert ryu.poll_watch() == [], "no news is the default"


def test_watch_reports_a_task_ticking_over(ryu, tmp_path):
    ok, _ = ryu.start_project("progress", "do the work")
    assert ok
    root = (tmp_path / "workspace" / "progress").resolve()
    TaskManager(root).write_task_file("2", "second", "", atomic=True, status="pending")
    _complete_first_task(root)
    notes = ryu.poll_watch()
    assert notes, "completing a task is exactly the movement worth reporting"
    text = notes[0][1]
    assert "1/" in text and "complete" in text


def test_watch_reports_completion_once_then_stops(ryu, tmp_path):
    ryu.start_project("done-soon", "do the work")
    root = (tmp_path / "workspace" / "done-soon").resolve()
    _complete_first_task(root)
    first = ryu.poll_watch()
    assert any("looks finished" in text for _, text in first), first
    assert ryu.poll_watch() == [], "a finished watch must not repeat itself"
    assert str(root) in ryu._watches, "the watch stays so the review's next turn still reports"


def _with_orchestrator(ryu, monkeypatch):
    orch = type("Sess", (), {"id": "orch", "messages": []})()
    monkeypatch.setattr(ryu, "orchestrator_session", lambda: orch)
    return orch


def _finish_turn(ryu, root: Path, text: str):
    sess = ryu._session_for_root(root)
    sess.messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
    return sess


def test_started_turn_end_reports_to_orchestrator_with_next_task(ryu, tmp_path, monkeypatch):
    """The reported stall: a /start turn ended and the orchestrator only got
    "no movement for ~30s" instead of a report it could act on."""
    _with_orchestrator(ryu, monkeypatch)
    ryu.start_project("worker", "build the parser")
    root = (tmp_path / "workspace" / "worker").resolve()
    TaskManager(root).write_task_file("2", "write docs", "", atomic=True)
    _complete_first_task(root)
    ryu.poll_watch()
    sess = _finish_turn(ryu, root, "parser built, tests green")
    ryu.flush_replies(sess)
    done = ryu.tool_executor.drain_job_completions(None, "orch")
    assert len(done) == 1
    text = done[0]["text"]
    assert text.startswith("[PROJECT REPORT] worker")
    assert "parser built, tests green" in text
    assert "Tasks: 1/2 complete" in text and "Work on task 2: write docs" in text
    assert "projects(action='next', project='worker')" in text
    for _ in range(core._WATCH_QUIET_TICKS * 2):
        assert ryu.poll_watch() == [], "a reported turn end must not be followed by a stall notice"


def test_dispatched_turn_is_not_double_reported(ryu, tmp_path, monkeypatch):
    _with_orchestrator(ryu, monkeypatch)
    ryu.start_project("disp", "goal")
    root = (tmp_path / "workspace" / "disp").resolve()
    sess = _finish_turn(ryu, root, "ok")
    sess.__dict__["_dispatched_turn"] = True
    ryu.flush_replies(sess)
    assert ryu.tool_executor.drain_job_completions(None, "orch") == []


def test_no_open_tasks_points_at_the_standing_review(ryu, tmp_path, monkeypatch):
    from ryu_ai.fleet import review_prompt

    _with_orchestrator(ryu, monkeypatch)
    ryu.start_project("finished", "goal")
    root = (tmp_path / "workspace" / "finished").resolve()
    _complete_first_task(root)
    assert any("looks finished" in t for _, t in ryu.poll_watch())
    ryu.flush_replies(_finish_turn(ryu, root, "all done"))
    text = ryu.tool_executor.drain_job_completions(None, "orch")[0]["text"]
    assert "none open" in text and "standing review" in text
    path, prompt = ryu.next_dispatch_prompt("finished")
    assert Path(path) == root and prompt == review_prompt()
    # The review writes new tasks: the watch must pick the project up again.
    TaskManager(root).write_task_file("2", "found bug", "", atomic=True)
    assert ryu.next_dispatch_prompt("finished")[1].startswith("Work on task 2: found bug")
    assert ryu.next_dispatch_prompt("finished", review=True)[1] == review_prompt()


def test_review_fallback_runs_once_per_task_state(ryu, tmp_path, monkeypatch):
    """A review that adds no tasks must not be re-dispatched forever."""
    from ryu_ai.fleet import review_prompt

    _with_orchestrator(ryu, monkeypatch)
    ryu.start_project("looping", "goal")
    root = (tmp_path / "workspace" / "looping").resolve()
    _complete_first_task(root)
    assert ryu.next_dispatch_prompt("looping")[1] == review_prompt()
    assert ryu.next_dispatch_prompt("looping") == (str(root), "")
    assert "already ran" in ryu.next_step_hint(root)
    assert ryu.next_dispatch_prompt("looping", review=True)[1] == review_prompt()
    TaskManager(root).write_task_file("2", "found", "", atomic=True, status="complete")
    assert ryu.next_dispatch_prompt("looping")[1] == review_prompt(), "new task state re-arms the review"


def test_start_without_goal_kicks_off_review_when_nothing_open(ryu, tmp_path):
    """The reported bug: `/start` on a finished or task-less project did nothing."""
    from ryu_ai.fleet import review_prompt

    finished = tmp_path / "workspace" / "finished"
    finished.mkdir(parents=True)
    TaskManager(finished).write_task_file("1", "old", "", atomic=True, status="complete")
    assert ryu.kickoff_prompt(finished) == review_prompt()

    untracked = tmp_path / "workspace" / "untracked"
    untracked.mkdir()
    (untracked / "main.py").write_text("print(1)\n")
    ok, detail = ryu.start_project("untracked")
    assert ok and "Nothing to run yet" not in detail
    assert str(untracked.resolve()) in ryu._watches, "the review turn must report back"
    assert ryu.kickoff_prompt(untracked) == review_prompt()

    assert ryu.kickoff_prompt(finished, "explicit goal") == "explicit goal"

    empty = tmp_path / "workspace" / "empty"
    empty.mkdir()
    assert ryu.kickoff_prompt(empty) == "", "a brand-new empty project has nothing to review"


def test_unsplit_open_task_is_dispatched_not_reported_blocked(ryu, tmp_path, monkeypatch):
    _with_orchestrator(ryu, monkeypatch)
    ryu.start_project("big", "goal")
    root = (tmp_path / "workspace" / "big").resolve()
    _complete_first_task(root)
    TaskManager(root).write_task_file("2", "epic", "plan it", atomic=False)
    hint = ryu.next_step_hint(root)
    assert "blocked" not in hint and "Work on task 2: epic" in hint
    assert ryu.next_dispatch_prompt("big")[1].startswith("Work on task 2: epic")


def test_orchestrator_prompt_forbids_redoing_peer_work():
    from ryu_ai import fleet

    text = (Path(fleet.__file__).parent / "templates" / "orchestrator_prompt.txt").read_text()
    assert "never redo a peer's work with your own shell" in text


def test_review_prompt_is_rigorous_and_ends_in_tasks():
    from ryu_ai.fleet import review_prompt

    text = review_prompt()
    for must in ("task_create", "regression test", "path:line", "definition of done", "subagents"):
        assert must in text, must
    assert len(text.split()) < 450, "the review brief is word-budgeted"


def test_watch_reports_a_stall_exactly_once(ryu, tmp_path):
    ryu.start_project("stalled", "do the work")
    # Burn the quiet ticks without touching messages or tasks.
    for _ in range(core._WATCH_QUIET_TICKS - 1):
        assert ryu.poll_watch() == []
    notes = ryu.poll_watch()
    assert len(notes) == 1
    assert "no movement" in notes[0][1]
    assert "worth a look" in notes[0][1]
    # Repeating it every tick afterwards is the noise that kills check-ins.
    for _ in range(core._WATCH_QUIET_TICKS * 3):
        assert ryu.poll_watch() == []


def test_watch_movement_clears_the_stall_count(ryu, tmp_path):
    ryu.start_project("busy", "do the work")
    root = (tmp_path / "workspace" / "busy").resolve()
    for _ in range(core._WATCH_QUIET_TICKS - 1):
        ryu.poll_watch()
    sess = ryu._session_for_root(root)
    sess.messages.append({"role": "user", "content": [{"type": "text", "text": "still here"}]})
    assert ryu.poll_watch() == [], "movement resets the timer instead of reporting a stall"
    for _ in range(core._WATCH_QUIET_TICKS - 1):
        ryu.poll_watch()
    assert ryu.poll_watch(), "the stall must still be reported after the reset"


def test_closing_the_session_retires_the_watch(ryu, tmp_path):
    ryu.start_project("closing", "do the work")
    root = (tmp_path / "workspace" / "closing").resolve()
    sess = ryu._session_for_root(root)
    assert ryu.sessions.switch(sess.id)
    ryu.sessions.close(sess.id)
    assert ryu.poll_watch() == []
    assert str(root) not in ryu._watches


# ── the slash surface ───────────────────────────────────────────────────


def test_open_goto_and_start_are_declared_and_routable():
    """A handler branch with no registry entry is unreachable — a real bug here."""
    from ryu_ai import commands as cmdreg

    for name in ("open", "goto", "start"):
        cmd = cmdreg.get(name)
        assert cmd is not None, f"/{name} is missing from the registry"
        assert cmd.name == name
        assert hasattr(Ryu, cmd.handler), f"/{name} points at a missing handler"


def test_legacy_goto_aliases_route_to_goto():
    from ryu_ai import commands as cmdreg

    for alias in ("go", "cd", "switch"):
        res = cmdreg.resolve(f"/{alias} somewhere")
        assert res.ok, alias
        assert res.command.name == "goto", alias


def test_cmd_goto_reports_creation_in_the_reply(ryu):
    out = ryu._cmd_goto("via-slash")
    assert "Created new project" in out
    assert ryu.project_root.name == "via-slash"


def test_cmd_open_reports_but_does_not_switch(ryu):
    out = ryu._cmd_open("opened-via-slash")
    assert "Created new project" in out
    assert ryu.project_root == Path.cwd().resolve()


def test_cmd_start_echoes_the_watch_promise(ryu):
    out = ryu._cmd_start("started-via-slash do the work")
    assert "Watching it now" in out
    assert ryu.project_root.name == "started-via-slash"


def test_usage_text_mentions_the_workspace(ryu, tmp_path):
    assert str(tmp_path / "workspace") in ryu._cmd_goto("")
    assert str(tmp_path / "workspace") in ryu._cmd_open("")
    assert str(tmp_path / "workspace") in ryu._cmd_start("")


# ── where a check-in lands ──────────────────────────────────────────────


def test_orchestrator_session_absent_when_no_meta_project_is_open(ryu):
    assert ryu.orchestrator_session() is None


def test_orchestrator_session_is_found_by_its_marker(ryu, tmp_path):
    from ryu_ai import fleet

    meta = tmp_path / "fleet"
    meta.mkdir()
    ok, detail = fleet.scaffold(meta)
    assert ok, detail
    ryu.open_project(str(meta))
    sess = ryu.orchestrator_session()
    assert sess is not None
    assert Path(sess.project_root) == meta.resolve()
    assert sess is not ryu.sessions.active, "opening must not switch"


def test_orchestrator_session_ignores_ordinary_projects(ryu, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    ryu.open_project(str(plain))
    assert ryu.orchestrator_session() is None
