"""Tests for interactive top-level sessions (SessionManager + Ryu delegation)."""

from __future__ import annotations

from pathlib import Path

from ryu_ai.context import ContextManager
from ryu_ai.sessions import SessionManager
from ryu_ai.tools import ToolExecutor

from .conftest import FakeBackend


def _mgr(base_config):
    api = FakeBackend([])
    return SessionManager(ContextManager(base_config, api)), api


def test_main_session_exists(base_config):
    mgr, _ = _mgr(base_config)
    assert mgr.active_id == "0"
    assert mgr.active.name == "main"
    assert mgr.is_main()
    assert len(mgr) == 1


def test_create_and_switch(base_config):
    mgr, api = _mgr(base_config)
    s = mgr.create(ContextManager(base_config, api), name="alpha")
    assert s.id == "1"
    assert mgr.active_id == "0"
    assert mgr.switch("1")
    assert mgr.active_id == "1"
    assert mgr.active.name == "alpha"


def test_switch_unknown_returns_false(base_config):
    mgr, _ = _mgr(base_config)
    assert mgr.switch("99") is False
    assert mgr.active_id == "0"


def test_sessions_have_independent_messages(base_config):
    mgr, api = _mgr(base_config)
    mgr.active.messages.append({"role": "user", "content": "main-msg"})
    s = mgr.create(ContextManager(base_config, api), name="b")
    mgr.switch(s.id)
    assert mgr.active.messages == []
    mgr.active.messages.append({"role": "user", "content": "b-msg"})
    mgr.switch("0")
    assert len(mgr.active.messages) == 1
    assert mgr.active.messages[0]["content"] == "main-msg"


def test_cannot_close_main(base_config):
    mgr, _ = _mgr(base_config)
    ok, msg = mgr.close("0")
    assert not ok
    assert "main" in msg.lower()


def test_close_active_falls_back(base_config):
    mgr, api = _mgr(base_config)
    a = mgr.create(ContextManager(base_config, api), name="a")
    b = mgr.create(ContextManager(base_config, api), name="b")
    mgr.switch(b.id)
    ok, _ = mgr.close(b.id)
    assert ok
    assert mgr.active_id == a.id
    assert not mgr.exists(b.id)


def test_close_inactive_keeps_active(base_config):
    mgr, api = _mgr(base_config)
    a = mgr.create(ContextManager(base_config, api), name="a")
    mgr.switch("0")
    ok, _ = mgr.close(a.id)
    assert ok
    assert mgr.active_id == "0"


def test_rename(base_config):
    mgr, _ = _mgr(base_config)
    assert mgr.rename("0", "primary")
    assert mgr.active.name == "primary"
    assert not mgr.rename("nope", "x")


def test_snapshot_shape(base_config):
    mgr, api = _mgr(base_config)
    mgr.create(ContextManager(base_config, api), name="a")
    snap = mgr.snapshot(api.count_tokens_estimate)
    assert len(snap) == 2
    assert snap[0]["main"] is True
    assert snap[0]["active"] is True
    assert snap[1]["main"] is False
    assert snap[1]["active"] is False
    assert {"id", "name", "messages", "tokens", "system_mode"} <= set(snap[0])


def test_ryu_delegates_to_active_session(base_config):
    """Ryu.messages / context_mgr / system_mode route to the active session."""
    from ryu_ai.core import Ryu

    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.api = FakeBackend([])
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.tool_executor = ToolExecutor(ryu)

    ryu.messages = []
    ryu.messages.append({"role": "user", "content": "hi"})
    assert ryu.messages is ryu.sessions.active.messages
    assert len(ryu.messages) == 1

    new = ryu.new_session("worker")
    ryu.sessions.switch(new.id)
    assert ryu.messages == []
    ryu.system_mode = "plan"
    assert ryu.sessions.active.system_mode == "plan"

    ryu.sessions.switch("0")
    assert len(ryu.messages) == 1
    assert ryu.system_mode == "code"


def test_cmd_session_list_and_new(base_config):
    from ryu_ai.core import Ryu

    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.api = FakeBackend([])
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.tool_executor = ToolExecutor(ryu)

    out = ryu._cmd_session("list")
    assert "main" in out
    out = ryu._cmd_session("new beta")
    assert "beta" in out
    assert ryu.sessions.active.name == "beta"
    out = ryu._cmd_session("switch 0")
    assert ryu.sessions.active_id == "0"


# ── the project dimension ───────────────────────────────────────────────
# A session may be rooted at a project other than the one this process booted
# in. The design decision under test throughout: only *acting* state follows
# that root (bash, tasks, sandbox, metadata, {{ cwd }}). ``data_root`` — memory,
# conversations, trace, audit — deliberately does not, so knowledge is shared
# across projects.


def test_session_project_root_defaults_to_unset(base_config):
    """An unconfigured session must be byte-for-byte the old behaviour."""
    mgr, _ = _mgr(base_config)
    assert mgr.active.project_root is None


def test_manager_records_default_root_and_new_sessions_inherit_it(base_config):
    mgr = SessionManager(ContextManager(base_config, FakeBackend([])), project_root="/tmp/a")
    assert mgr.active.project_root == "/tmp/a"
    child = mgr.create(ContextManager(base_config, FakeBackend([])), name="child")
    assert child.project_root == "/tmp/a"


def test_create_can_override_the_root(base_config):
    mgr = SessionManager(ContextManager(base_config, FakeBackend([])), project_root="/tmp/a")
    child = mgr.create(ContextManager(base_config, FakeBackend([])), name="b", project_root="/tmp/b")
    assert child.project_root == "/tmp/b"
    assert mgr.active.project_root == "/tmp/a"


def test_switch_fires_the_owner_hook(base_config):
    """Every active-session change must notify, or project caches go stale."""
    mgr, api = _mgr(base_config)
    seen = []
    mgr.on_switch = lambda sess: seen.append(sess.id)
    mgr.create(ContextManager(base_config, api), name="beta")
    assert mgr.switch("1")
    assert seen == ["1"]
    # Switching to the already-active session is not a change.
    assert mgr.switch("1")
    assert seen == ["1"]


def test_close_fallback_fires_the_owner_hook(base_config):
    """A close can change the active session too — without the same bug."""
    mgr, api = _mgr(base_config)
    seen = []
    mgr.create(ContextManager(base_config, api), name="beta")
    mgr.on_switch = lambda sess: seen.append(sess.id)
    mgr.switch("1")
    seen.clear()
    mgr.close("1")
    assert seen == ["0"]
    assert mgr.active_id == "0"


def test_failing_hook_does_not_leave_the_pointer_half_switched(base_config):
    """A broken cache reset must not strand the active pointer."""
    mgr, api = _mgr(base_config)
    mgr.create(ContextManager(base_config, api), name="beta")

    def boom(_sess):
        raise RuntimeError("cache reset failed")

    mgr.on_switch = boom
    assert mgr.switch("1") is True
    assert mgr.active_id == "1"


def _bare_ryu(base_config, project_root):
    """A Ryu with only the attributes ``project_root``/``_on_session_switched`` touch."""
    from ryu_ai.core import Ryu

    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.tools = []
    ryu.api = FakeBackend([])
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api), project_root=str(project_root))
    ryu.tool_executor = ToolExecutor(ryu)
    return ryu


def test_ryu_project_root_follows_the_active_session(base_config, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ryu = _bare_ryu(base_config, a)
    assert ryu.project_root == a

    sess = ryu.new_session(name="other", project_root=str(b))
    ryu.sessions.switch(sess.id)
    assert ryu.project_root == b
    # And back again, without needing a re-point.
    ryu.sessions.switch("0")
    assert ryu.project_root == a


def test_switching_repoints_sandbox_and_sticky_cwd(base_config, tmp_path):
    """Both are *derived on read*, so a switch cannot be missed.

    An eager re-point on switch has to be wired to the switch, and a missed
    wiring is silent: the sandbox would keep project A's write roots while the
    UI showed project B. Deriving on read makes the stale state unreachable.
    """
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ryu = _bare_ryu(base_config, a)
    executor = ryu.tool_executor
    executor.sandbox.project_root = a
    # A cd captured while project A was active.
    executor._set_sticky_cwd(str(a))

    sess = ryu.new_session(name="other", project_root=str(b))
    ryu.sessions.switch(sess.id)

    # Reading the sandbox now reports the new project.
    assert executor.sandbox.project_root == b
    # And the sticky cwd from A is not reused: a bare command runs in B.
    run_cwd, err = executor._resolve_bash_cwd(None)
    assert err is None
    assert run_cwd == str(b)


def test_sticky_cwd_survives_a_cd_inside_the_project(base_config, tmp_path):
    """Deriving must not throw away the resume behaviour it exists for."""
    a = tmp_path / "a"
    sub = a / "sub"
    sub.mkdir(parents=True)
    ryu = _bare_ryu(base_config, a)
    executor = ryu.tool_executor
    executor._set_sticky_cwd(str(sub))
    run_cwd, err = executor._resolve_bash_cwd(None)
    assert err is None
    assert run_cwd == str(sub)


def test_bash_defaults_to_the_session_root_not_the_process_cwd(base_config, tmp_path):
    """The bug this prevents: a session in B running commands in A.

    The process cwd is fixed at launch, so any tool that falls back to it runs
    in the project this terminal booted in — silently wrong for every other
    session.
    """
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ryu = _bare_ryu(base_config, a)
    ryu.sessions.active.project_root = str(b)

    run_cwd, err = ryu.tool_executor._resolve_bash_cwd(None)
    assert err is None
    assert run_cwd == str(b)
    assert run_cwd != str(Path.cwd())


def test_relative_bash_cwd_resolves_against_the_session_root(base_config, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "sub").mkdir(parents=True)
    b.mkdir()
    ryu = _bare_ryu(base_config, a)
    ryu.sessions.active.project_root = str(b)
    # ``sub`` exists only under A; resolving against B must fail rather than
    # quietly landing in A's copy.
    run_cwd, err = ryu.tool_executor._resolve_bash_cwd("sub")
    assert run_cwd is None
    assert "sub" in err


def test_sandbox_write_roots_follow_the_session_project(base_config, tmp_path):
    from ryu_ai.sandbox import SandboxPolicy

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    base_config.sandbox_mode = "workspace"
    policy_a = SandboxPolicy.from_config(base_config, project_root=a)
    policy_b = SandboxPolicy.from_config(base_config, project_root=b)
    assert policy_a.project_root == a
    assert policy_b.project_root == b
    assert a.resolve() in policy_a._write_roots()
    assert a.resolve() not in policy_b._write_roots()


def test_tasks_are_read_from_the_session_project(base_config, tmp_path):
    from ryu_ai.tasks import TaskManager

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert TaskManager(a).get_tasks_dir() != TaskManager(b).get_tasks_dir()
    assert TaskManager(a).get_tasks_dir().is_relative_to(a)


def test_cmd_session_root_moves_the_active_session(base_config, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ryu = _bare_ryu(base_config, a)

    out = ryu._cmd_session(f"root {b}")
    assert "now works in" in out
    assert ryu.project_root == b

    out = ryu._cmd_session("root -")
    assert "back to the process root" in out
    assert ryu.project_root == a


def test_cmd_session_root_rejects_a_file(base_config, tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    f = tmp_path / "notadir"
    f.write_text("x")
    ryu = _bare_ryu(base_config, a)
    out = ryu._cmd_session(f"root {f}")
    assert out.startswith("Error:")
    assert ryu.project_root == a


def test_cmd_session_root_preserves_a_path_with_a_space(base_config, tmp_path):
    """The id/path split must not eat a spaced path into its last word."""
    a = tmp_path / "a"
    spaced = tmp_path / "my project"
    a.mkdir()
    spaced.mkdir()
    ryu = _bare_ryu(base_config, a)
    out = ryu._cmd_session(f"root {spaced}")
    assert ryu.project_root == spaced, out


def test_cmd_session_root_targets_an_inactive_session(base_config, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ryu = _bare_ryu(base_config, a)
    sess = ryu.new_session(name="other")
    out = ryu._cmd_session(f"root {sess.id} {b}")
    assert "now works in" in out
    assert ryu.sessions.get(sess.id).project_root == str(b)
    # The active session must not have moved.
    assert ryu.project_root == a


def test_cmd_session_new_accepts_a_root(base_config, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ryu = _bare_ryu(base_config, a)
    out = ryu._cmd_session(f"new api {b}")
    assert "rooted at" in out
    assert ryu.project_root == b
    assert ryu.sessions.active.name == "api"


def _display_session(n=400):
    from ryu_ai.sessions import Session

    msgs = [{"role": "user", "content": "lorem ipsum " * 40} for _ in range(n)]
    return Session(id="7", name="cold", context_mgr=None, messages=msgs)


def test_failed_count_is_not_memoized_as_accurate():
    sess = _display_session()

    def bad(_msgs):
        raise RuntimeError("tokenizer down")

    assert sess.summary(bad)["tokens"] == 0
    assert sess._token_memo is None or sess._token_memo[0] != sess._token_signature()
    assert sess.summary(lambda m: 999)["tokens"] == 999


def test_display_tokens_never_tokenises_on_caller_thread():
    import threading

    sess = _display_session()
    seen = []
    gate = threading.Event()

    def count(msgs):
        seen.append(threading.current_thread() is threading.main_thread())
        gate.wait(5)
        return 12345

    first = sess.display_tokens(count)
    assert first > 1000, "an uncounted 400-message session shows a provisional figure, not 0"
    gate.set()
    sess._token_thread.join(5)
    assert seen == [False], "the tokeniser ran off the caller's thread, exactly once"
    assert sess.display_tokens(count) == 12345


def test_display_tokens_drops_result_for_a_stale_signature():
    import threading

    sess = _display_session()
    started, gate = threading.Event(), threading.Event()

    def count(msgs):
        started.set()
        gate.wait(5)
        return 999

    sess.display_tokens(count)
    started.wait(5)
    sess.messages.append({"role": "assistant", "content": "new"})
    gate.set()
    sess._token_thread.join(5)
    assert sess._token_memo[0] is None, "a count of an older history is never filed under the new one"
    assert sess._token_memo[1] != 999


def test_display_tokens_holds_last_accurate_figure_while_recounting():
    import threading

    sess = _display_session()
    sess.display_tokens(lambda m: 5000)
    sess._token_thread.join(5)
    gate = threading.Event()
    sess.messages.append({"role": "assistant", "content": "x" * 10})
    shown = sess.display_tokens(lambda m: (gate.wait(5), 5003)[1])
    assert shown == 5000, "no flicker back to the char heuristic once a real count exists"
    gate.set()
    sess._token_thread.join(5)
    assert sess.display_tokens(lambda m: 0) == 5003


def test_summary_default_stays_synchronous_and_exact():
    sess = _display_session(3)
    assert sess.summary(lambda m: 42)["tokens"] == 42
    assert sess._token_thread is None
