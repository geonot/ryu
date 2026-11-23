"""`/orchestrate` — the human-facing half of the workflow engine.

The slash surface must be reachable three ways (canonical name, aliases, and
every declared subcommand), and it must do the right thing with a bad workflow
file rather than raising. The ledger half matters most: a workflow's dispatch
receipts have to outlive the peer terminal, or "did that land?" becomes
unanswerable the moment it exits.
"""

from __future__ import annotations

import sys

import pytest

from ryu_ai import commands as cmdreg
from ryu_ai import projects, workflow
from ryu_ai.core import Ryu

PY = sys.executable


@pytest.fixture()
def ryu(tmp_path, monkeypatch):
    """A real Ryu in a hermetic home + work directory."""
    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\nproject_name: testproj\n"
    )
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(projects, "_root", lambda: home / ".ryu")
    return Ryu(allow_user_input=False)


def _write_workflow(ryu: Ryu, name: str, text: str) -> None:
    directory = workflow.workflow_dir(ryu.config.data_root)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.yaml").write_text(text)


# ── registry wiring ──────────────────────────────────────────────────────


def test_command_is_registered_with_all_aliases():
    assert cmdreg.get("orchestrate") is not None
    for alias in ("orch", "workflow", "wf"):
        res = cmdreg.resolve(f"/{alias} list")
        assert res.ok, f"/{alias} did not resolve"
        assert res.command.name == "orchestrate"
        assert res.arg == "list"


@pytest.mark.parametrize("sub", ["run", "check", "list", "show", "history"])
def test_every_declared_subcommand_routes(sub):
    cmd = cmdreg.get("orchestrate")
    declared = {s.name for s in cmd.subs}
    assert sub in declared, f"{sub} is not declared on the Command"
    resolved, _rest = cmdreg.resolve_sub(cmd, f"{sub} something")
    assert resolved == sub


def test_bare_invocation_takes_the_default_sub():
    """No argument must fall to the empty-name default, i.e. 'show state'."""
    cmd = cmdreg.get("orchestrate")
    assert cmdreg.resolve_sub(cmd, "") == ("", "")


def test_handler_exists_on_ryu(ryu):
    assert callable(getattr(ryu, cmdreg.get("orchestrate").handler, None))


# ── list / check / show ──────────────────────────────────────────────────


def test_bare_and_list_report_when_empty(ryu):
    for arg in ("", "list"):
        out = ryu._cmd_orchestrate(arg)
        assert "no workflows" in out
        assert "workflows" in out  # names the directory you should populate


def test_list_shows_step_count(ryu):
    _write_workflow(ryu, "demo", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    out = ryu._cmd_orchestrate("list")
    assert "demo" in out and "1 step" in out


def test_list_flags_an_invalid_workflow_instead_of_crashing(ryu):
    _write_workflow(ryu, "broken", "steps:\n  - name: a\n    command: ['true']\n    depends_on: [ghost]\n")
    out = ryu._cmd_orchestrate("list")
    assert "broken" in out and "invalid" in out


def test_check_prints_the_plan_and_runs_nothing(ryu, tmp_path):
    marker = tmp_path / "ran"
    _write_workflow(
        ryu,
        "demo",
        f"steps:\n  - name: a\n    command: ['{PY}', '-c', \"open({str(marker)!r}, 'w').write('x')\"]\n",
    )
    out = ryu._cmd_orchestrate("check demo")
    assert "a" in out and "command" in out
    assert not marker.exists(), "check must not execute the workflow"


def test_show_is_an_alias_for_check(ryu):
    _write_workflow(ryu, "demo", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    assert ryu._cmd_orchestrate("show demo") == ryu._cmd_orchestrate("check demo")


def test_check_without_a_name_prints_usage(ryu):
    assert "Usage:" in ryu._cmd_orchestrate("check")


def test_check_of_a_missing_workflow_is_an_error_message(ryu):
    out = ryu._cmd_orchestrate("check ghost")
    assert out.startswith("Error:") and "ghost" in out


# ── run ──────────────────────────────────────────────────────────────────


def test_run_executes_in_order_and_reports(ryu):
    _write_workflow(
        ryu,
        "demo",
        "steps:\n"
        f"  - name: one\n    command: ['{PY}', '-c', 'pass']\n"
        f"  - name: two\n    command: ['{PY}', '-c', 'pass']\n    depends_on: [one]\n",
    )
    out = ryu._cmd_orchestrate("run demo")
    assert "✓ one" in out and "✓ two" in out
    assert "2/2 steps succeeded" in out


def test_run_skips_downstream_of_a_failure(ryu):
    _write_workflow(
        ryu,
        "demo",
        "steps:\n"
        f"  - name: bad\n    command: ['{PY}', '-c', 'raise SystemExit(1)']\n"
        f"  - name: after\n    command: ['{PY}', '-c', 'pass']\n    depends_on: [bad]\n",
    )
    out = ryu._cmd_orchestrate("run demo")
    assert "✗ bad" in out
    assert "· after" in out and "skipped" in out


def test_run_without_a_name_prints_usage(ryu):
    assert "Usage:" in ryu._cmd_orchestrate("run")


def test_run_accepts_an_explicit_path(ryu, tmp_path):
    path = tmp_path / "one-off.yaml"
    path.write_text(f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    out = ryu._cmd_orchestrate(f"run {path}")
    assert "✓ a" in out


# ── history / ledger ─────────────────────────────────────────────────────


def test_history_is_empty_before_any_dispatch(ryu):
    assert "empty" in ryu._cmd_orchestrate("history")


def test_run_records_dispatch_receipts_in_the_ledger(ryu):
    """The whole point of the ledger: the receipt outlives the peer terminal."""
    _write_workflow(
        ryu,
        "demo",
        "steps:\n  - name: handoff\n    project: alpha\n    prompt: 'do the thing'\n",
    )
    ryu._cmd_orchestrate("run demo")
    history = ryu._cmd_orchestrate("history")
    assert "alpha" in history
    assert "do the thing" in history


def test_run_records_successful_dispatch_as_landed(ryu, monkeypatch):
    monkeypatch.setattr(
        projects, "send_prompt", lambda project, prompt, timeout=3.0: {"ok": True, "busy": False}
    )
    _write_workflow(ryu, "demo", "steps:\n  - name: handoff\n    project: alpha\n    prompt: 'go'\n")
    ryu._cmd_orchestrate("run demo")
    ledger = ryu.tool_executor.fleet
    entries = ledger.history(limit=5)
    assert entries and entries[-1].target == "alpha" and entries[-1].ok


def test_skipped_dispatch_is_recorded_as_never_landed(ryu):
    """A skipped step explains itself later only if it was recorded."""
    _write_workflow(
        ryu,
        "demo",
        "steps:\n"
        f"  - name: bad\n    command: ['{PY}', '-c', 'raise SystemExit(1)']\n"
        "  - name: handoff\n    project: alpha\n    prompt: 'go'\n    depends_on: [bad]\n",
    )
    ryu._cmd_orchestrate("run demo")
    entries = ryu.tool_executor.fleet.history(limit=5)
    recorded = [e for e in entries if e.target == "alpha"]
    assert recorded, "a skipped dispatch must still be recorded"
    assert recorded[-1].ok is False
    assert "skipped" in recorded[-1].error.lower()


def test_ledger_failure_does_not_fail_the_run(ryu, monkeypatch):
    """Bookkeeping must never turn a successful run into a failed one."""
    monkeypatch.setattr(
        projects, "send_prompt", lambda project, prompt, timeout=3.0: {"ok": True, "busy": False}
    )
    _write_workflow(ryu, "demo", "steps:\n  - name: handoff\n    project: alpha\n    prompt: 'go'\n")

    class _Boom:
        def __getattr__(self, name):
            raise RuntimeError("ledger exploded")

    monkeypatch.setattr(type(ryu.tool_executor), "fleet", property(lambda self: _Boom()), raising=False)
    out = ryu._cmd_orchestrate("run demo")
    assert "✓ handoff" in out


# ── misc ─────────────────────────────────────────────────────────────────


def test_unknown_subcommand_prints_usage(ryu):
    out = ryu._cmd_orchestrate("frobnicate")
    assert "Usage:" in out


def test_slash_dispatch_reaches_the_handler(ryu):
    """The registry path, not a direct call — this is what the TUI uses."""
    out = ryu.handle_slash_command("/orchestrate list")
    assert out is not None and "workflows" in out
