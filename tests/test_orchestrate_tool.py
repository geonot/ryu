"""The model-facing `orchestrate` tool: schema, capability, and behaviour.

The capability contract is the safety-critical part. `run` executes a DAG and
spawns turns in other terminals, so it must never be admitted to a read-only
surface; `check` merely parses a file, so gating it behind approval would make
`plan` mode useless for the one thing it is for. Both directions are pinned
here, because a wrong answer in either direction is invisible until someone is
either blocked or unblocked at the worst moment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai import projects, toolsets, workflow
from ryu_ai.permissions import capability_of
from ryu_ai.tools import ToolExecutor

PY = sys.executable
TOOLS_JSON = Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json"


def _tool_defs() -> list[dict]:
    data = json.loads(TOOLS_JSON.read_text())
    return data if isinstance(data, list) else data.get("tools", [])


def _executor(tmp_path: Path) -> ToolExecutor:
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=_tool_defs(), data_root=tmp_path, plugin_handlers={}),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
        project_root=tmp_path,
    )
    return ToolExecutor(agent)


def _write(tmp_path: Path, name: str, text: str) -> None:
    directory = workflow.workflow_dir(tmp_path)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.yaml").write_text(text)


# ── schema and registry ──────────────────────────────────────────────────


def test_schema_is_declared_with_the_five_actions():
    entry = next(t for t in _tool_defs() if t["name"] == "orchestrate")
    assert entry["input_schema"]["properties"]["action"]["enum"] == [
        "list",
        "check",
        "show",
        "run",
        "history",
    ]
    assert entry["input_schema"]["required"] == []


def test_tool_and_handler_are_registered_together(tmp_path):
    """The failure the registry check exists to catch: one of the two forgotten."""
    te = _executor(tmp_path)
    assert "orchestrate" in te._handlers
    assert te.validate_tool_registry() == []


def test_tool_has_exactly_one_group_home():
    homes = [g for g, members in toolsets.GROUPS.items() if "orchestrate" in members]
    assert homes == ["workflows"]
    assert "workflows" in toolsets.GROUP_DESCRIPTIONS


@pytest.mark.parametrize("set_name", ["orchestrator", "complete"])
def test_workflow_tool_is_in_the_agentic_sets(set_name):
    members, _warnings = toolsets.resolve(set_name, _tool_defs())
    assert "orchestrate" in {t["name"] for t in members}


def test_workflow_tool_is_not_in_the_read_only_set():
    members, _warnings = toolsets.resolve("readonly", _tool_defs())
    assert "orchestrate" not in {t["name"] for t in members}


# ── capability contract both ways ────────────────────────────────────────


@pytest.mark.parametrize("action", ["list", "check", "show", "history"])
def test_inspection_actions_are_read(action):
    assert capability_of("orchestrate", {"action": action}) == "read"


@pytest.mark.parametrize("action", ["run", "RUN"])
def test_run_requires_approval(action):
    assert capability_of("orchestrate", {"action": action}) == "spawn"


@pytest.mark.parametrize("inp", [None, {}, {"action": ""}, {"action": "frobnicate"}])
def test_undetermined_action_falls_back_to_the_static_table(inp):
    """An absent or unrecognised action must stay gated.

    The handler defaults an absent action to ``list``, but the permission layer
    must not adopt that default: ``TOOL_CAPABILITIES`` says ``spawn``, and
    ``readonly`` membership is derived from that table. Relaxing the bare call to
    ``read`` here would let a read-only surface execute a DAG.
    """
    assert capability_of("orchestrate", inp) == "spawn"


# ── behaviour ────────────────────────────────────────────────────────────


def test_list_reports_when_empty(tmp_path):
    out = _executor(tmp_path)._exec_orchestrate({"action": "list"})
    assert "No workflows" in out and "workflows" in out


def test_list_shows_step_counts_and_flags_invalid(tmp_path):
    _write(tmp_path, "good", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    _write(tmp_path, "bad", "steps:\n  - name: a\n    command: ['true']\n    depends_on: [ghost]\n")
    out = _executor(tmp_path)._exec_orchestrate({"action": "list"})
    assert "good" in out and "1 step" in out
    assert "bad" in out and "invalid" in out


def test_check_prints_the_plan_without_running(tmp_path):
    marker = tmp_path / "ran"
    _write(
        tmp_path,
        "demo",
        f"steps:\n  - name: a\n    command: ['{PY}', '-c', \"open({str(marker)!r},'w').write('x')\"]\n",
    )
    out = _executor(tmp_path)._exec_orchestrate({"action": "check", "workflow": "demo"})
    assert "a" in out and "command" in out
    assert not marker.exists(), "check must not execute"


def test_show_matches_check(tmp_path):
    _write(tmp_path, "demo", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    te = _executor(tmp_path)
    assert te._exec_orchestrate({"action": "show", "workflow": "demo"}) == te._exec_orchestrate(
        {"action": "check", "workflow": "demo"}
    )


def test_run_executes_and_reports(tmp_path):
    _write(
        tmp_path,
        "demo",
        "steps:\n"
        f"  - name: one\n    command: ['{PY}', '-c', 'pass']\n"
        f"  - name: two\n    command: ['{PY}', '-c', 'pass']\n    depends_on: [one]\n",
    )
    out = _executor(tmp_path)._exec_orchestrate({"action": "run", "workflow": "demo"})
    assert "✓ one" in out and "✓ two" in out
    assert "2/2 steps succeeded" in out


def test_run_skips_downstream_of_a_failure(tmp_path):
    _write(
        tmp_path,
        "demo",
        "steps:\n"
        f"  - name: bad\n    command: ['{PY}', '-c', 'raise SystemExit(1)']\n"
        f"  - name: after\n    command: ['{PY}', '-c', 'pass']\n    depends_on: [bad]\n",
    )
    out = _executor(tmp_path)._exec_orchestrate({"action": "run", "workflow": "demo"})
    assert "✗ bad" in out and "skipped" in out


def test_run_records_dispatch_receipts(tmp_path):
    _write(tmp_path, "demo", "steps:\n  - name: handoff\n    project: alpha\n    prompt: 'go'\n")
    te = _executor(tmp_path)
    te._exec_orchestrate({"action": "run", "workflow": "demo"})
    entries = [e for e in te.fleet.history(limit=5) if e.target == "alpha"]
    assert entries, "a workflow dispatch must reach the ledger"
    assert entries[-1].ok is False


def test_run_records_successful_dispatch_as_landed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        projects, "send_prompt", lambda project, prompt, timeout=3.0: {"ok": True, "busy": False}
    )
    _write(tmp_path, "demo", "steps:\n  - name: handoff\n    project: alpha\n    prompt: 'go'\n")
    te = _executor(tmp_path)
    te._exec_orchestrate({"action": "run", "workflow": "demo"})
    entries = [e for e in te.fleet.history(limit=5) if e.target == "alpha"]
    assert entries and entries[-1].ok


def test_history_is_empty_initially(tmp_path):
    assert "empty" in _executor(tmp_path)._exec_orchestrate({"action": "history"})


def test_missing_workflow_is_an_error_string(tmp_path):
    out = _executor(tmp_path)._exec_orchestrate({"action": "run", "workflow": "ghost"})
    assert out.startswith("Error:") and "ghost" in out


def test_check_without_a_workflow_requires_the_key(tmp_path):
    out = _executor(tmp_path)._exec_orchestrate({"action": "check"})
    assert out.startswith("Error:") and "workflow" in out


def test_unknown_action_is_an_error_not_a_silent_list(tmp_path):
    _write(tmp_path, "demo", f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    out = _executor(tmp_path)._exec_orchestrate({"action": "frobnicate", "workflow": "demo"})
    assert out.startswith("Error:") and "unknown action" in out


def test_absent_action_defaults_to_list(tmp_path):
    assert "No workflows" in _executor(tmp_path)._exec_orchestrate({})


def test_run_accepts_an_explicit_path(tmp_path):
    path = tmp_path / "one-off.yaml"
    path.write_text(f"steps:\n  - name: a\n    command: ['{PY}', '-c', 'pass']\n")
    out = _executor(tmp_path)._exec_orchestrate({"action": "run", "workflow": str(path)})
    assert "✓ a" in out
