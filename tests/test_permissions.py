"""Permission layer tests: capability coverage, mode semantics, gating,
grants, persistence, and the exec_tool choke-point integration.

The invariant that matters most: **yolo mode is byte-for-byte the historical
behavior** — no prompts, no denials, zero overhead beyond one dict lookup.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.permissions import (
    GATED_CAPABILITIES,
    MODES,
    TOOL_CAPABILITIES,
    ApprovalRequest,
    PermissionManager,
    capability_of,
)


def _real_tool_names() -> set[str]:
    tools_json = Path(__file__).parent.parent / "ryu_ai" / "tools.json"
    return {t["name"] for t in json.loads(tools_json.read_text())}


# ── capability map coverage ───────────────────────────────────────────────

def test_every_builtin_tool_has_a_capability():
    missing = _real_tool_names() - set(TOOL_CAPABILITIES)
    assert not missing, f"tools.json entries missing from TOOL_CAPABILITIES: {missing}"


def test_no_stale_capability_entries():
    stale = set(TOOL_CAPABILITIES) - _real_tool_names()
    assert not stale, f"TOOL_CAPABILITIES entries not in tools.json: {stale}"


def test_capability_values_are_valid():
    valid = {"read", "state", "write", "exec", "spawn"}
    bad = {k: v for k, v in TOOL_CAPABILITIES.items() if v not in valid}
    assert not bad


def test_unknown_tool_defaults_to_exec():
    assert capability_of("mystery_plugin_tool") == "exec"


def test_plugin_declared_capability_respected():
    assert capability_of("x", tool_def={"capability": "read"}) == "read"
    # invalid declared capability falls back to exec
    assert capability_of("x", tool_def={"capability": "root"}) == "exec"


def test_edit_tool_view_is_read_but_mutations_are_write():
    assert capability_of("str_replace_based_edit_tool", {"command": "view"}) == "read"
    assert capability_of("str_replace_based_edit_tool", {"command": "create"}) == "write"
    assert capability_of("str_replace_based_edit_tool", {"command": "str_replace"}) == "write"


# ── mode semantics ────────────────────────────────────────────────────────

def test_yolo_allows_everything_without_approver():
    pm = PermissionManager(mode="yolo")  # no approver on purpose
    for name in TOOL_CAPABILITIES:
        assert pm.gate(name, {}) is None, f"yolo blocked {name}"


def test_yolo_is_the_default_mode():
    from ryu_ai.config import Config
    assert Config.__dataclass_fields__["permission_mode"].default == "yolo"
    pm = PermissionManager.from_config(SimpleNamespace(permission_mode=None, data_root=None))
    assert pm.mode == "yolo"


def test_plan_denies_gated_capabilities_and_allows_reads():
    pm = PermissionManager(mode="plan")
    for name, cap in TOOL_CAPABILITIES.items():
        result = pm.gate(name, {})
        if cap in GATED_CAPABILITIES:
            assert result is not None and "plan" in result, name
        else:
            assert result is None, name


def test_gated_without_approver_fails_closed():
    pm = PermissionManager(mode="gated")
    denial = pm.gate("bash", {"command": "echo hi"})
    assert denial is not None and "permission required" in denial


def test_gated_read_and_state_never_prompt():
    calls = []
    pm = PermissionManager(mode="gated", approver=lambda r: calls.append(r) or "deny")
    assert pm.gate("search_files", {"query": "x"}) is None
    assert pm.gate("task_create", {"title": "t", "description": "d"}) is None
    assert pm.gate("memory", {"action": "list"}) is None
    assert calls == []


def test_gated_approver_allow_once_does_not_grant():
    pm = PermissionManager(mode="gated", approver=lambda r: "allow")
    assert pm.gate("bash", {"command": "echo hi"}) is None
    assert pm.session_grants == set()


def test_gated_approver_deny_returns_error():
    pm = PermissionManager(mode="gated", approver=lambda r: "deny")
    denial = pm.gate("bash", {"command": "echo hi"})
    assert denial is not None and denial.startswith("Error: permission denied")


def test_gated_session_grant_covers_command_token():
    answers = iter(["allow_session"])
    pm = PermissionManager(mode="gated", approver=lambda r: next(answers))
    assert pm.gate("bash", {"command": "pytest -q"}) is None
    assert "pytest" in pm.session_grants
    # Second pytest call must not consult the (exhausted) approver.
    assert pm.gate("bash", {"command": "pytest tests/test_x.py"}) is None
    # A different command still consults the approver; the exhausted
    # iterator raises, which the gate maps to a fail-closed deny.
    assert pm.gate("bash", {"command": "rm -rf /"}) is not None


def test_gated_session_grant_covers_tool_name():
    pm = PermissionManager(mode="gated", approver=lambda r: "allow_session")
    assert pm.gate("apply_patch", {"patch": "x"}) is None
    assert "apply_patch" in pm.session_grants
    pm.approver = None  # further calls must not need it
    assert pm.gate("apply_patch", {"patch": "y"}) is None


def test_approver_exception_maps_to_deny():
    def boom(r):
        raise RuntimeError("ui gone")
    pm = PermissionManager(mode="gated", approver=boom)
    assert pm.gate("bash", {"command": "ls"}) is not None


def test_invalid_mode_falls_back_to_yolo():
    pm = PermissionManager.from_config(
        SimpleNamespace(permission_mode="sudo", data_root=None))
    assert pm.mode == "yolo"


# ── persistent policy (permissions.yml) ───────────────────────────────────

def test_policy_file_mode_and_allowlists(tmp_path):
    (tmp_path / "permissions.yml").write_text(
        "mode: gated\nallow_tools:\n  - apply_patch\nallow_commands:\n  - git status\n  - pytest\n"
    )
    pm = PermissionManager.from_config(
        SimpleNamespace(permission_mode="yolo", data_root=tmp_path))
    assert pm.mode == "gated"  # file overrides config
    assert pm.gate("apply_patch", {"patch": "x"}) is None
    assert pm.gate("bash", {"command": "git status --short"}) is None
    assert pm.gate("bash", {"command": "pytest -x"}) is None
    # not allowlisted → fails closed (no approver)
    assert pm.gate("bash", {"command": "git push --force"}) is not None


def test_malformed_policy_degrades(tmp_path):
    (tmp_path / "permissions.yml").write_text("mode: [unclosed")
    pm = PermissionManager.from_config(
        SimpleNamespace(permission_mode="yolo", data_root=tmp_path))
    assert pm.mode == "yolo"  # bad file never bricks startup


def test_persist_round_trips(tmp_path):
    pm = PermissionManager(mode="gated", data_root=tmp_path)
    pm.session_grants = {"pytest", "apply_patch"}
    msg = pm.persist()
    assert "permissions.yml" in msg
    pm2 = PermissionManager.from_config(
        SimpleNamespace(permission_mode="yolo", data_root=tmp_path))
    assert pm2.mode == "gated"
    assert "apply_patch" in pm2.allow_tools     # known tool → allow_tools
    assert "pytest" in pm2.allow_commands       # unknown name → command prefix


# ── choke-point integration (real ToolExecutor) ───────────────────────────

def _make_executor(tmp_path, mode: str):
    """Real ToolExecutor on a fake agent, matching test_tool_chains.py."""
    from ryu_ai.tools import ToolExecutor

    tools_json = Path(__file__).parent.parent / "ryu_ai" / "tools.json"
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=json.loads(tools_json.read_text()),
            data_root=tmp_path,
            dangerous_commands="warn",
            shell_timeout=30,
            permission_mode=mode,
        ),
        api=None,
        messages=[],
    )
    return ToolExecutor(agent)


def test_exec_tool_yolo_runs_bash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "yolo")
    out = te.exec_tool({"name": "bash", "input": {"command": "echo gated-check"}, "id": "t1"})
    assert "gated-check" in out


def test_exec_tool_plan_denies_bash_but_allows_read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("hello\n")
    te = _make_executor(tmp_path, "plan")
    denied = te.exec_tool({"name": "bash", "input": {"command": "echo hi"}, "id": "t1"})
    assert denied.startswith("Error: permission denied")
    read = te.exec_tool({"name": "multi_file_read",
                         "input": {"files": [{"path": str(tmp_path / "f.txt")}]},
                         "id": "t2"})
    assert "hello" in read


def test_exec_tool_gated_consults_approver(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "gated")
    seen: list[ApprovalRequest] = []

    def approver(req):
        seen.append(req)
        return "allow"

    te.permissions.approver = approver
    out = te.exec_tool({"name": "bash", "input": {"command": "echo approved"}, "id": "t1"})
    assert "approved" in out
    assert len(seen) == 1 and seen[0].tool == "bash" and seen[0].capability == "exec"


def test_exec_tool_gated_denial_counts_as_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "gated")
    te.permissions.approver = lambda r: "deny"
    te.exec_tool({"name": "bash", "input": {"command": "echo nope"}, "id": "t1"})
    assert te._session_tool_errors == 1
    assert te._last_error_call is not None and te._last_error_call[0] == "bash"


def test_sequence_steps_are_individually_gated(tmp_path, monkeypatch):
    """sequence routes steps through exec_tool → each step hits the gate."""
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "plan")
    out = te.exec_tool({
        "name": "sequence",
        "input": {"steps": [{"tool": "bash", "input": {"command": "echo hi"}}]},
        "id": "t1",
    })
    assert "permission denied" in out


def test_modes_constant_matches_docs():
    assert MODES == ("yolo", "gated", "plan")
