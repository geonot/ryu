"""Task 99: tool grants and bash-prefix grants are separate; bash git config overrides always prompt."""

from __future__ import annotations

import pytest

from ryu_ai.permissions import PermissionManager


@pytest.mark.parametrize(
    "cmd",
    [
        "git -c alias.x='!touch S' x",
        "git -c core.pager=evil log",
        "git --config-env=core.pager=EVIL log",
        "git log",
    ],
)
def test_a_git_tool_grant_does_not_approve_bash_git(cmd):
    """Approving the git tool put 'git' in the one grant set that bash prefix-matched."""
    pm = PermissionManager(mode="gated", approver=lambda req: "allow_session")
    assert pm.gate("git", {"subcommand": "fetch"}) is None
    asked = []
    pm.approver = lambda req: (asked.append(req.summary), "deny")[1]
    assert pm.gate("bash", {"command": cmd}) is not None
    assert asked
    assert pm.check("git", {"subcommand": "fetch"})[0] == "allow"


@pytest.mark.parametrize(
    "cmd",
    [
        "git -c alias.x='!touch S' x",
        "git --config-env=core.pager=EVIL log",
        "git --config-env core.pager=EVIL log",
        "git -ccore.pager=evil log",
        "git log --format='!x'",
    ],
)
def test_bash_git_config_overrides_always_prompt(cmd):
    pm = PermissionManager(mode="gated", approver=None)
    pm.session_grants.add("git")
    pm.allow_commands = ["git"]
    assert pm.check("bash", {"command": cmd})[0] == "ask"
    assert pm.check("bash", {"command": "git log --oneline"})[0] == "allow"


def test_bash_grant_named_like_a_tool_does_not_approve_the_tool():
    pm = PermissionManager(mode="gated", approver=lambda req: "allow_session")
    assert pm.gate("bash", {"command": "git"}) is None
    pm.approver = None
    assert pm.check("git", {"subcommand": "push"})[0] == "ask"


def test_pre_v603_policy_file_keeps_its_meaning(tmp_path):
    """Old persist() wrote tool names to allow_tools and prefixes to allow_commands; neither may cross over."""
    (tmp_path / "permissions.yml").write_text(
        "mode: gated\nallow_tools:\n- git\n- multi_file_edit\nallow_commands:\n- pytest\n"
    )
    pm = PermissionManager(mode="gated", data_root=tmp_path)
    pm.reload_policy()
    assert pm.session_grants == set() and pm.tool_grants == set()
    assert pm.check("git", {"subcommand": "push"})[0] == "allow"
    assert pm.check("multi_file_edit", {"edits": []})[0] == "allow"
    assert pm.check("bash", {"command": "pytest -q"})[0] == "allow"
    assert pm.check("bash", {"command": "git log"})[0] == "ask"
    assert pm.check("bash", {"command": "multi_file_edit"})[0] == "ask"
    pm.persist()
    pm2 = PermissionManager(mode="gated", data_root=tmp_path)
    pm2.reload_policy()
    assert pm2.allow_tools == {"git", "multi_file_edit"} and pm2.allow_commands == ["pytest"]
