"""`/orchestrate [message]` — one verb: go to the orchestrator and talk to it.

Workflows are the orchestrator's `orchestrate` tool (tests/test_orchestrate_tool.py);
the slash command no longer carries a subcommand grammar of its own.
"""

from __future__ import annotations

import pytest

from ryu_ai import commands as cmdreg
from ryu_ai import projects
from ryu_ai.core import Ryu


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


# ── registry wiring ──────────────────────────────────────────────────────


def test_command_is_a_single_verb_with_no_subcommands():
    """`/orchestrate` switches to the orchestrator; it has no suffix grammar."""
    cmd = cmdreg.get("orchestrate")
    assert cmd is not None and cmd.subs == ()
    res = cmdreg.resolve("/orch plan the release")
    assert res.ok and res.command.name == "orchestrate" and res.arg == "plan the release"


def test_handler_switches_to_the_orchestration_space(ryu, tmp_path):
    out = ryu.handle_slash_command("/orchestrate")
    space = (tmp_path / "home" / ".ryu" / "orchestration").resolve()
    assert out is not None and not out.startswith("Error"), out
    assert ryu.project_root == space
    assert ryu.orchestrator_session() is ryu.sessions.active


def test_former_subcommand_words_are_a_message_not_a_verb(ryu):
    """`/orchestrate list` used to list workflows; now it is text for the orchestrator."""
    out = ryu._cmd_orchestrate("list")
    assert "Send your message to the orchestrator: list" in out
