"""Regressions for harness pass 3: stuck tool blocks, async context, prompt layering."""

from __future__ import annotations

import contextvars
import time

from ryu_ai.core import Ryu


def _ryu_with_prompt(tmp_path, monkeypatch, body: str, mode: str) -> Ryu:
    data = tmp_path / ".ryu"
    data.mkdir()
    (data / "system_prompt.txt").write_text(body)
    (data / "system_mode.txt").write_text(mode)
    monkeypatch.chdir(tmp_path)
    return Ryu(allow_user_input=False)


def test_init_project_prompt_is_layered_on_the_global_prompt(tmp_path, monkeypatch):
    ryu = _ryu_with_prompt(tmp_path, monkeypatch, "You maintain the frobnicator.", "project:frob")
    stable = ryu._build_system_parts()[0]
    assert "## Working style" in stable, "global harness rules must survive a project prompt"
    assert "## Project\nYou maintain the frobnicator." in stable
    assert "agent_dispatch" in stable or "delegate" in stable
    assert ryu.system_mode == "code"


def test_domain_prompt_still_replaces_the_global_prompt(tmp_path, monkeypatch):
    ryu = _ryu_with_prompt(tmp_path, monkeypatch, "You are a poetry editor.", "custom:poetry")
    stable = ryu._build_system_parts()[0]
    assert stable.startswith("You are a poetry editor.")
    assert "## Working style" not in stable
    assert ryu.system_mode == "custom"


def test_tool_block_takes_output_before_it_is_mounted():
    from tui import ToolBlock

    block = ToolBlock("bash(ls)")
    assert str(block._get_summary()) == "running..."
    block.update_output("done")
    assert block.output == "done"
    assert str(block._get_summary()) == "done"


def test_turn_end_closes_pending_tool_blocks():
    from tui import RyuTUI, ToolBlock, _TurnContext

    turn = _TurnContext(session=None)
    pending, finished = ToolBlock("a"), ToolBlock("b", "ok")
    turn.open_tools.extend([pending, finished])

    class _App:
        def _update_tool(self, block, output):
            block.update_output(output)

    RyuTUI._close_open_tools(_App(), turn)
    assert pending.output and "not run" in pending.output
    assert finished.output == "ok"
    assert turn.open_tools == []


_PROBE: contextvars.ContextVar[str] = contextvars.ContextVar("probe", default="unset")


def test_async_tool_job_runs_in_the_callers_context(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ryu = Ryu(allow_user_input=False)
    te = ryu.tool_executor
    seen: list[str] = []
    te._handlers["probe_tool"] = lambda inp: seen.append(_PROBE.get()) or "ok"
    _PROBE.set("bound")
    out = te._spawn_tool_job("probe_tool", {}, None)
    assert out.startswith("Started background")
    deadline = time.monotonic() + 5
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == ["bound"]
