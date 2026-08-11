"""Fixtures for the ryu-eval regression harness.

These evals are the guardrail for self-modification: they replay scripted
tool-use sequences through the REAL orchestration loop
(``Ryu.send_user_message`` -> ``ToolExecutor.exec_tool`` -> tool impls)
with only the backend faked.  A bad self-edit to core.py / tools.py /
agents.py that breaks the loop must fail here, hermetically and offline.
"""

from __future__ import annotations

from typing import Any

import pytest

from ryu_ai.agents import AgentOrchestrator
from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.memory import MemoryStore
from ryu_ai.sessions import SessionManager
from ryu_ai.tools import ToolExecutor

from ..conftest import FakeBackend


def make_eval_ryu(base_config, responses: list[dict[str, Any]]) -> Ryu:
    """Assemble a hermetic Ryu with the full tool loop + orchestrator + memory.

    Mirrors tests/test_core_smoke.py::_make_ryu but adds the subsystems the
    eval scenarios exercise (MemoryStore, AgentOrchestrator).  ``__init__`` is
    skipped so no config file, network, or real backend is touched.
    """
    ryu = object.__new__(Ryu)  # skip __init__
    ryu.config = base_config
    ryu.config.tools = []
    ryu.config.ensure_dirs()
    ryu.allow_user_input = False
    ryu.api = FakeBackend(responses)
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = "SYSTEM"
    ryu._system_prompt_mtime = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    ryu._undo_history = {}
    ryu.system_mode = "code"
    ryu.memory = MemoryStore(base_config.data_root)
    ryu.tool_executor = ToolExecutor(ryu)
    ryu.orchestrator = AgentOrchestrator(ryu)
    # _exec_memory rebuilds the system prompt after mutations; stub it so the
    # eval does not depend on template files.
    ryu._build_system_prompt = lambda: "SYSTEM"
    return ryu


@pytest.fixture
def eval_ryu(base_config, monkeypatch, chdir_tmp):
    """Factory fixture: eval_ryu(responses) -> hermetic Ryu in a tmp cwd."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    # Config.data_root defaults to Path.cwd()/".ryu" at CONSTRUCTION time, and
    # base_config is built before chdir_tmp takes effect — so without this the
    # MemoryStore would write into the real repo's .ryu/memory.json.  Re-pin it
    # to the tmp dir to keep the evals genuinely hermetic.
    base_config.data_root = chdir_tmp / ".ryu"

    def factory(responses: list[dict[str, Any]]) -> Ryu:
        return make_eval_ryu(base_config, responses)

    factory.tmp_path = chdir_tmp
    return factory


def tool_use(_tool: str, _tid: str, **inp) -> dict[str, Any]:
    return {"type": "tool_use", "id": _tid, "name": _tool, "input": inp}


def assistant_turn(*blocks: dict[str, Any], stop: str = "tool_use") -> dict[str, Any]:
    return {"content": list(blocks), "stop_reason": stop}


def end_turn(text: str = "done") -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


def tool_results_of(ryu: Ryu) -> dict[str, str]:
    """Map tool_use_id -> tool_result content across the conversation."""
    out: dict[str, str] = {}
    for msg in ryu.messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                body = block.get("content", "")
                if isinstance(body, list):
                    body = " ".join(
                        b.get("text", "") for b in body if isinstance(b, dict)
                    )
                out[block.get("tool_use_id", "?")] = str(body)
    return out


def assert_protocol_valid(ryu: Ryu) -> None:
    """Every tool_use id must have a matching tool_result (API invariant)."""
    use_ids = set()
    result_ids = set()
    for msg in ryu.messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                use_ids.add(block.get("id"))
            elif block.get("type") == "tool_result":
                result_ids.add(block.get("tool_use_id"))
    orphans = use_ids - result_ids
    assert not orphans, f"orphaned tool_use ids without tool_result: {orphans}"
