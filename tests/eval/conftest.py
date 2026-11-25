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
from ryu_ai.freebie.models import RankedFreeModel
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
    ryu = object.__new__(Ryu)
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
    ryu._build_system_prompt = lambda: "SYSTEM"
    return ryu


@pytest.fixture
def eval_ryu(base_config, monkeypatch, chdir_tmp):
    """Factory fixture: eval_ryu(responses) -> hermetic Ryu in a tmp cwd."""
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    base_config.data_root = chdir_tmp / ".ryu"

    def factory(responses: list[dict[str, Any]]) -> Ryu:
        return make_eval_ryu(base_config, responses)

    factory.tmp_path = chdir_tmp
    return factory


@pytest.fixture
def eval_tui(eval_ryu, monkeypatch, chdir_tmp):
    """Factory fixture: eval_tui(responses, backend_cls) -> (RyuTUI, Ryu).

    The streaming path lives in ``tui.py`` (its own copy of the tool loop), so
    a streamed-vs-blocking comparison has to drive the real TUI to have any
    guard value.  Hermetic: HOME and the settings file are redirected into the
    tmp cwd, and the Ryu instance is the same eval harness one.
    """
    import tui

    monkeypatch.setenv("HOME", str(chdir_tmp))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", chdir_tmp / "tui_settings.json")

    def factory(responses: list[dict[str, Any]], backend_cls: type[FakeBackend]) -> tuple[Any, Ryu]:
        ryu = eval_ryu(responses)
        api = backend_cls(responses)
        ryu.api = api
        ryu.context_mgr.backend = api
        monkeypatch.setattr(tui, "Ryu", lambda *a, **k: ryu)
        return tui.RyuTUI(), ryu

    return factory


class StoreStub:
    """A non-empty ranked store: enough for ``_free_failover_available``."""

    def __init__(self) -> None:
        self.failures: set[str] = set()

    def is_empty(self) -> bool:
        return False

    def get_ranked(self, tools_required: bool = False):
        return [RankedFreeModel(id="free/eval-model", composite_score=8.0)]

    def get_all_ranked(self):
        return [RankedFreeModel(id="free/eval-model", composite_score=8.0)]

    @property
    def session_failures(self) -> frozenset[str]:
        return frozenset(self.failures)

    def is_stale(self) -> bool:
        return False

    def mark_session_failure(self, model_id: str) -> None:
        self.failures.add(model_id)

    def clear_session_failures(self) -> None:
        self.failures.clear()


class WaterfallStub:
    """Stands in for ``FreebieClient`` at the freebie module boundary.

    Records every request the waterfall was asked to serve, so a scenario can
    assert the tool messages actually reached it rather than being dropped
    somewhere between the 429 and the fallback.  ``responses`` is consumed in
    order so a single turn can fail over more than once.
    """

    last: WaterfallStub | None = None
    responses: list[dict[str, Any]] = []

    #: Every request served across every instance. Each failover round builds a
    #: fresh client, so per-instance ``calls`` only ever holds one round.
    all_calls: list[dict[str, Any]] = []

    def __init__(self, api_key: str, *, store=None, tools_required: bool = False, **kw) -> None:
        self.api_key = api_key
        self.store = store
        self.tools_required = tools_required
        self.calls: list[dict[str, Any]] = []
        WaterfallStub.last = self

    def complete(self, messages, system=None, *, max_tokens=2048, temperature=0.7, tools=None, stream=False):
        record = {"messages": messages, "system": system, "tools": tools}
        self.calls.append(record)
        WaterfallStub.all_calls.append(record)
        queue = WaterfallStub.responses
        return dict(queue.pop(0)) if queue else {"content": "recovered via free model"}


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
                    body = " ".join(b.get("text", "") for b in body if isinstance(b, dict))
                out[block.get("tool_use_id", "?")] = str(body)
    return out


def history_signature(ryu: Ryu) -> list[tuple[str, tuple[Any, ...]]]:
    """Role + block shape of the whole conversation, with text bodies intact.

    Used to prove a streamed turn lands on the same state as a blocking one:
    comparing only tool ids would miss duplicated or dropped assistant text,
    which is the specific failure streaming introduces.
    """
    out: list[tuple[str, tuple[Any, ...]]] = []
    for msg in ryu.messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out.append((msg.get("role", ""), ((content,),)))
            continue
        blocks: list[Any] = []
        for block in content:
            if not isinstance(block, dict):
                blocks.append(block)
            elif block.get("type") == "text":
                blocks.append(("text", block.get("text", "")))
            elif block.get("type") == "tool_use":
                blocks.append(("tool_use", block.get("id"), block.get("name")))
            elif block.get("type") == "tool_result":
                blocks.append(("tool_result", block.get("tool_use_id")))
            else:
                blocks.append((block.get("type"),))
        out.append((msg.get("role", ""), tuple(blocks)))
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
    stray = result_ids - use_ids
    assert not stray, f"tool_result ids with no preceding tool_use: {stray}"
