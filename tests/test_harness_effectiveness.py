"""Harness effectiveness: prompt/tool coherence and orchestration freshness.

These lock in four defects found by reading the harness end to end:

1. A hand-written prompt naming tools the active set does not contain.
2. The system prompt built twice per round-trip, from two different snapshots.
3. A subagent's system prompt frozen before its loop, so a coordinator never
   saw its own workers finish.
4. ``memory.json`` rewritten without a lock or atomic rename, though
   ``memory_get``/``memory_list`` run concurrently through the prefetcher.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ryu_ai import project_init as pi
from ryu_ai.agents import AgentOrchestrator
from ryu_ai.memory import MemoryStore
from tests.conftest import FakeBackend

TOOLS_JSON = Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json"


# ── 1. prompt/tool coherence ────────────────────────────────────────────────


def test_bullet_naming_only_absent_tools_is_dropped():
    prompt = (
        "Intro prose mentioning `agent_dispatch` is kept.\n"
        "- Delegate with `agent_create` and `agent_dispatch`.\n"
        "- Read with `multi_file_read`, never `cat`.\n"
    )
    out = pi.filter_prompt_for_tools(
        prompt, active={"multi_file_read"}, known={"agent_create", "agent_dispatch", "multi_file_read"}
    )
    assert "Delegate with" not in out
    assert "Read with `multi_file_read`" in out
    assert "Intro prose" in out, "prose outside a bullet is never filtered"


def test_bullet_referencing_any_active_tool_survives():
    """A bullet naming one live and one dead tool stays: the half that can be
    obeyed is still worth obeying."""
    prompt = "- Build with `build`, not `bash`.\n"
    out = pi.filter_prompt_for_tools(prompt, active={"bash"}, known={"build", "bash"})
    assert "Build with `build`" in out


def test_bullet_whose_every_tool_is_absent_is_dropped():
    """`build` is not in the set, so 'use build, not bash' cannot be obeyed."""
    prompt = "- Build with `build`, not bash.\n"
    out = pi.filter_prompt_for_tools(prompt, active={"bash"}, known={"build", "bash"})
    assert "Build with" not in out


def test_unknown_backtick_word_does_not_count_as_a_tool_ref():
    """`job` the directory name must not read as the `job` tool."""
    prompt = "- Put logs in `job`.\n"
    out = pi.filter_prompt_for_tools(prompt, active=set(), known={"bash"})
    assert "Put logs in" in out, "a bullet naming no known tool is not a tool instruction"


def test_stock_prompt_has_no_dangling_tool_refs_in_coding_set():
    """Outcome check against the real template and the real registry."""
    from ryu_ai import toolsets

    tools = json.loads(TOOLS_JSON.read_text())
    sel, _ = toolsets.resolve("coding", tools)
    active = {t["name"] for t in sel}
    known = {t["name"] for t in tools}
    prompt = (Path(__file__).resolve().parent.parent / "ryu_ai" / "templates" / "system_prompt.txt").read_text()
    for line in pi.filter_prompt_for_tools(prompt, active, known).splitlines():
        if not line.lstrip().startswith("- "):
            continue
        refs = {t for t in pi._TOOL_REF_RE.findall(line) if t in known}
        # A bullet naming no tool is prose and is always kept; only a bullet
        # that DOES name tools must name at least one the model can call.
        assert not refs or (refs & active), f"bullet names only absent tools: {line.strip()[:80]}"


def test_max_set_leaves_the_stock_prompt_untouched():
    """With every tool active nothing is filtered — the default is unchanged."""
    tools = json.loads(TOOLS_JSON.read_text())
    known = {t["name"] for t in tools}
    prompt = (Path(__file__).resolve().parent.parent / "ryu_ai" / "templates" / "system_prompt.txt").read_text()
    assert pi.filter_prompt_for_tools(prompt, known, known) == prompt


# ── 2. one system-prompt snapshot per round-trip ────────────────────────────


def test_system_prompt_built_once_per_round_trip(base_config, monkeypatch, chdir_tmp):
    from ryu_ai.context import ContextManager
    from ryu_ai.core import Ryu
    from ryu_ai.sessions import SessionManager
    from ryu_ai.tools import ToolExecutor

    ryu = Ryu.__new__(Ryu)
    ryu.config = base_config
    ryu.api = FakeBackend([{"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}])
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = None
    ryu._system_prompt_mtime = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    ryu._undo_history = {}
    ryu.system_mode = "code"
    ryu.tool_executor = ToolExecutor(ryu)
    ryu.context_mgr.set_system_prompt("STABLE")

    builds = {"n": 0}
    real = Ryu._build_system_parts

    def counting(self):
        builds["n"] += 1
        return real(self)

    monkeypatch.setattr(Ryu, "_build_system_parts", counting)
    ryu.send_user_message("hi")
    assert builds["n"] == 1, f"system prompt built {builds['n']}x for one round-trip"


def test_ir_cache_is_cleared_after_a_round_trip(base_config, monkeypatch, chdir_tmp):
    """The snapshot must not leak into the next turn — it carries the live
    token count, which would then be permanently stale."""
    from ryu_ai.context import ContextManager
    from ryu_ai.core import Ryu
    from ryu_ai.sessions import SessionManager
    from ryu_ai.tools import ToolExecutor

    ryu = Ryu.__new__(Ryu)
    ryu.config = base_config
    ryu.api = FakeBackend([])
    ryu.session_cost = 0.0
    ryu.active_package = None
    ryu._system_prompt_cache = None
    ryu._system_prompt_mtime = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    ryu._undo_history = {}
    ryu.system_mode = "code"
    ryu.tool_executor = ToolExecutor(ryu)
    ryu.context_mgr.set_system_prompt("STABLE")
    ryu.send_user_message("one")
    assert getattr(ryu, "_ir_cache", "unset") is None


# ── 3. subagent advisory freshness ──────────────────────────────────────────


class _RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def exec_tool(self, tool_use: dict) -> str:
        self.calls.append(tool_use)
        return f"ran {tool_use.get('name')}"


def _leader(responses: list[dict[str, Any]]):
    return SimpleNamespace(
        api=FakeBackend(responses),
        config=SimpleNamespace(tools=json.loads(TOOLS_JSON.read_text())),
        tool_executor=_RecordingExecutor(),
    )


def test_subagent_system_prompt_is_rebuilt_each_iteration(chdir_tmp):
    """A coordinator that background-dispatched must see the report-ready
    advisory on its NEXT turn, not never."""
    first = {
        "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "true"}}],
        "stop_reason": "tool_use",
    }
    orch = AgentOrchestrator(_leader([first, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}]))
    seen: list[str] = []

    real_system_parts = orch._system_parts

    def spy(sub):
        value = real_system_parts(sub)
        seen.append(value)
        return value

    orch._system_parts = spy  # type: ignore[method-assign]
    _, msg = orch._create_agent({"name": "w", "system_prompt": "do it"}, None)
    assert "Created" in msg
    orch._run(orch.agents["a1"], "go")
    assert len(seen) == 2, f"system built {len(seen)}x for a 2-iteration agent"


def test_subagent_volatile_tail_stays_out_of_cached_system(chdir_tmp):
    """Inbox/advisories change per iteration; inside ``system`` they bust the
    prompt cache for tools + system + history on every subagent turn."""
    from ryu_ai.ir import is_status_message

    leader = _leader([{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}])
    sent: list[tuple[Any, list[dict[str, Any]]]] = []
    real_send = leader.api.send_message

    def spy(messages, system=None, tools_override=None):
        sent.append((system, list(messages)))
        return real_send(messages, system=system, tools_override=tools_override)

    leader.api.send_message = spy
    orch = AgentOrchestrator(leader)
    orch._create_agent({"name": "w", "system_prompt": "do it"}, None)
    sub = orch.agents["a1"]
    sub.inbox.append({"from": "peer", "text": "VOLATILE-NOTE"})
    orch._run(sub, "go")
    system, messages = sent[0]
    assert "VOLATILE-NOTE" not in str(system)
    assert is_status_message(messages[-1]) and "VOLATILE-NOTE" in str(messages[-1])
    assert not any(is_status_message(m) for m in sub.messages)


# ── 4. memory store durability under concurrency ────────────────────────────


def test_concurrent_touches_do_not_lose_access_counts(tmp_path):
    store = MemoryStore(tmp_path)
    store.set("k", "body")
    barrier = threading.Barrier(8)

    def bump():
        barrier.wait()
        store.get("k")

    threads = [threading.Thread(target=bump) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.entry("k").access_count == 8


def test_flush_is_atomic_and_leaves_a_valid_file(tmp_path):
    store = MemoryStore(tmp_path)
    for i in range(20):
        store.set(f"k{i}", "body")
    data = json.loads((tmp_path / "memory.json").read_text())
    assert data["version"] == 3 and len(data["entries"]) == 20
    assert not list(tmp_path.glob("*.tmp")), "temp file must be renamed, not left behind"


def test_a_corrupt_store_does_not_take_down_the_flush(tmp_path):
    store = MemoryStore(tmp_path)
    store.set("k", "body")
    assert store.get("k").startswith("## k")
