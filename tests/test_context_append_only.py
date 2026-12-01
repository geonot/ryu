"""Append-only history, budget-triggered compaction, priced eviction, ground-truth counts.

The invariant under test: below the compaction trigger the message list only
ever grows (every cached prefix stays valid); at the trigger the whole history
is replaced once by a summary; any manual eviction must pay back the cached
history it rebills or it is refused with both figures stated.
"""

from __future__ import annotations

import json
from typing import Any

from ryu_ai.context import ContextManager, ContextUsage
from ryu_ai.core import Ryu
from ryu_ai.sessions import SessionManager

from .conftest import FakeBackend


class _RecordingMemory:
    def __init__(self) -> None:
        self.captures: list[tuple[str, dict[str, Any]]] = []

    def capture(self, value: str, **kwargs: Any) -> str:
        self.captures.append((value, kwargs))
        return kwargs.get("key") or "k"


def _pair(i: int, chars: int) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": [{"type": "text", "text": f"q{i} " + "x" * chars}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"a{i} " + "y" * chars}]},
    ]


def _make_ryu(base_config, tmp_path, history: list[dict[str, Any]]) -> Ryu:
    ryu = object.__new__(Ryu)
    ryu.config = base_config
    ryu.config.data_root = tmp_path / ".ryu"
    ryu.config.ensure_dirs()
    ryu.api = FakeBackend()
    ryu.session_cost = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = [dict(m) for m in history]
    ryu.memory = _RecordingMemory()
    return ryu


def _trigger(cm: ContextManager) -> int:
    return int(cm._available_tokens() * cm.pressure_at)


def test_below_trigger_history_is_never_edited(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path, [])
    cm = ryu.context_mgr
    i = 0
    while cm.count_tokens(ryu.messages) + cm.fixed_overhead() < _trigger(cm) * 0.9:
        before = json.dumps(ryu.messages)
        ryu.messages.extend(_pair(i, 2_000))
        ryu.messages.append({"role": "user", "content": [{"type": "text", "text": "go"}]})
        ryu._crashover_summary = lambda source: (_ for _ in ()).throw(AssertionError("summary called"))
        assert ryu._maybe_auto_compact() is False
        assert json.dumps(ryu.messages).startswith(before[:-1]), "prefix rewritten below the trigger"
        ryu.messages.pop()
        i += 1
    assert i > 5


def test_auto_compaction_fires_at_budget_and_carries_inflight(base_config, tmp_path):
    history: list[dict[str, Any]] = []
    for i in range(40):
        history.extend(_pair(i, 8_000))
    history.append(
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}],
        }
    )
    history.append(
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "FILE_LIST"}]}
    )
    ryu = _make_ryu(base_config, tmp_path, history)
    cm = ryu.context_mgr
    assert cm.should_compact(ryu.messages)
    ryu._crashover_summary = lambda source: "- Goal: SUMMARY BODY"
    notes: list[str] = []

    assert ryu._maybe_auto_compact(notes.append) is True

    assert ryu.messages[0]["content"][0]["text"].startswith("[COMPACTION CONTEXT]")
    assert "SUMMARY BODY" in ryu.messages[0]["content"][0]["text"]
    carried = ryu.messages[-1]
    assert carried["role"] == "user"
    assert all(b["type"] == "text" for b in carried["content"])
    assert "FILE_LIST" in carried["content"][0]["text"]
    roles = [m["role"] for m in ryu.messages]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False))
    assert not cm.should_compact(ryu.messages)
    ctx = ryu.config.get_context_dir()
    raw = sorted(ctx.glob("precompact_*.json"))
    assert len(raw) == 1 and json.loads(raw[0].read_text()) == history
    assert ryu.memory.captures, "compaction summary not captured to memory"
    assert notes and "Auto-compacted" in notes[0]


def test_subagent_compacts_instead_of_evicting(base_config, tmp_path):
    from types import SimpleNamespace

    from ryu_ai.agents import AgentOrchestrator

    history: list[dict[str, Any]] = []
    for i in range(40):
        history.extend(_pair(i, 8_000))
    history.append({"role": "user", "content": [{"type": "text", "text": "IN FLIGHT"}]})
    leader = _make_ryu(base_config, tmp_path, [])
    seen: list[tuple[str, int]] = []
    leader._crashover_summary = lambda source, messages=None: seen.append((source, len(messages))) or "SUB SUMMARY"
    orch = object.__new__(AgentOrchestrator)
    orch.agent = leader
    sub = SimpleNamespace(id="a1", messages=list(history))

    orch._auto_evict(sub)

    assert seen == [("agent_compact", len(history))]
    assert [m["role"] for m in sub.messages] == ["user", "assistant", "user"]
    assert "SUB SUMMARY" in sub.messages[0]["content"][0]["text"]
    assert sub.messages[-1]["content"][0]["text"] == "IN FLIGHT"

    small = SimpleNamespace(id="a2", messages=_pair(0, 100))
    before = json.dumps(small.messages)
    orch._auto_evict(small)
    assert json.dumps(small.messages) == before and len(seen) == 1


def test_summary_contract_error_is_not_reported_as_api_error(base_config, tmp_path, monkeypatch, caplog):
    ryu = _make_ryu(base_config, tmp_path, _pair(0, 100))
    ryu.config.crashover_prompt_template = "summarize"
    monkeypatch.setattr(Ryu, "_build_crashover_context", lambda self: "ctx")
    with caplog.at_level("WARNING"):
        assert ryu._crashover_summary("agent_compact", messages=ryu.messages) == ""
    assert "contract error" in caplog.text and "API error" not in caplog.text.replace("not an API error", "")
    assert ryu.api.calls == []


def test_compaction_fallback_to_eviction_warns(base_config, tmp_path, caplog):
    history: list[dict[str, Any]] = []
    for i in range(40):
        history.extend(_pair(i, 8_000))
    ryu = _make_ryu(base_config, tmp_path, history)
    ryu._crashover_summary = lambda source: ""
    with caplog.at_level("WARNING"):
        ryu._maybe_auto_compact()
    assert "auto-compaction fell back to eviction" in caplog.text


def test_compaction_summary_failure_falls_back_to_one_eviction(base_config, tmp_path):
    history: list[dict[str, Any]] = []
    for i in range(40):
        history.extend(_pair(i, 8_000))
    ryu = _make_ryu(base_config, tmp_path, history)
    ryu._crashover_summary = lambda source: ""
    assert ryu._maybe_auto_compact() is False
    assert not ryu.messages[0]["content"][0]["text"].startswith("[COMPACTION CONTEXT]")
    assert ryu.context_mgr.count_tokens(ryu.messages) < ryu.context_mgr.count_tokens(history)


def test_break_even_guard_refuses_small_eviction_and_states_both_figures(base_config, fake_backend):
    cm = ContextManager(base_config, fake_backend)
    messages: list[dict[str, Any]] = _pair(0, 400)
    for i in range(1, 30):
        messages.extend(_pair(i, 4_000))
    cm.index_turns(messages)
    first = next(t.turn_id for t in cm.turns if cm.score_turn(t) < 1.0)

    out, freed = cm.evict_specific(messages, [first])
    assert freed == 0 and out is messages
    cost = cm.last_eviction_cost
    assert cost is not None and not cost.ok
    assert cost.floor > cost.freed > 0 and cost.rebilled > cost.freed
    text = cost.refusal()
    assert f"{cost.freed:,}" in text and f"{cost.rebilled:,}" in text and f"{cost.floor:,}" in text

    out, freed = cm.evict_specific(messages, [first], force=True)
    assert freed > 0 and out is not messages


def test_large_eviction_of_recent_turn_pays_back(base_config, fake_backend):
    cm = ContextManager(base_config, fake_backend)
    messages: list[dict[str, Any]] = []
    for i in range(10):
        messages.extend(_pair(i, 400))
    messages.extend(_pair(99, 60_000))
    messages.extend(_pair(100, 100))
    cm.index_turns(messages)
    big = max(cm.turns, key=lambda t: t.token_cost).turn_id
    cost = cm.eviction_cost(messages, [big])
    assert cost.ok, cost.refusal()


def test_observe_usage_anchors_count_to_provider(base_config, fake_backend):
    cm = ContextManager(base_config, fake_backend)
    messages = _pair(0, 4_000)
    raw, source = cm.count_tokens_with_source(messages)
    assert source == "est"

    provider = 2 * (raw + cm.fixed_overhead())
    cm.observe_usage(provider, messages, cache_read=provider // 2)
    value, source = cm.count_tokens_with_source(messages)
    assert source == "provider"
    assert value + cm.fixed_overhead() == provider

    grown = messages + _pair(1, 4_000)
    value, source = cm.count_tokens_with_source(grown)
    assert source == "provider"
    assert value + cm.fixed_overhead() > provider
    assert abs(value + cm.fixed_overhead() - 2 * provider) < provider * 0.1

    cm.reset_anchor()
    value, source = cm.count_tokens_with_source(messages)
    assert source == "calibrated"
    assert value > raw


def test_calibration_converges_and_is_bounded(base_config, fake_backend):
    cm = ContextManager(base_config, fake_backend)
    messages = _pair(0, 4_000)
    local = fake_backend.count_tokens_estimate(messages) + cm.fixed_overhead()
    for _ in range(8):
        cm.observe_usage(int(local * 1.5), messages)
    assert abs(cm.calibration - 1.5) < 0.02
    cm.observe_usage(local * 100, messages)
    assert cm.calibration <= ContextManager.CALIBRATION_BOUNDS[1]


def test_reserve_clamps_to_requested_max_tokens(base_config):
    base_config.max_context_token_count = 200_000
    base_config.max_response_token_count = 64_000
    base_config.max_tokens = 16_000
    usage = ContextUsage.from_config(base_config, used=0)
    assert usage.reserved == 16_000 and usage.usable == 184_000

    base_config.max_tokens = 64_000
    assert ContextUsage.from_config(base_config, used=0).usable == 136_000
