"""Unit tests for ryu_ai.context.ContextManager.

Focus areas: turn indexing, priority scoring, the tool-pair sanitizer
invariant (the most safety-critical piece — orphaned tool_use/tool_result
pairs cause hard API failures on Bedrock/Anthropic).
"""

from __future__ import annotations

from ryu_ai.context import ContextManager


def _mgr(base_config, fake_backend) -> ContextManager:
    return ContextManager(base_config, fake_backend)


def _user(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _assistant_text(text):
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _assistant_tool(tid, name="bash", inp=None):
    return {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": tid, "name": name, "input": inp or {}}],
    }


def _tool_result(tid, content="ok"):
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tid, "content": content}],
    }


# ── turn indexing ─────────────────────────────────────────────────────────
def test_index_turns_groups_tool_exchanges_into_one_turn(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("do a thing"),
        _assistant_tool("t1"),
        _tool_result("t1"),
        _assistant_text("done"),
        _user("next thing"),
        _assistant_text("ok"),
    ]
    turns = mgr.index_turns(messages)
    assert len(turns) == 2
    assert turns[0].start_idx == 0 and turns[0].end_idx == 4
    assert turns[1].start_idx == 4 and turns[1].end_idx == 6


def test_index_turns_empty(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    assert mgr.index_turns([]) == []


def test_index_turns_extracts_tool_names(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = [_user("x"), _assistant_tool("t1", name="multi_file_read"), _tool_result("t1")]
    turns = mgr.index_turns(messages)
    assert "multi_file_read" in turns[0].tool_names


# ── categorization ────────────────────────────────────────────────────────
def test_categorize_instruction_when_no_tools(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns([_user("hello"), _assistant_text("hi")])
    assert turns[0].category == "instruction"


def test_categorize_compaction(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns([_user("[COMPACTION CONTEXT] summary"), _assistant_text("ok")])
    assert turns[0].category == "compaction"


# ── scoring ───────────────────────────────────────────────────────────────
def test_score_protects_first_and_tail_turns(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(10):
        messages += [_user(f"q{i}"), _assistant_text(f"a{i}")]
    mgr.index_turns(messages)
    # turn 0 always protected; last PROTECTED_TAIL turns protected
    assert mgr.score_turn(mgr.turns[0]) == 1.0
    for t in mgr.turns[-ContextManager.PROTECTED_TAIL:]:
        assert mgr.score_turn(t) == 1.0


def test_score_middle_turn_is_evictable(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(10):
        messages += [_user(f"q{i}"), _assistant_text(f"a{i}")]
    mgr.index_turns(messages)
    mid = mgr.turns[3]
    assert mgr.score_turn(mid) < 1.0


# ── _sanitize_tool_pairs (the critical invariant) ─────────────────────────
def test_sanitize_keeps_valid_pairs():
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        _tool_result("t1"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert out == messages


def test_sanitize_drops_assistant_with_missing_result():
    # assistant tool_use t1 but the following user turn has no matching result
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        _user("unrelated text"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    # the orphaned assistant turn (and the following user turn) are dropped
    assert all(
        not (m.get("role") == "assistant"
             and any(b.get("type") == "tool_use" for b in m.get("content", [])))
        for m in out
    )


def test_sanitize_strips_orphaned_tool_result():
    # user turn carries a tool_result with no preceding tool_use
    messages = [
        _user("go"),
        _assistant_text("thinking"),
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "ghost", "content": "x"},
                {"type": "text", "text": "still here"},
            ],
        },
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    last = out[-1]
    types = [b.get("type") for b in last["content"]]
    assert "tool_result" not in types
    assert "text" in types


def test_sanitize_drops_user_turn_that_becomes_empty():
    messages = [
        _user("go"),
        _assistant_text("thinking"),
        _tool_result("ghost"),  # orphaned, no text — whole turn should vanish
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert len(out) == 2
    assert out[-1]["role"] == "assistant"


def test_sanitize_empty_passthrough():
    assert ContextManager._sanitize_tool_pairs([]) == []


def test_sanitize_handles_string_content():
    messages = [{"role": "user", "content": "plain string"}]
    assert ContextManager._sanitize_tool_pairs(messages) == messages


# ── accurate token counting (task 6) ──────────────────────────────────────
class _CountingBackend:
    """Backend stub that reports an accurate count and tracks call counts."""

    def __init__(self, accurate=None):
        self._accurate = accurate
        self.accurate_calls = 0
        self.estimate_calls = 0

    def send_message(self, messages, system=None, tools_override=None):
        return {"content": [{"type": "text", "text": ""}], "stop_reason": "end_turn"}

    def count_tokens(self, messages, system=None, tools=None):
        self.accurate_calls += 1
        return self._accurate

    def count_tokens_estimate(self, messages):
        self.estimate_calls += 1
        import json
        return int(len(json.dumps(messages)) / 4 * 1.18)

    @property
    def backend_name(self):
        return "counting"


def test_count_tokens_prefers_accurate(base_config):
    backend = _CountingBackend(accurate=4242)
    mgr = ContextManager(base_config, backend)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert mgr.count_tokens(msgs) == 4242
    assert backend.accurate_calls == 1
    assert backend.estimate_calls == 0


def test_count_tokens_falls_back_when_none(base_config):
    backend = _CountingBackend(accurate=None)
    mgr = ContextManager(base_config, backend)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    val = mgr.count_tokens(msgs)
    assert val > 0
    assert backend.estimate_calls == 1


def test_count_tokens_cache_avoids_repeat_calls(base_config):
    backend = _CountingBackend(accurate=100)
    mgr = ContextManager(base_config, backend)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    mgr.count_tokens(msgs)
    mgr.count_tokens(msgs)
    mgr.count_tokens(msgs)
    # Cached after the first call — no repeated accurate API hits.
    assert backend.accurate_calls == 1


def test_count_tokens_cache_invalidated_on_change(base_config):
    backend = _CountingBackend(accurate=100)
    mgr = ContextManager(base_config, backend)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    mgr.count_tokens(msgs)
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": "yo"}]})
    mgr.count_tokens(msgs)
    assert backend.accurate_calls == 2


def test_estimate_buffer_is_118_percent(base_config, fake_backend):
    import json
    msgs = [{"role": "user", "content": [{"type": "text", "text": "x" * 400}]}]
    expected = int(len(json.dumps(msgs)) / 4 * 1.18)
    assert fake_backend.count_tokens_estimate(msgs) == expected


def test_base_backend_count_tokens_returns_none(fake_backend):
    # FakeBackend does not override count_tokens -> inherits base None.
    assert fake_backend.count_tokens([{"role": "user", "content": "hi"}]) is None
