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


def test_sanitize_drops_trailing_tool_use_orphan():
    # Regression: a tool_use that is the *last* turn (no following message at
    # all) must be dropped, else the API rejects with "tool_use ids were found
    # without tool_result blocks immediately after".
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        _tool_result("t1"),
        _assistant_tool("t2"),  # trailing orphan, nothing follows
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    # no assistant tool_use may lack a following matching tool_result
    for i, m in enumerate(out):
        if m.get("role") == "assistant":
            ids = [b.get("id") for b in m.get("content", [])
                   if isinstance(b, dict) and b.get("type") == "tool_use"]
            if not ids:
                continue
            nxt = out[i + 1] if i + 1 < len(out) else None
            res = {b.get("tool_use_id") for b in (nxt.get("content", []) if nxt else [])
                   if isinstance(b, dict) and b.get("type") == "tool_result"}
            assert all(tid in res for tid in ids), f"orphaned tool_use {ids} at idx {i}"


def test_sanitize_drops_partial_match_assistant():
    # assistant emits two tool_uses but only one result comes back
    messages = [
        _user("go"),
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
                {"type": "tool_use", "id": "t2", "name": "y", "input": {}},
            ],
        },
        _tool_result("t1"),  # missing t2
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    # the partially-matched assistant turn and its result turn are removed
    assert all(
        not (m.get("role") == "assistant"
             and any(b.get("type") == "tool_use" for b in m.get("content", [])))
        for m in out
    )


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


# ── new: exponential recency scoring ─────────────────────────────────────────
def test_score_recency_is_monotonic_increasing(base_config, fake_backend):
    """Turns closer to the unprotected tail should score higher than older turns."""
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(12):
        messages += [_user(f"q{i}"), _assistant_text(f"a{i}")]
    mgr.index_turns(messages)
    # All evictable (not first, not tail-4) turns: scores should be strictly
    # non-decreasing as turn_id increases.
    protected_from = len(mgr.turns) - ContextManager.PROTECTED_TAIL
    evictable = [t for t in mgr.turns if t.turn_id != 0 and t.turn_id < protected_from]
    assert len(evictable) >= 3, "need enough turns to test monotonicity"
    scores = [mgr.score_turn(t) for t in evictable]
    # Each successive evictable turn should score >= previous
    # Deliberate pairwise slide: scores[1:] is one shorter by construction,
    # so strict=True would be wrong here (noqa: B905).
    for prev, curr in zip(scores, scores[1:]):  # noqa: B905
        assert curr >= prev - 1e-9, f"score dropped: {prev:.4f} -> {curr:.4f}"


# ── new: extended categories ──────────────────────────────────────────────────
def test_categorize_planning_for_focus_task(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns([_user("[FOCUS TASK] Task 1: do stuff"), _assistant_text("ok")])
    assert turns[0].category == "planning"


def test_categorize_config_for_config_tools(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("update metadata"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "update_metadata", "input": {"key": "x", "value": "y"}}],
        },
        _tool_result("t1", "Metadata 'x' updated successfully"),
    ]
    turns = mgr.index_turns(messages)
    assert turns[0].category == "config"


def test_categorize_planning_for_task_tools(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("expand task"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "task_expand", "input": {"task_id": "1"}}],
        },
        _tool_result("t1", "Task 1 expanded into 3 subtasks"),
    ]
    turns = mgr.index_turns(messages)
    assert turns[0].category == "planning"


def test_categorize_search_files_is_file_read(base_config, fake_backend):
    """search_files should now be treated as a file_read category."""
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("search for something"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "search_files", "input": {"query": "foo"}}],
        },
        _tool_result("t1", "Found 2 matches"),
    ]
    turns = mgr.index_turns(messages)
    assert turns[0].category == "file_read"


# ── new: adler32 cache signature ──────────────────────────────────────────────
def test_count_tokens_cache_uses_content_hash(base_config):
    """Two messages with same len but different content must get different cache keys."""
    msgs_a = [{"role": "user", "content": [{"type": "text", "text": "a" * 10}]}]
    msgs_b = [{"role": "user", "content": [{"type": "text", "text": "b" * 10}]}]
    sig_a = ContextManager._messages_signature(msgs_a)
    sig_b = ContextManager._messages_signature(msgs_b)
    assert sig_a != sig_b, "adler32 must distinguish same-length different-content messages"


# ── new: _extract_file_paths covers new tools ─────────────────────────────────
def test_extract_file_paths_evict_file(base_config, fake_backend):
    messages = [
        _user("evict"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "evict_file", "input": {"path": "foo/bar.py"}}],
        },
        _tool_result("t1", "Evicted"),
    ]
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns(messages)
    assert any("bar.py" in p for p in turns[0].file_paths)


# ── effort blocks ──────────────────────────────────────────────────────────
def _read(tid, path):
    """A file_read turn: view a file via the edit tool."""
    return {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": tid, "name": "str_replace_based_edit_tool",
                     "input": {"command": "view", "path": path}}],
    }


def _build_effort_convo(path_a="alpha.py", path_b="beta.py"):
    """A conversation with a mid-stream file read that is NOT in the protected tail."""
    msgs = [
        _user("start"), _assistant_text("ok"),
        _user("read alpha"), _read("r1", path_a), _tool_result("r1", "alpha contents"),
        _assistant_text("read it"),
    ]
    # pad with filler turns so the read turn falls outside PROTECTED_TAIL
    for i in range(6):
        msgs += [_user(f"filler {i}"), _assistant_text("ack")]
    return msgs


def test_begin_effort_pins_read_file(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2])  # opened before the read
    mgr.index_turns(msgs)
    # the alpha.py read turn must now be pinned (score 1.0) despite being old
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert mgr.score_turn(read_turn) == 1.0


def test_complete_effort_evicts_scoped_read(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2])
    mgr.index_turns(msgs)
    new_msgs, freed = mgr.complete_effort(msgs, name="feature-x")
    assert freed > 0
    # the read should be gone (replaced by an eviction placeholder)
    assert not any("alpha contents" in str(m) for m in new_msgs)
    assert any("context evicted" in str(m) for m in new_msgs)


def test_complete_effort_keeps_file_needed_by_other_effort(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2])
    # a second effort also depends on alpha.py
    mgr.begin_effort("feature-y", messages=msgs[:2], files=["alpha.py"])
    mgr.index_turns(msgs)
    new_msgs, freed = mgr.complete_effort(msgs, name="feature-x")
    # alpha.py is still needed by feature-y → nothing evicted
    assert freed == 0
    assert any("alpha contents" in str(m) for m in new_msgs)


def test_pin_files_protects_extra_file(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo(path_a="alpha.py", path_b="beta.py")
    # also read beta.py in a separate mid-stream turn
    msgs = (
        msgs[:6]
        + [_user("read beta"), _read("r2", "beta.py"), _tool_result("r2", "beta contents")]
        + msgs[6:]
    )
    mgr.begin_effort("feature-x", messages=msgs[:2], auto_track=False)
    added = mgr.pin_files(["beta.py"], name="feature-x")
    assert added == 1
    mgr.index_turns(msgs)
    beta_turn = next(t for t in mgr.turns if any("beta.py" in p for p in t.file_paths))
    assert mgr.score_turn(beta_turn) == 1.0


def test_pin_files_noop_without_effort(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    assert mgr.pin_files(["x.py"]) == 0


def test_active_efforts_tracks_open_close(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    mgr.begin_effort("a", messages=[])
    mgr.begin_effort("b", messages=[])
    assert {e.name for e in mgr.active_efforts()} == {"a", "b"}
    mgr.complete_effort([], name="a")
    assert {e.name for e in mgr.active_efforts()} == {"b"}


def test_complete_unknown_effort_is_noop(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    out, freed = mgr.complete_effort(msgs, name="nope")
    assert freed == 0 and out is msgs


def test_extract_file_paths_diff_files(base_config, fake_backend):
    messages = [
        _user("diff"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "diff_files",
                          "input": {"path_a": "a.py", "path_b": "b.py"}}],
        },
        _tool_result("t1", "diff output"),
    ]
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns(messages)
    names = [p.split("/")[-1] for p in turns[0].file_paths]
    assert "a.py" in names
    assert "b.py" in names


# ── cache-aware auto-eviction ─────────────────────────────────────────────
def _big_turn(i, size):
    """A user+assistant turn whose JSON serialises to roughly ``size`` tokens."""
    filler = "x" * (size * 4)  # ~4 chars/token in the estimate
    return [_user(f"turn {i} {filler}"), _assistant_text(f"reply {i}")]


def test_auto_evict_noop_below_trigger(base_config, fake_backend):
    """Under the (late) trigger threshold nothing is evicted — the cache is
    preserved turn-to-turn rather than nibbled every message."""
    mgr = _mgr(base_config, fake_backend)
    # avail = 92_000; trigger at 0.78 -> ~71_760. Stay well under.
    messages = []
    for i in range(5):
        messages += _big_turn(i, 5_000)  # ~25k total, below trigger
    out, freed = mgr.auto_evict(messages)
    assert freed == 0
    assert out is messages  # untouched -> identical object, cache intact


def test_auto_evict_fires_near_ceiling_and_frees_meaningfully(base_config, fake_backend):
    """Once usage crosses the late trigger we free a big chunk in one shot
    (not a trivial nibble)."""
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(20):
        messages += _big_turn(i, 5_000)  # ~100k, over the 78% trigger
    before = mgr.count_tokens(messages)
    out, freed = mgr.auto_evict(messages)
    assert freed >= mgr.AUTO_EVICT_MIN_FREE
    after = mgr.count_tokens(out)
    assert after < before
    # Brought down toward the target band, not just barely under trigger.
    assert after <= int(mgr._available_tokens() * mgr.AUTO_EVICT_TRIGGER)


def test_auto_evict_targets_oldest_contiguous_span(base_config, fake_backend):
    """Evicted turns form a contiguous prefix run starting at the oldest, so
    the surviving suffix stays byte-identical and the cache breakpoint just
    advances (rather than the prefix becoming swiss cheese)."""
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(20):
        messages += _big_turn(i, 5_000)
    mgr.auto_evict(messages)
    evicted = [t.turn_id for t in mgr.turns if t.evicted]
    assert evicted, "expected some evictions"
    # contiguous and starting at the oldest evictable turn (turn 0 is protected)
    assert evicted == list(range(evicted[0], evicted[0] + len(evicted)))
    assert evicted[0] == 1  # turn 0 always protected, span starts right after
