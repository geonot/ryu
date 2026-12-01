"""Unit tests for ryu_ai.context.ContextManager.

Focus areas: turn indexing, priority scoring, the tool-pair sanitizer
invariant (the most safety-critical piece — orphaned tool_use/tool_result
pairs cause hard API failures on Bedrock/Anthropic).
"""

from __future__ import annotations

import copy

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


def test_categorize_instruction_when_no_tools(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns([_user("hello"), _assistant_text("hi")])
    assert turns[0].category == "instruction"


def test_categorize_compaction(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns([_user("[COMPACTION CONTEXT] summary"), _assistant_text("ok")])
    assert turns[0].category == "compaction"


def test_score_protects_first_and_tail_turns(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(10):
        messages += [_user(f"q{i}"), _assistant_text(f"a{i}")]
    mgr.index_turns(messages)
    assert mgr.score_turn(mgr.turns[0]) == 1.0
    for t in mgr.turns[-ContextManager.PROTECTED_TAIL :]:
        assert mgr.score_turn(t) == 1.0


def test_score_middle_turn_is_evictable(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(10):
        messages += [_user(f"q{i}"), _assistant_text(f"a{i}")]
    mgr.index_turns(messages)
    mid = mgr.turns[3]
    assert mgr.score_turn(mid) < 1.0


def test_sanitize_keeps_valid_pairs():
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        _tool_result("t1"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert out == messages


def test_sanitize_drops_assistant_with_missing_result():
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        _user("unrelated text"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert all(
        not (m.get("role") == "assistant" and any(b.get("type") == "tool_use" for b in m.get("content", [])))
        for m in out
    )


def test_sanitize_strips_orphaned_tool_result():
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
        _tool_result("ghost"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert len(out) == 2
    assert out[-1]["role"] == "assistant"


def test_sanitize_drops_trailing_tool_use_orphan():
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        _tool_result("t1"),
        _assistant_tool("t2"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    for i, m in enumerate(out):
        if m.get("role") == "assistant":
            ids = [b.get("id") for b in m.get("content", []) if isinstance(b, dict) and b.get("type") == "tool_use"]
            if not ids:
                continue
            nxt = out[i + 1] if i + 1 < len(out) else None
            res = {
                b.get("tool_use_id")
                for b in (nxt.get("content", []) if nxt else [])
                if isinstance(b, dict) and b.get("type") == "tool_result"
            }
            assert all(tid in res for tid in ids), f"orphaned tool_use {ids} at idx {i}"


def test_sanitize_drops_partial_match_assistant():
    messages = [
        _user("go"),
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
                {"type": "tool_use", "id": "t2", "name": "y", "input": {}},
            ],
        },
        _tool_result("t1"),
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert all(
        not (m.get("role") == "assistant" and any(b.get("type") == "tool_use" for b in m.get("content", [])))
        for m in out
    )


def test_sanitize_empty_passthrough():
    assert ContextManager._sanitize_tool_pairs([]) == []


def test_sanitize_handles_string_content():
    messages = [{"role": "user", "content": "plain string"}]
    assert ContextManager._sanitize_tool_pairs(messages) == messages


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
    assert fake_backend.count_tokens([{"role": "user", "content": "hi"}]) is None


def test_score_recency_is_monotonic_increasing(base_config, fake_backend):
    """Turns closer to the unprotected tail should score higher than older turns."""
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(12):
        messages += [_user(f"q{i}"), _assistant_text(f"a{i}")]
    mgr.index_turns(messages)
    protected_from = len(mgr.turns) - ContextManager.PROTECTED_TAIL
    evictable = [t for t in mgr.turns if t.turn_id != 0 and t.turn_id < protected_from]
    assert len(evictable) >= 3, "need enough turns to test monotonicity"
    scores = [mgr.score_turn(t) for t in evictable]
    for prev, curr in zip(scores, scores[1:]):  # noqa: B905
        assert curr >= prev - 1e-9, f"score dropped: {prev:.4f} -> {curr:.4f}"


def test_categorize_planning_for_focus_task(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns([_user("[FOCUS TASK] Task 1: do stuff"), _assistant_text("ok")])
    assert turns[0].category == "planning"


def test_categorize_config_for_config_tools(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("remember this"),
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "memory", "input": {"action": "set", "key": "x", "value": "y"}}
            ],
        },
        _tool_result("t1", "Memory set: 'x'"),
    ]
    turns = mgr.index_turns(messages)
    assert turns[0].category == "config"


def test_categorize_planning_for_task_tools(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("expand task"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "task_update", "input": {"task_id": "1"}}],
        },
        _tool_result("t1", "Task 1 updated"),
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


def test_count_tokens_cache_uses_content_hash(base_config):
    """Two messages with same len but different content must get different cache keys."""
    msgs_a = [{"role": "user", "content": [{"type": "text", "text": "a" * 10}]}]
    msgs_b = [{"role": "user", "content": [{"type": "text", "text": "b" * 10}]}]
    sig_a = ContextManager._messages_signature(msgs_a)
    sig_b = ContextManager._messages_signature(msgs_b)
    assert sig_a != sig_b, "adler32 must distinguish same-length different-content messages"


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


def _read(tid, path):
    """A file_read turn: view a file via the edit tool."""
    return {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tid,
                "name": "str_replace_based_edit_tool",
                "input": {"command": "view", "path": path},
            }
        ],
    }


def _build_effort_convo(path_a="alpha.py", path_b="beta.py"):
    """A conversation with a mid-stream file read that is NOT in the protected tail."""
    msgs = [
        _user("start"),
        _assistant_text("ok"),
        _user("read alpha"),
        _read("r1", path_a),
        _tool_result("r1", "alpha contents"),
        _assistant_text("read it"),
    ]
    for i in range(6):
        msgs += [_user(f"filler {i}"), _assistant_text("ack")]
    return msgs


def test_begin_effort_pins_read_file(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2])
    mgr.index_turns(msgs)
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert mgr.score_turn(read_turn) == 1.0


def test_complete_effort_releases_pins_without_evicting(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    snapshot = copy.deepcopy(msgs)
    mgr.begin_effort("feature-x", messages=msgs[:2])
    mgr.index_turns(msgs)
    released = mgr.complete_effort(name="feature-x")
    assert any(p.endswith("alpha.py") for p in released)
    assert msgs == snapshot
    mgr.index_turns(msgs)
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert not read_turn.evicted and mgr.score_turn(read_turn) < 1.0


def test_complete_effort_keeps_file_needed_by_other_effort(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2])
    mgr.begin_effort("feature-y", messages=msgs[:2], files=["alpha.py"])
    mgr.index_turns(msgs)
    released = mgr.complete_effort(name="feature-x")
    assert not any(p.endswith("alpha.py") for p in released)
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert mgr.score_turn(read_turn) == 1.0


def test_evict_thresholds_sit_at_auto_trigger():
    from ryu_ai.context import ContextManager

    assert ContextManager.EVICT_HINT_AT == ContextManager.AUTO_EVICT_TRIGGER == ContextManager.COMPACT_AT
    assert ContextManager.MANUAL_EVICT_FLOOR == ContextManager.COMPACT_AT
    assert ContextManager.AUTO_EVICT_TARGET <= 0.40


def test_pin_files_protects_extra_file(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo(path_a="alpha.py", path_b="beta.py")
    msgs = msgs[:6] + [_user("read beta"), _read("r2", "beta.py"), _tool_result("r2", "beta contents")] + msgs[6:]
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
    mgr.complete_effort(name="a")
    assert {e.name for e in mgr.active_efforts()} == {"b"}


def test_complete_unknown_effort_is_noop(base_config, fake_backend):
    mgr = _mgr(base_config, fake_backend)
    assert mgr.complete_effort(name="nope") == set()


def test_extract_file_paths_multi_file_read(base_config, fake_backend):
    messages = [
        _user("read"),
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "multi_file_read",
                    "input": {"files": [{"path": "a.py"}, {"path": "b.py"}]},
                }
            ],
        },
        _tool_result("t1", "file contents"),
    ]
    mgr = _mgr(base_config, fake_backend)
    turns = mgr.index_turns(messages)
    names = [p.split("/")[-1] for p in turns[0].file_paths]
    assert "a.py" in names
    assert "b.py" in names


def _big_turn(i, size):
    """A user+assistant turn whose JSON serialises to roughly ``size`` tokens."""
    filler = "x" * (size * 4)
    return [_user(f"turn {i} {filler}"), _assistant_text(f"reply {i}")]


def test_auto_evict_noop_below_trigger(base_config, fake_backend):
    """Under the (late) trigger threshold nothing is evicted — the cache is
    preserved turn-to-turn rather than nibbled every message."""
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(5):
        messages += _big_turn(i, 5_000)
    out, freed = mgr.auto_evict(messages)
    assert freed == 0
    assert out is messages


def test_auto_evict_fires_near_ceiling_and_frees_meaningfully(base_config, fake_backend):
    """Once usage crosses the late trigger we free a big chunk in one shot
    (not a trivial nibble)."""
    mgr = _mgr(base_config, fake_backend)
    messages = []
    for i in range(60):
        messages += _big_turn(i, 1_500)
    before = mgr.count_tokens(messages)
    out, freed = mgr.auto_evict(messages)
    assert freed >= mgr.AUTO_EVICT_MIN_FREE
    after = mgr.count_tokens(out)
    assert after < before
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
    assert evicted == list(range(evicted[0], evicted[0] + len(evicted)))
    assert evicted[0] == 1


def _idle_turn(i):
    return [_user(f"unrelated {i}"), _assistant_text("ack")]


def test_idle_effort_auto_closes_and_releases_pins(base_config, fake_backend):
    """An effort whose `end` never comes must not pin files forever."""
    base_config.effort_idle_turns = 2
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2], files=["alpha.py"])
    mgr.index_turns(msgs)
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert mgr.score_turn(read_turn) == 1.0

    # One idle turn is not yet enough.
    assert mgr.sweep_efforts(msgs) == []
    assert [e.name for e in mgr.active_efforts()] == ["feature-x"]

    msgs = msgs + _idle_turn(0)
    closed = mgr.sweep_efforts(msgs)
    assert [c.name for c in closed] == ["feature-x"]
    assert mgr._efforts[0].auto_closed is True
    # The model is told, and told what was released.
    assert "auto-closed" in closed[0].notice
    assert "alpha.py" in closed[0].notice
    assert any("alpha.py" in p for p in closed[0].released)

    # Pins are gone: the scoped read is evictable again.
    assert mgr.active_efforts() == []
    mgr.index_turns(msgs)
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert mgr.score_turn(read_turn) < 1.0


def test_actively_used_effort_is_never_auto_closed(base_config, fake_backend):
    """Reading a pinned file each turn keeps the effort open indefinitely."""
    base_config.effort_idle_turns = 1
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2], files=["alpha.py"])

    for i in range(5):
        msgs = msgs + [
            _user(f"re-read {i}"),
            _read(f"r{i}", "alpha.py"),
            _tool_result(f"r{i}", "alpha contents still"),
        ]
        assert mgr.sweep_efforts(msgs) == [], f"closed under an active effort on sweep {i}"

    assert [e.name for e in mgr.active_efforts()] == ["feature-x"]
    mgr.index_turns(msgs)
    read_turn = next(t for t in mgr.turns if any("alpha.py" in p for p in t.file_paths))
    assert mgr.score_turn(read_turn) == 1.0


def test_effort_sweep_disabled_at_zero(base_config, fake_backend):
    base_config.effort_idle_turns = 0
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2], files=["alpha.py"])
    for i in range(10):
        msgs = msgs + _idle_turn(i)
        assert mgr.sweep_efforts(msgs) == []
    assert [e.name for e in mgr.active_efforts()] == ["feature-x"]


def test_unrelated_reads_do_not_keep_effort_alive(base_config, fake_backend):
    """auto_track pins every file read while open — that must not count as use.

    Absorption adds the new path to the pin set, so comparing against the pins
    *after* absorption makes every turn look like work on the effort and the
    sweep never fires. The countdown has to key off the files it already held.
    """
    base_config.effort_idle_turns = 2
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    mgr.begin_effort("feature-x", messages=msgs[:2], files=["alpha.py"])
    mgr.index_turns(msgs)

    msgs = msgs + [
        _user("read something else"),
        _read("other", "gamma.py"),
        _tool_result("other", "unrelated contents"),
    ]
    assert mgr.sweep_efforts(msgs) == []
    msgs = msgs + _idle_turn(0)
    closed = mgr.sweep_efforts(msgs)
    assert [c.name for c in closed] == ["feature-x"], "an unrelated read kept the effort alive"


def test_effort_opened_mid_turn_is_not_aged_by_that_turn(base_config, fake_backend):
    """`begin` runs mid-turn, so start_msg_idx lands *inside* the current turn.

    Requiring the newest turn to start at or after the effort's index made a
    freshly opened effort invisible for one turn: it aged on work that was
    literally the effort's own opening.
    """
    base_config.effort_idle_turns = 2
    mgr = _mgr(base_config, fake_backend)
    msgs = _build_effort_convo()
    turn = [_user("read alpha for the new effort"), _read("r9", "alpha.py")]
    mid_turn = msgs + turn  # 2 of the turn's 3 messages: the tool_result is still coming
    mgr.begin_effort("feature-x", messages=mid_turn, files=["alpha.py"])
    full = mid_turn + [_tool_result("r9", "alpha contents")]

    assert mgr.sweep_efforts(full) == []
    assert mgr._efforts[0].idle_turns == 0, "its own opening turn aged the effort"


def test_mid_round_eviction_preserves_inflight_assistant_tool_use(base_config, fake_backend):
    """Regression: calling context_evict / task_complete mid-tool-round must NOT
    drop the trailing assistant(tool_use) whose tool_result is still being built.

    Previously _do_evict ran _sanitize_tool_pairs unconditionally, which deleted
    the in-flight assistant message; the loop then appended tool_results with no
    preceding tool_use, causing HTTP 400:
      unexpected `tool_use_id` found in `tool_result` blocks.
    """
    mgr = _mgr(base_config, fake_backend)
    msgs = [
        _user("start"),
        _assistant_text("ok"),
        _user("read alpha"),
        _read("r1", "alpha.py"),
        _tool_result("r1", "alpha contents " * 50),
        _assistant_text("got it"),
    ]
    for i in range(4):
        msgs += [_user(f"filler {i}"), _assistant_text("ack")]
    # Simulate an in-flight tool round: assistant emitted two tool_use blocks and
    # tool 0 (context_evict) is executing before tool_results are appended.
    inflight = {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "tu_evict", "name": "context_evict", "input": {"files": ["alpha.py"]}},
            {"type": "tool_use", "id": "tu_other", "name": "bash", "input": {"command": "echo hi"}},
        ],
    }
    msgs.append(inflight)

    evicted, freed = mgr.evict_files(msgs, ["alpha.py"], force=True)
    assert freed > 0
    assert evicted[-1] == inflight, "in-flight assistant tool_use turn was dropped during mid-round eviction"

    # Once the tool round finishes and appends matching tool_results, strict
    # sanitization must keep the pair intact.
    completed = evicted + [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_evict", "content": "Evicted"},
                {"type": "tool_result", "tool_use_id": "tu_other", "content": "hi"},
            ],
        }
    ]
    assert ContextManager._sanitize_tool_pairs(completed) == completed


def test_index_turns_does_not_split_on_steering_or_job_notice_in_tool_result(base_config, fake_backend):
    """A user message holding tool_result + text (mid-run steering or job notice)
    is a continuation of the current turn, never a new turn boundary."""
    mgr = _mgr(base_config, fake_backend)
    messages = [
        _user("initial prompt"),
        _assistant_text("ack"),
        _user("do work"),
        _assistant_tool("t1", name="multi_file_read", inp={"files": [{"path": "old.py"}]}),
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "contents " * 50},
                {"type": "text", "text": "[USER STEERING — injected mid-run]\n  • status update"},
            ],
        },
        _assistant_text("here is the update"),
    ]
    for i in range(4):
        messages += [_user(f"later {i}"), _assistant_text("ok")]

    turns = mgr.index_turns(messages)
    # Turn 1 must span indices 2..6 (including the steering+tool_result message and reply).
    assert turns[1].start_idx == 2
    assert turns[1].end_idx == 6

    # Evicting turn 1 leaves no orphaned tool_use or tool_result anywhere.
    out, freed = mgr.evict_specific(messages, [1], force=True)
    assert freed > 0
    assert ContextManager._sanitize_tool_pairs(out) == out


def test_sanitize_drops_duplicate_tool_result_ids():
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "first"},
                {"type": "tool_result", "tool_use_id": "t1", "content": "dup"},
            ],
        },
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert len(out) == 3
    assert out[-1]["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": "first"}]


def test_sanitize_keeps_user_text_when_preceding_assistant_orphan_dropped():
    """When an assistant turn with missing tool_result is dropped, a subsequent
    plain user message (or text sibling of a mismatched tool_result) is preserved."""
    messages = [
        _user("go"),
        _assistant_tool("t1"),
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t_wrong", "content": "stale"},
                {"type": "text", "text": "keep this"},
            ],
        },
    ]
    out = ContextManager._sanitize_tool_pairs(messages)
    assert len(out) == 2
    assert out[-1] == {"role": "user", "content": [{"type": "text", "text": "keep this"}]}


def test_single_user_turn_multi_round_loop_splits_and_auto_evicts(base_config, fake_backend):
    """A long autonomous single-prompt tool loop must split per tool round so
    old rounds can be evicted instead of pinning the entire session as turn 0."""
    base_config.max_context_token_count = 40_000
    base_config.max_response_token_count = 4_000
    mgr = _mgr(base_config, fake_backend)

    messages: list[dict] = [_user("audit the whole repo")]
    for i in range(10):
        messages.append(
            _assistant_tool(f"t{i}", name="multi_file_read", inp={"files": [{"path": f"file_{i}.py"}]})
        )
        messages.append(_tool_result(f"t{i}", "x" * 16_000))

    turns = mgr.index_turns(messages)
    # Turn 0 = opening prompt; turns 1..10 = individual tool rounds.
    assert len(turns) == 11
    assert turns[0].start_idx == 0 and turns[0].end_idx == 1
    assert mgr.score_turn(turns[0]) == 1.0
    assert mgr.score_turn(turns[1]) < 1.0

    before = mgr.count_tokens(messages)
    out, freed = mgr.auto_evict(messages)
    assert freed >= mgr.AUTO_EVICT_MIN_FREE
    assert mgr.count_tokens(out) < before
    # Opening user prompt is preserved.
    assert "audit the whole repo" in str(out[0])
    # Roles strictly alternate and tool pairs remain valid.
    roles = [m["role"] for m in out]
    for a, b in zip(roles, roles[1:], strict=False):
        assert a != b, f"consecutive same roles after single-turn eviction: {roles}"
    assert ContextManager._sanitize_tool_pairs(out) == out

    # Re-indexing after eviction marks evicted rounds as already evicted (not re-evictable).
    post_turns = mgr.index_turns(out)
    assert any(t.evicted for t in post_turns)
    assert post_turns[0].start_idx == 0 and post_turns[0].end_idx == 1


def test_single_user_turn_eviction_preserves_mid_run_steering_text(base_config, fake_backend):
    """Steering/job notice text riding on a tool_result message survives round eviction."""
    mgr = _mgr(base_config, fake_backend)
    messages: list[dict] = [_user("start")]
    for i in range(7):
        messages.append(_assistant_tool(f"t{i}", name="multi_file_read", inp={"files": [{"path": f"f{i}.py"}]}))
        blocks = [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "y" * 4000}]
        if i == 0:
            blocks.append({"type": "text", "text": "[USER STEERING] focus on bug 2"})
        messages.append({"role": "user", "content": blocks})

    out, freed = mgr.evict_specific(messages, [1], force=True)
    assert freed > 0
    assert any("[USER STEERING] focus on bug 2" in str(m) for m in out)
    roles = [m["role"] for m in out]
    for a, b in zip(roles, roles[1:], strict=False):
        assert a != b
    assert ContextManager._sanitize_tool_pairs(out) == out
