"""Prompt-cache prefix hygiene.

These tests exist because the previous cache verification (memory entry
``cache_strategy_verified_v226``) checked that the REQUEST WAS CONSTRUCTED with
cache_control markers, and concluded caching worked. It did not: the per-turn
status tail sat inside the ``system`` block, so ~2,300 tokens of prefix were
re-written on every single request for the entire recorded history.

The lesson encoded here: assert the SHAPE THAT MAKES CACHING POSSIBLE (what is
stable, and where the breakpoint sits relative to what changes), not merely
that a marker is present somewhere.
"""

from __future__ import annotations

from typing import Any

import pytest

from ryu_ai.backends import STATUS_MESSAGE_KEY, strip_internal_keys
from ryu_ai.core import Ryu
from ryu_ai.dialects.anthropic import AnthropicDialect


def _stub_ryu(base_config, messages, parts):
    """A Ryu whose `messages` property is real but whose deps are stubbed.

    Uses a throwaway SUBCLASS rather than patching `messages` onto Ryu itself:
    the property is defined on the class, and assigning to `type(ryu).messages`
    mutates the real class for every other test in the session (it did — it
    broke the whole TUI focus-ring suite).
    """
    from ryu_ai.core import Ryu

    class _StubRyu(Ryu):
        messages = property(lambda self: self._stub_messages)

    ryu = _StubRyu.__new__(_StubRyu)
    ryu.config = base_config
    ryu._stub_messages = messages
    ryu._build_system_parts = parts
    return ryu


def _msg(role: str, text: str, **extra: Any) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "text", "text": text}], **extra}


def _status(text: str = "## Live Status\n- tokens: ~1") -> dict[str, Any]:
    return _msg("user", text, **{STATUS_MESSAGE_KEY: True})


def _cache_marked(msg: dict[str, Any]) -> bool:
    content = msg.get("content")
    if not isinstance(content, list) or not content:
        return False
    return "cache_control" in content[-1]


def test_breakpoint_anchors_before_the_status_tail():
    """The status tail changes every turn. Marking it would cache content
    guaranteed to differ next request — measured at ~1,977 wasted cache-write
    tokens/turn."""
    msgs = [_msg("user", "real work"), _status()]
    out = AnthropicDialect.with_message_cache_breakpoint(msgs)
    assert _cache_marked(out[-2]), "durable message should carry the breakpoint"
    assert not _cache_marked(out[-1]), "status tail must stay outside the cached prefix"


def test_breakpoint_marks_the_last_message_when_there_is_no_status_tail():
    msgs = [_msg("user", "a"), _msg("assistant", "b")]
    out = AnthropicDialect.with_message_cache_breakpoint(msgs)
    assert _cache_marked(out[-1])


def test_lone_status_message_still_gets_marked():
    """Degenerate case: never leave a request with no breakpoint at all."""
    out = AnthropicDialect.with_message_cache_breakpoint([_status()])
    assert _cache_marked(out[-1])


def test_breakpoint_does_not_mutate_the_caller_list():
    msgs = [_msg("user", "a"), _status()]
    AnthropicDialect.with_message_cache_breakpoint(msgs)
    assert not _cache_marked(msgs[0])
    assert not _cache_marked(msgs[1])


def test_status_key_is_stripped_before_send():
    msgs = [_msg("user", "a"), _status()]
    assert all(STATUS_MESSAGE_KEY not in m for m in strip_internal_keys(msgs))


def test_strip_is_a_noop_without_internal_keys():
    msgs = [_msg("user", "a")]
    assert strip_internal_keys(msgs) is msgs


def test_trace_reads_cache_counts_from_cost(base_config, chdir_tmp):
    """Backends normalise cache counts into `cost` (as cache_read/cache_write);
    the raw `usage` echo has only input/output. Reading `usage` is why /stats
    showed a 0% hit rate across 1,219 calls while caching was working."""
    from ryu_ai.core import Ryu

    events: list[dict[str, Any]] = []
    ryu = Ryu.__new__(Ryu)
    ryu._emit_trace = lambda kind, **kw: events.append({"kind": kind, **kw})  # type: ignore[method-assign]

    Ryu._trace_api(
        ryu,
        {
            "usage": {"input_tokens": 5, "output_tokens": 7},
            "cost": {"cache_read": 9805, "cache_write": 14, "total_cost": 0.0},
            "stop_reason": "end_turn",
        },
        1.0,
    )

    assert events[0]["cache_read_tokens"] == 9805
    assert events[0]["cache_write_tokens"] == 14


def test_trace_still_prefers_native_usage_field_names(base_config, chdir_tmp):
    """A backend that does surface Anthropic's native names must keep working."""
    from ryu_ai.core import Ryu

    events: list[dict[str, Any]] = []
    ryu = Ryu.__new__(Ryu)
    ryu._emit_trace = lambda kind, **kw: events.append({"kind": kind, **kw})  # type: ignore[method-assign]

    Ryu._trace_api(
        ryu,
        {
            "usage": {
                "input_tokens": 5,
                "output_tokens": 7,
                "cache_read_input_tokens": 111,
                "cache_creation_input_tokens": 222,
            },
            "cost": {"cache_read": 9805, "cache_write": 14},
        },
        1.0,
    )

    assert events[0]["cache_read_tokens"] == 111
    assert events[0]["cache_write_tokens"] == 222


def test_trace_reads_openai_cache_read_tokens_without_double_counting(base_config, chdir_tmp):
    """OpenAI-dialect decode writes usage['cache_read_tokens'] and inclusive input_tokens.

    _trace_api must capture cache_read_tokens and normalise input_tokens to
    uncached tokens so effectiveness.py (input + cache_read + cache_write)
    computes the exact prompt total and cache hit rate.
    """
    from ryu_ai.core import Ryu
    from ryu_ai.effectiveness import SessionMetrics

    events: list[dict[str, Any]] = []
    ryu = Ryu.__new__(Ryu)
    ryu._emit_trace = lambda kind, **kw: events.append({"kind": kind, **kw})  # type: ignore[method-assign]

    Ryu._trace_api(
        ryu,
        {
            "usage": {"input_tokens": 1000, "output_tokens": 50, "cache_read_tokens": 800},
            "stop_reason": "end_turn",
        },
        0.5,
    )

    ev = events[0]
    assert ev["input_tokens"] == 200
    assert ev["cache_read_tokens"] == 800
    m = SessionMetrics(
        session="s1",
        api_calls=1,
        input_tokens=ev["input_tokens"],
        cache_read_tokens=ev["cache_read_tokens"],
    )
    assert m.prompt_tokens == 1000
    assert m.cache_hit_rate == pytest.approx(0.8)


def test_trace_api_openai_usage_does_not_double_count_cache_writes():
    """Trace 2026-11-30: input 79,272 vs write 79,268 — writes counted twice."""
    from ryu_ai.core import Ryu
    from ryu_ai.effectiveness import SessionMetrics

    events: list[dict[str, Any]] = []
    ryu = Ryu.__new__(Ryu)
    ryu._emit_trace = lambda kind, **kw: events.append({"kind": kind, **kw})  # type: ignore[method-assign]
    Ryu._trace_api(
        ryu,
        {
            "usage": {
                "input_tokens": 92963,
                "output_tokens": 50,
                "cache_read_tokens": 13691,
                "cache_write_tokens": 79268,
            },
            "stop_reason": "end_turn",
        },
        0.5,
    )
    ev = events[0]
    assert ev["input_tokens"] == 4
    m = SessionMetrics(
        session="s",
        api_calls=1,
        input_tokens=ev["input_tokens"],
        cache_read_tokens=ev["cache_read_tokens"],
        cache_write_tokens=ev["cache_write_tokens"],
    )
    assert m.prompt_tokens == 92963


def test_install_trace_hook_captures_openai_cache_read_tokens(base_config):
    from collections import deque
    from types import SimpleNamespace

    from ryu_ai.core import Ryu

    ryu = Ryu.__new__(Ryu)
    ryu.config = base_config
    ryu._trace_enabled = True
    ryu._trace_buffer = deque(maxlen=16)
    api = SimpleNamespace(
        backend_name="venice",
        send_message=lambda msgs, system=None, tools_override=None: {
            "usage": {"input_tokens": 500, "output_tokens": 20, "cache_read_tokens": 400},
        },
    )
    ryu.api = api
    Ryu._install_trace_hook(ryu)
    api.send_message([{"role": "user", "content": "hi"}], system="sys")
    assert len(ryu._trace_buffer) == 1
    assert ryu._trace_buffer[0]["cache_read"] == 400


def test_system_blocks_carry_no_volatile_content(monkeypatch, base_config, chdir_tmp):
    """The whole bug: a block that changes each turn inside the cached prefix.

    The system prompt must be byte-identical across turns even as the live
    token count and message list change.
    """
    from ryu_ai.core import Ryu

    ryu = Ryu.__new__(Ryu)
    ryu.config = base_config
    ryu._build_system_parts = lambda: ("STABLE BODY", "VOLATILE ~123")  # type: ignore[method-assign]

    blocks = Ryu._build_system_blocks(ryu)
    assert isinstance(blocks, list) and len(blocks) == 1
    assert blocks[0]["text"] == "STABLE BODY"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "VOLATILE" not in str(blocks)


def test_status_tail_is_appended_to_messages_not_system(base_config):
    ryu = _stub_ryu(base_config, [_msg("user", "hi")], lambda: ("STABLE", "VOLATILE ~123"))
    out = ryu.messages_with_status()
    assert len(out) == 2
    assert out[-1][STATUS_MESSAGE_KEY] is True
    assert "VOLATILE" in out[-1]["content"][0]["text"]
    assert len(ryu.messages) == 1, "original list must be untouched"


def test_status_tail_is_skipped_after_an_unanswered_tool_use(base_config):
    """Slipping a status message between a tool_use and its tool_result would
    break the pairing invariant the send path works to enforce."""
    pending = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}],
    }
    ryu = _stub_ryu(base_config, [_msg("user", "hi"), pending], lambda: ("STABLE", "VOLATILE"))
    assert ryu.messages_with_status() is ryu.messages, "must not append after a pending tool_use"


def test_status_tail_failure_never_breaks_a_send(base_config):
    """The tail is advisory. A partially-built Ryu (no .memory) must still send."""

    def boom():
        raise AttributeError("'Ryu' object has no attribute 'memory'")

    ryu = _stub_ryu(base_config, [_msg("user", "hi")], boom)
    assert ryu.messages_with_status() is ryu.messages


def test_metadata_write_mid_session_keeps_system_prefix_byte_identical(base_config, tmp_path, monkeypatch):
    """A metadata write mid-session must not rewrite the cached prefix; the
    change surfaces in the volatile tail instead."""
    from ryu_ai.metadata import MetadataStore

    monkeypatch.chdir(tmp_path)
    MetadataStore(tmp_path).set("stack", "python")

    class _R(Ryu):
        messages = property(lambda self: [])
        system_mode = property(lambda self: "code", lambda self, v: None)

    ryu = _R.__new__(_R)
    ryu.config = base_config
    ryu.memory = None
    ryu.orchestrator = None

    class _Api:
        def count_tokens_estimate(self, _m):
            return 1_000

    ryu.api = _Api()
    ryu._build_project_commands_section = lambda: ""
    ryu.config.system_prompt_template = "BASE {{ project_metadata }}"

    stable1, tail1 = ryu._build_system_parts()
    assert "stack=python" in stable1
    assert "Project Metadata" not in tail1

    MetadataStore(tmp_path).set("goal", "ship-v2")
    stable2, tail2 = ryu._build_system_parts()
    assert stable2 == stable1
    assert "ship-v2" not in stable2
    assert "## Project Metadata (updated" in tail2 and "goal=ship-v2" in tail2


def test_status_tail_has_no_memory_digest_and_reports_window(base_config, tmp_path, monkeypatch):
    """Memories are fetched on demand (memory_list / memory_get), never injected.
    Outcome check: build the REAL tail from a populated store and inspect it."""
    from ryu_ai.memory import MemoryStore

    monkeypatch.chdir(tmp_path)
    store = MemoryStore(tmp_path)
    store.set("secret_decision", "BODY-SHOULD-NOT-APPEAR", summary="SUMMARY-SHOULD-NOT-APPEAR", kind="decision")
    store.pin("secret_decision")

    class _R(Ryu):
        messages = property(lambda self: [])
        system_mode = property(lambda self: "code", lambda self, v: None)

    ryu = _R.__new__(_R)
    ryu.config = base_config
    ryu.config.max_context_token_count = 200_000
    ryu.memory = store
    ryu.orchestrator = None

    class _Api:
        def count_tokens_estimate(self, _m):
            return 50_000

    ryu.api = _Api()
    ryu._load_project_metadata = lambda: ("", None)
    ryu._build_project_commands_section = lambda: ""
    _stable, tail = ryu._build_system_parts()
    whole = _stable + tail
    assert "## Memory" not in whole
    assert "BODY-SHOULD-NOT-APPEAR" not in whole and "SUMMARY-SHOULD-NOT-APPEAR" not in whole
    assert "~50,000 / 192,000 usable (26%, est; 8,000 reserved for output, 200,000 hard limit)" in tail
    assert "Memories stored: 1" in tail
