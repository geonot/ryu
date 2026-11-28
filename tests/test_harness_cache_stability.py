"""Cache-stability guarantees for the request prefix and stubbed results."""

from __future__ import annotations

from ryu_ai.dialects.anthropic import AnthropicDialect
from ryu_ai.ir import STATUS_MESSAGE_KEY
from ryu_ai.tools import ToolExecutor


def _marked(msg):
    content = msg.get("content")
    return isinstance(content, list) and any("cache_control" in b for b in content if isinstance(b, dict))


def test_breakpoints_on_tail_and_the_message_before_it():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]},
        {"role": "user", "content": [{"type": "text", "text": "status"}], STATUS_MESSAGE_KEY: True},
    ]
    out = AnthropicDialect.with_message_cache_breakpoint(msgs)
    assert [_marked(m) for m in out] == [False, True, True, False]
    assert not any(_marked(m) for m in msgs), "input must not be mutated"


def test_full_request_stays_within_four_breakpoints():
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    tools = [{"name": "t", "description": "d", "input_schema": {"type": "object"}}]
    req = AnthropicDialect.encode(msgs, ("stable", ""), tools, "m", 100)
    n = sum(1 for b in req["system"] if "cache_control" in b)
    n += sum(1 for t in req["tools"] if "cache_control" in t)
    n += sum(1 for m in req["messages"] if _marked(m))
    assert n == 4


def test_stub_preview_keeps_head_and_tail():
    text = "\n".join(f"line {i:05d}" for i in range(5_000))
    preview = ToolExecutor._stub_preview(text)
    assert preview.startswith("line 00000")
    assert preview.rstrip().endswith("line 04999")
    assert "bytes omitted" in preview
    assert len(preview) < 2_000


def test_stub_preview_passes_short_text_through():
    assert ToolExecutor._stub_preview("short") == "short"
