"""Unit tests for backend message-format conversion helpers.

These exercise the pure conversion functions without instantiating any
network-bound backend.  Round-trip fidelity of tool_use/tool_result pairing
across Anthropic <-> OpenAI <-> Bedrock formats is the key concern.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ryu_ai.backends import (
    AnthropicAWSBackend,
    BedrockBackend,
    ClaudeCodeBackend,
    _openai_format_messages,
    _openai_format_response,
    _openai_format_tools,
)


# ── Anthropic -> OpenAI message conversion ────────────────────────────────
def test_openai_format_plain_user_and_assistant():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
    ]
    out = _openai_format_messages(messages, system="be nice")
    assert out[0] == {"role": "system", "content": "be nice"}
    assert {"role": "user", "content": "hi"} in out
    assert {"role": "assistant", "content": "hello"} in out


def test_openai_format_tool_use_becomes_tool_calls():
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "tc1", "name": "bash", "input": {"command": "ls"}},
            ],
        },
    ]
    out = _openai_format_messages(messages, None)
    assistant = out[0]
    assert assistant["tool_calls"][0]["id"] == "tc1"
    assert assistant["tool_calls"][0]["function"]["name"] == "bash"
    # arguments are JSON-encoded
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}


def test_openai_format_tool_result_becomes_tool_role():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tc1", "content": "output"},
            ],
        },
    ]
    out = _openai_format_messages(messages, None)
    assert out[0] == {"role": "tool", "tool_call_id": "tc1", "content": "output"}


def test_openai_format_tools_schema():
    tools = [{"name": "bash", "description": "run", "input_schema": {"type": "object"}}]
    out = _openai_format_tools(tools)
    assert out[0]["type"] == "function"
    assert out[0]["function"]["name"] == "bash"
    assert out[0]["function"]["parameters"] == {"type": "object"}


# ── OpenAI response -> ryu format ─────────────────────────────────────────
def _fake_openai_response(content=None, tool_calls=None, finish_reason="stop", usage=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def test_openai_response_text():
    resp = _fake_openai_response(content="answer", finish_reason="stop")
    out = _openai_format_response(resp)
    assert out["content"] == [{"type": "text", "text": "answer"}]
    assert out["stop_reason"] == "end_turn"


def test_openai_response_tool_call():
    tc = SimpleNamespace(
        id="tc9",
        function=SimpleNamespace(name="bash", arguments='{"command": "pwd"}'),
    )
    resp = _fake_openai_response(content=None, tool_calls=[tc], finish_reason="tool_calls")
    out = _openai_format_response(resp)
    assert out["stop_reason"] == "tool_use"
    tu = out["content"][0]
    assert tu["type"] == "tool_use"
    assert tu["id"] == "tc9"
    assert tu["input"] == {"command": "pwd"}


def test_openai_response_usage_extracted():
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50)
    resp = _fake_openai_response(content="x", usage=usage)
    out = _openai_format_response(resp)
    assert out["usage"] == {"input_tokens": 100, "output_tokens": 50}


def test_openai_response_malformed_tool_args_default_empty():
    tc = SimpleNamespace(id="tc1", function=SimpleNamespace(name="bash", arguments="{not json"))
    resp = _fake_openai_response(tool_calls=[tc], finish_reason="tool_calls")
    out = _openai_format_response(resp)
    assert out["content"][0]["input"] == {}


# ── Anthropic -> Bedrock Converse conversion ──────────────────────────────
def test_to_bedrock_messages_text():
    # _DummyBedrock binds the conversion methods without running __init__
    # (which would require boto3 + AWS credentials).
    out = _DummyBedrock()._to_bedrock_messages(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    )
    assert out == [{"role": "user", "content": [{"text": "hi"}]}]


def test_to_bedrock_tool_use_and_result_roundtrip():
    bed = _DummyBedrock()
    anthropic_msgs = [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"c": "ls"}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "out"}],
        },
    ]
    out = bed._to_bedrock_messages(anthropic_msgs)
    # assistant toolUse
    assert out[1]["content"][0]["toolUse"]["toolUseId"] == "t1"
    assert out[1]["content"][0]["toolUse"]["name"] == "bash"
    # user toolResult
    assert out[2]["content"][0]["toolResult"]["toolUseId"] == "t1"


def test_validate_bedrock_tool_pairs_drops_orphan_use():
    bed = _DummyBedrock()
    bedrock_msgs = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "bash", "input": {}}}]},
        {"role": "user", "content": [{"text": "no matching result"}]},
    ]
    out = bed._validate_bedrock_tool_pairs(bedrock_msgs)
    assert all(
        not any("toolUse" in b for b in m.get("content", []))
        for m in out
    )


class _DummyBedrock:
    """Bind the conversion methods without running BedrockBackend.__init__."""

    _to_bedrock_messages = BedrockBackend._to_bedrock_messages
    _validate_bedrock_tool_pairs = BedrockBackend._validate_bedrock_tool_pairs


# ── AnthropicAWS response -> ryu format (usage + cost) ────────────────────
class _DummyAnthropicAWS:
    """Bind _to_ryu_response without constructing the SDK-backed backend
    (which requires the optional ``anthropic`` package + API key + workspace)."""

    _to_ryu_response = AnthropicAWSBackend._to_ryu_response


def _fake_anthropic_response(content_blocks, stop_reason="end_turn", usage=None):
    return SimpleNamespace(content=content_blocks, stop_reason=stop_reason, usage=usage)


def test_anthropic_aws_text_and_tool_use():
    blocks = [
        SimpleNamespace(type="text", text="hi"),
        SimpleNamespace(type="tool_use", id="t1", name="bash", input={"c": "ls"}),
    ]
    resp = _fake_anthropic_response(blocks, stop_reason="tool_use")
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "claude-sonnet-4-6")
    assert out["stop_reason"] == "tool_use"
    types = [b["type"] for b in out["content"]]
    assert types == ["text", "tool_use"]
    assert out["content"][1]["id"] == "t1"


def test_anthropic_aws_usage_extracted():
    usage = SimpleNamespace(
        input_tokens=1000,
        output_tokens=200,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response(
        [SimpleNamespace(type="text", text="x")], usage=usage
    )
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "claude-sonnet-4-6")
    assert out["usage"] == {"input_tokens": 1000, "output_tokens": 200}


def test_anthropic_aws_cost_computed_from_pricing():
    # sonnet: input $3/M, output $15/M  ->  1M in + 1M out = $3 + $15 = $18
    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response(
        [SimpleNamespace(type="text", text="x")], usage=usage
    )
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "claude-sonnet-4-6")
    assert out["cost"]["total_cost"] == 18.0
    assert out["cost"]["input_cost"] == 3.0
    assert out["cost"]["output_cost"] == 15.0


def test_anthropic_aws_pricing_key_strips_geo_prefix():
    usage = SimpleNamespace(
        input_tokens=1_000_000, output_tokens=0,
        cache_read_input_tokens=0, cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    # model carries a geo/provider prefix that must be stripped for pricing lookup
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "us.anthropic/claude-sonnet-4-6")
    assert out["cost"]["input_cost"] == 3.0


def test_anthropic_aws_count_tokens_uses_native_api():
    """count_tokens delegates to client.messages.count_tokens and returns
    input_tokens; failures fall back to None (advisory, never fatal)."""
    aws = object.__new__(AnthropicAWSBackend)  # skip SDK-dependent __init__
    aws.config = SimpleNamespace(model="claude-sonnet-4-6", tools=[])
    aws.client = SimpleNamespace(
        messages=SimpleNamespace(
            count_tokens=lambda **kw: SimpleNamespace(input_tokens=777)
        )
    )
    # bind _resolve_model (pure)
    aws._resolve_model = AnthropicAWSBackend._resolve_model.__get__(aws)
    n = AnthropicAWSBackend.count_tokens(aws, [{"role": "user", "content": "hi"}])
    assert n == 777


def test_anthropic_aws_count_tokens_none_on_error():
    aws = object.__new__(AnthropicAWSBackend)
    aws.config = SimpleNamespace(model="claude-sonnet-4-6", tools=[])

    def _boom(**kw):
        raise RuntimeError("count API unavailable")

    aws.client = SimpleNamespace(messages=SimpleNamespace(count_tokens=_boom))
    aws._resolve_model = AnthropicAWSBackend._resolve_model.__get__(aws)
    assert AnthropicAWSBackend.count_tokens(aws, [{"role": "user", "content": "hi"}]) is None


def test_anthropic_aws_count_tokens_empty_is_zero():
    aws = object.__new__(AnthropicAWSBackend)
    assert AnthropicAWSBackend.count_tokens(aws, []) == 0


def test_anthropic_aws_unknown_model_has_usage_but_no_cost():
    usage = SimpleNamespace(
        input_tokens=10, output_tokens=5,
        cache_read_input_tokens=0, cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "totally-unknown-model")
    assert out["usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert "cost" not in out  # no pricing entry -> no cost block


# ── prompt-cache breakpoints ──────────────────────────────────────────────
def test_system_to_text_flattens_structured_blocks():
    blocks = [
        {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "volatile"},
    ]
    assert AnthropicAWSBackend._system_to_text(blocks) == "stable\n\nvolatile"
    assert AnthropicAWSBackend._system_to_text("plain") == "plain"
    assert AnthropicAWSBackend._system_to_text(None) is None


def test_split_system_separates_stable_and_volatile():
    blocks = [
        {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "volatile"},
    ]
    stable, volatile = AnthropicAWSBackend._split_system(blocks)
    assert stable == "stable"
    assert volatile == "volatile"
    # plain string is entirely stable
    assert AnthropicAWSBackend._split_system("all") == ("all", "")


def test_tools_cache_breakpoint_marks_last_tool_only():
    tools = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    out = AnthropicAWSBackend._with_tools_cache_breakpoint(tools)
    assert "cache_control" not in out[0]
    assert "cache_control" not in out[1]
    assert out[-1]["cache_control"] == {"type": "ephemeral"}
    # original list is not mutated
    assert "cache_control" not in tools[-1]


def test_message_cache_breakpoint_marks_last_block_of_last_message():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "done"},
        ]},
    ]
    out = AnthropicAWSBackend._with_message_cache_breakpoint(messages)
    # only the final block of the final message is marked
    assert out[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in out[0]["content"][0]
    # original not mutated
    assert "cache_control" not in messages[-1]["content"][-1]


def test_message_cache_breakpoint_normalises_string_content():
    messages = [{"role": "user", "content": "plain string turn"}]
    out = AnthropicAWSBackend._with_message_cache_breakpoint(messages)
    block = out[-1]["content"][0]
    assert block["type"] == "text"
    assert block["text"] == "plain string turn"
    assert block["cache_control"] == {"type": "ephemeral"}


# ── ClaudeCode (Pro/Max subscription) backend ─────────────────────────────
def _claude_code_stub(subscription_type="max"):
    """A ClaudeCodeBackend with no SDK/network/credentials behind it.

    Only the pure request-shaping and response-conversion logic is exercised,
    so the optional ``anthropic`` package is never imported.
    """
    be = object.__new__(ClaudeCodeBackend)
    be._creds = SimpleNamespace(subscription_type=subscription_type)
    be.config = SimpleNamespace(model="opus", tools=[], prompt_cache=True)
    return be


def test_claude_code_resolves_aliases_from_its_own_table():
    be = _claude_code_stub()
    assert be._resolve_model() == "claude-opus-5"
    be.config.model = "claude-sonnet-4-6"  # raw ids pass through untouched
    assert be._resolve_model() == "claude-sonnet-4-6"


def test_claude_code_prepends_identity_block():
    """OAuth tokens are rejected unless the first system block is the Claude
    Code identity line, so it must lead regardless of what core supplies."""
    be = _claude_code_stub()
    blocks = be._system_param(
        [{"type": "text", "text": "RYU PROMPT", "cache_control": {"type": "ephemeral"}}],
        cache_on=True,
    )
    assert blocks[0] == {"type": "text", "text": ClaudeCodeBackend.IDENTITY}
    # identity carries no breakpoint of its own — the following stable block's
    # breakpoint already covers it, keeping us inside the 4-breakpoint budget
    assert "cache_control" not in blocks[0]
    assert blocks[1]["text"] == "RYU PROMPT"
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}


def test_claude_code_identity_present_even_without_a_system_prompt():
    be = _claude_code_stub()
    assert be._system_param(None, cache_on=True) == [
        {"type": "text", "text": ClaudeCodeBackend.IDENTITY}
    ]


def test_claude_code_strips_cache_markers_when_caching_disabled():
    be = _claude_code_stub()
    blocks = be._system_param(
        [{"type": "text", "text": "RYU", "cache_control": {"type": "ephemeral"}}],
        cache_on=False,
    )
    assert blocks == [
        {"type": "text", "text": ClaudeCodeBackend.IDENTITY},
        {"type": "text", "text": "RYU"},
    ]


def test_claude_code_accepts_a_plain_string_system_prompt():
    be = _claude_code_stub()
    blocks = be._system_param("be terse", cache_on=True)
    assert [b["text"] for b in blocks] == [ClaudeCodeBackend.IDENTITY, "be terse"]


def test_claude_code_reports_usage_at_zero_cost():
    """Subscription usage is flat-rate: tokens are reported, cost is not."""
    be = _claude_code_stub()
    usage = SimpleNamespace(
        input_tokens=100, output_tokens=20,
        cache_read_input_tokens=900, cache_creation_input_tokens=5,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = be._to_ryu_response(resp, "claude-opus-5")
    assert out["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert out["cost"]["total_cost"] == 0.0
    assert out["cost"]["billing"] == "claude-max"
    # cache counts still surface — they drive how fast the plan window burns
    assert out["cost"]["cache_read"] == 900
    assert out["cost"]["cache_write"] == 5


def _rate_limit_error(headers):
    """A stand-in for anthropic.RateLimitError — a real exception so that
    ``raise ... from exc`` behaves as it does against the live SDK."""
    exc = Exception("429")
    exc.response = SimpleNamespace(headers=headers)
    return exc


def test_claude_code_rate_limit_wait_reads_retry_after():
    assert ClaudeCodeBackend._rate_limit_wait(_rate_limit_error({"retry-after": "45"})) == 45.0


def test_claude_code_rate_limit_wait_reads_unified_reset():
    import time as _t
    exc = _rate_limit_error({"anthropic-ratelimit-unified-reset": str(int(_t.time()) + 300)})
    wait = ClaudeCodeBackend._rate_limit_wait(exc)
    assert 250 < wait <= 300


def test_claude_code_rate_limit_wait_none_without_headers():
    assert ClaudeCodeBackend._rate_limit_wait(SimpleNamespace(response=None)) is None
    assert ClaudeCodeBackend._rate_limit_wait(_rate_limit_error({})) is None


def test_claude_code_retries_a_short_rate_limit():
    be = _claude_code_stub()
    assert be._should_retry_rate_limit(_rate_limit_error({"retry-after": "5"}), 0) is True
    # unknown reset -> assume transient and retry
    assert be._should_retry_rate_limit(_rate_limit_error({}), 0) is True


def test_claude_code_fails_fast_on_a_spent_usage_window():
    """Waiting out a five-hour plan window with 15s backoff is pointless —
    surface the reset time and the metered fallback instead."""
    be = _claude_code_stub()
    exc = _rate_limit_error({"retry-after": "3600"})
    with pytest.raises(RuntimeError, match="usage limit reached"):
        be._should_retry_rate_limit(exc, 0)
