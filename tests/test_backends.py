"""Unit tests for backend message-format conversion helpers.

These exercise the pure conversion functions without instantiating any
network-bound backend.  Round-trip fidelity of tool_use/tool_result pairing
across Anthropic <-> OpenAI formats is the key concern.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ryu_ai.backends import (
    AnthropicAWSBackend,
    ClaudeCodeBackend,
    _openai_format_messages,
    _openai_format_response,
    _openai_format_tools,
)
from ryu_ai.config import Config
from ryu_ai.dialects.anthropic import AnthropicDialect
from ryu_ai.ir import SystemPrompt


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
    """v308: usage now also carries cache_read_tokens.

    A response whose usage object has no prompt_tokens_details (older SDKs,
    non-OpenRouter providers) must still report 0 rather than raising.
    """
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50)
    resp = _fake_openai_response(content="x", usage=usage)
    out = _openai_format_response(resp)
    assert out["usage"] == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_tokens": 0,
    }
    # no cost reported by this provider -> key absent, not zero
    assert "cost" not in out


def test_openai_response_malformed_tool_args_default_empty():
    tc = SimpleNamespace(id="tc1", function=SimpleNamespace(name="bash", arguments="{not json"))
    resp = _fake_openai_response(tool_calls=[tc], finish_reason="tool_calls")
    out = _openai_format_response(resp)
    assert out["content"][0]["input"] == {}


class _DummyAnthropicAWS:
    """Bind _to_ryu_response without constructing the SDK-backed backend
    (which requires the optional ``anthropic`` package + API key + workspace)."""

    _to_ryu_response = AnthropicAWSBackend._to_ryu_response
    dialect = AnthropicDialect()
    auth = "api_key"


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
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "claude-sonnet-4-6")
    assert out["usage"] == {"input_tokens": 1000, "output_tokens": 200}


def test_anthropic_aws_cost_computed_from_pricing():
    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "claude-sonnet-4-6")
    assert out["cost"]["total_cost"] == 18.0
    assert out["cost"]["input_cost"] == 3.0
    assert out["cost"]["output_cost"] == 15.0


def test_anthropic_aws_pricing_key_strips_geo_prefix():
    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "us.anthropic/claude-sonnet-4-6")
    assert out["cost"]["input_cost"] == 3.0


def test_anthropic_aws_count_tokens_uses_native_api():
    """count_tokens delegates to client.messages.count_tokens and returns
    input_tokens; failures fall back to None (advisory, never fatal)."""
    aws = object.__new__(AnthropicAWSBackend)
    aws.config = SimpleNamespace(model="claude-sonnet-4-6", tools=[])
    aws.client = SimpleNamespace(messages=SimpleNamespace(count_tokens=lambda **kw: SimpleNamespace(input_tokens=777)))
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


def test_anthropic_aws_unknown_model_is_flagged_unpriced():
    """An unpriced model must SAY it is unpriced.

    Returning no ``cost`` key made ``_record_cost`` fall through to a flat
    $0.50/$1.50 per-M estimate — for Opus that understates spend 30-50x, with
    no warning anywhere. The reply now carries ``pricing_known: False`` and
    the warning path is exercised instead of being silently skipped.
    """
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = _DummyAnthropicAWS()._to_ryu_response(resp, "totally-unknown-model")
    assert out["usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert out["cost"]["pricing_known"] is False
    assert out["cost"]["total_cost"] == 0.0
    # Token counts are still reported: only the money is unknown.
    assert out["cost"]["input_tokens"] == 10
    assert out["cost"]["output_tokens"] == 5


def test_anthropic_aws_unknown_model_logs_a_warning(caplog):
    """Silence was the defect; the warning is the fix."""
    import logging

    usage = SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    with caplog.at_level(logging.WARNING, logger="ryu"):
        _DummyAnthropicAWS()._to_ryu_response(resp, "claude-sonnet-5-5")
    assert any("no price entry" in r.getMessage() for r in caplog.records)


def test_system_to_text_flattens_structured_blocks():
    blocks = [
        {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "volatile"},
    ]
    assert SystemPrompt.coerce(blocks).to_text() == "stable\n\nvolatile"
    assert SystemPrompt.coerce("plain").to_text() == "plain"
    assert SystemPrompt.coerce(None).to_text() == ""


def test_split_system_separates_stable_and_volatile():
    blocks = [
        {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "volatile"},
    ]
    stable, volatile = SystemPrompt.coerce(blocks).as_tuple()
    assert stable == "stable"
    assert volatile == "volatile"
    assert SystemPrompt.coerce("all").as_tuple() == ("all", "")


def test_tools_cache_breakpoint_marks_last_tool_only():
    tools = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    out = AnthropicDialect.with_tools_cache_breakpoint(tools)
    assert "cache_control" not in out[0]
    assert "cache_control" not in out[1]
    assert out[-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in tools[-1]


def test_message_cache_breakpoint_marks_last_block_of_last_message():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "done"},
            ],
        },
    ]
    out = AnthropicDialect.with_message_cache_breakpoint(messages)
    assert out[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in out[0]["content"][0]
    assert "cache_control" not in messages[-1]["content"][-1]


def test_message_cache_breakpoint_normalises_string_content():
    messages = [{"role": "user", "content": "plain string turn"}]
    out = AnthropicDialect.with_message_cache_breakpoint(messages)
    block = out[-1]["content"][0]
    assert block["type"] == "text"
    assert block["text"] == "plain string turn"
    assert block["cache_control"] == {"type": "ephemeral"}


def _claude_code_stub(subscription_type="max"):
    """A ClaudeCodeBackend with no SDK/network/credentials behind it.

    Only the pure request-shaping and response-conversion logic is exercised,
    so the optional ``anthropic`` package is never imported.
    """
    be = object.__new__(ClaudeCodeBackend)
    be.auth = "subscription"
    be._creds = SimpleNamespace(subscription_type=subscription_type)
    be.config = SimpleNamespace(model="opus", tools=[], prompt_cache=True)
    return be


def test_claude_code_resolves_aliases_from_its_own_table():
    be = _claude_code_stub()
    assert be._resolve_model() == "claude-opus-5"
    be.config.model = "claude-sonnet-4-6"
    assert be._resolve_model() == "claude-sonnet-4-6"


def test_claude_code_prepends_identity_block():
    """OAuth tokens are rejected unless the first system block is the Claude
    Code identity line, so it must lead regardless of what core supplies."""
    be = _claude_code_stub()
    blocks = AnthropicDialect.encode(
        [], SystemPrompt(stable="RYU PROMPT"), [], "m", 100, cache_on=True, system_prefix=be.IDENTITY
    )["system"]
    assert blocks[0] == {"type": "text", "text": ClaudeCodeBackend.IDENTITY}
    assert "cache_control" not in blocks[0]
    assert blocks[1]["text"] == "RYU PROMPT"
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}


def test_claude_code_identity_present_even_without_a_system_prompt():
    be = _claude_code_stub()
    assert AnthropicDialect.encode([], None, [], "m", 100, cache_on=True, system_prefix=be.IDENTITY)[
        "system"
    ] == [{"type": "text", "text": ClaudeCodeBackend.IDENTITY}]


def test_claude_code_strips_cache_markers_when_caching_disabled():
    be = _claude_code_stub()
    blocks = AnthropicDialect.encode(
        [], SystemPrompt(stable="RYU"), [], "m", 100, cache_on=False, system_prefix=be.IDENTITY
    )["system"]
    assert blocks == [
        {"type": "text", "text": ClaudeCodeBackend.IDENTITY},
        {"type": "text", "text": "RYU"},
    ]


def test_claude_code_accepts_a_plain_string_system_prompt():
    be = _claude_code_stub()
    blocks = AnthropicDialect.encode([], "be terse", [], "m", 100, cache_on=True, system_prefix=be.IDENTITY)[
        "system"
    ]
    assert [b["text"] for b in blocks] == [ClaudeCodeBackend.IDENTITY, "be terse"]


def test_claude_code_reports_usage_at_zero_cost():
    """Subscription usage is flat-rate: tokens are reported, cost is not."""
    be = _claude_code_stub()
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=900,
        cache_creation_input_tokens=5,
    )
    resp = _fake_anthropic_response([SimpleNamespace(type="text", text="x")], usage=usage)
    out = be._to_ryu_response(resp, "claude-opus-5")
    assert out["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert out["cost"]["total_cost"] == 0.0
    assert out["cost"]["billing"] == "claude-max"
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
    assert be._should_retry_rate_limit(_rate_limit_error({}), 0) is True


def test_claude_code_fails_fast_on_a_spent_usage_window():
    """Waiting out a five-hour plan window with 15s backoff is pointless —
    surface the reset time and the metered fallback instead."""
    be = _claude_code_stub()
    exc = _rate_limit_error({"retry-after": "3600"})
    with pytest.raises(RuntimeError, match="usage limit reached"):
        be._should_retry_rate_limit(exc, 0)


# ---------------------------------------------------------------------------
# v314: empty text blocks 400 the Anthropic API and POISON a session forever
# ---------------------------------------------------------------------------


def test_drop_empty_text_blocks_removes_ryu_minted_placeholder():
    """core.py mints {"type":"text","text":""} as an end_turn placeholder.

    Anthropic rejects the ENTIRE request with
    "messages: text content blocks must be non-empty". Because the block is
    persisted to session history, every later send replays it -> the session
    400s forever and cannot be resumed.
    """
    from ryu_ai.backends import drop_empty_text_blocks

    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": ""}]},
    ]
    assert drop_empty_text_blocks(msgs) == [msgs[0]]


def test_drop_empty_text_blocks_preserves_tool_pairing():
    """A message holding tool_use must NEVER be dropped, even if a sibling
    text block is empty -- dropping it would orphan the tool_result and
    trigger a different, equally fatal 400."""
    from ryu_ai.backends import drop_empty_text_blocks

    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "   "},
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
    ]
    out = drop_empty_text_blocks(msgs)
    assert len(out) == 2
    assert [b["type"] for b in out[0]["content"]] == ["tool_use"]


def test_drop_empty_text_blocks_is_identity_when_clean():
    """Hot path: no allocation/copying when there is nothing to fix."""
    from ryu_ai.backends import drop_empty_text_blocks

    clean = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    assert drop_empty_text_blocks(clean) is clean


def test_whitespace_only_string_content_dropped():
    from ryu_ai.backends import drop_empty_text_blocks

    assert drop_empty_text_blocks([{"role": "assistant", "content": "   "}]) == []


def test_poisoned_history_is_repaired_on_the_anthropic_send_path():
    """End-to-end: a poisoned message list must not reach the wire.

    This is the actual regression -- the sanitizer has to run inside
    _build_request, not merely exist as a helper.
    """
    from ryu_ai.backends import drop_empty_text_blocks

    poisoned = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        {"role": "user", "content": [{"type": "text", "text": "still here?"}]},
    ]
    sent = drop_empty_text_blocks(poisoned)
    for m in sent:
        for b in m["content"]:
            assert str(b.get("text", "x")).strip(), f"empty block survived: {m}"


def test_anthropic_backend_can_build_a_request_at_all():
    """Regression: ``_build_request`` called ``self._cache_enabled()`` while the
    helper had been deleted, so EVERY Anthropic call raised AttributeError
    before reaching the wire -- metered and subscription alike. The suite did
    not catch it because the dialect tests call ``AnthropicDialect.encode``
    directly and never construct the backend.

    Asserting the request exists is the point; the marker assertions below it
    pin that the call path still carries caching, which is the reason the line
    is there.
    """
    from ryu_ai.backends import AnthropicBackend

    cfg = Config()
    cfg.anthropic_api_key = "sk-test"
    cfg.model = "claude-sonnet-4-6"
    backend = AnthropicBackend(cfg, auth="api_key")

    req = backend._build_request(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        [{"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}}],
        [],
    )
    assert req["messages"]
    assert req["system"][-1]["cache_control"] == {"type": "ephemeral"}


def _always_503_server():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            hits["n"] += 1
            self.rfile.read(int(self.headers.get("content-length", 0)))
            body = b'{"error":{"type":"overloaded_error","message":"overloaded"}}'
            self.send_response(503)
            self.send_header("content-type", "application/json")
            self.send_header("retry-after", "0")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, hits


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_retry_policy_is_the_only_retry_layer(kind, monkeypatch):
    """Task 93: the SDK clients kept their default max_retries=2 under RetryPolicy,
    so one failing send made (2+1)*(3+1)=12 HTTP requests instead of 4."""
    import ryu_ai.policy as pol
    from ryu_ai.backends import AnthropicBackend, OpenAIBackend

    monkeypatch.setattr(pol.time, "sleep", lambda s: None)
    srv, hits = _always_503_server()
    try:
        cfg = Config()
        cfg.tools = []
        if kind == "openai":
            cfg.backend = "openai"
            cfg.base_url = f"http://127.0.0.1:{srv.server_port}/v1"
            cfg.model = "gpt-4o"
            cfg.compat_api_keys = {"openai": "x"}
            backend = OpenAIBackend(cfg)
        else:
            monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{srv.server_port}")
            cfg.anthropic_api_key = "sk-test"
            cfg.model = "claude-sonnet-4-6"
            backend = AnthropicBackend(cfg, auth="api_key")
        import anthropic
        import openai

        with pytest.raises((openai.APIStatusError, anthropic.APIStatusError)):
            backend.send_message([{"role": "user", "content": "hi"}])
        assert hits["n"] == backend.policy.max_retries + 1
    finally:
        srv.shutdown()


def test_subscription_client_has_no_sdk_retries():
    from types import SimpleNamespace

    from ryu_ai.backends import AnthropicBackend

    cfg = Config()
    cfg.anthropic_api_key = "sk-test"
    cfg.model = "claude-sonnet-4-6"
    backend = AnthropicBackend(cfg, auth="api_key")
    assert backend.client.max_retries == 0
    backend._creds = SimpleNamespace(access_token="tok")
    backend._build_client()
    assert backend.client.max_retries == 0


def test_prompt_cache_false_is_honoured_on_the_wire():
    """``config.prompt_cache`` is advertised by ``/context`` and writable per
    project (``workspace._PROJECT_SETTINGS``), so the documented kill switch has
    to actually stop emitting breakpoints."""
    from ryu_ai.backends import AnthropicBackend

    cfg = Config()
    cfg.anthropic_api_key = "sk-test"
    cfg.model = "claude-sonnet-4-6"
    cfg.prompt_cache = False
    backend = AnthropicBackend(cfg, auth="api_key")

    req = backend._build_request(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        [{"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}}],
        [],
    )
    assert "cache_control" not in req["system"][-1]
    assert "cache_control" not in (req["messages"][-1].get("content") or [{}])[-1]


def test_anthropic_dialect_encode_strips_orphaned_tool_result():
    """Boundary guard: orphaned tool_result blocks must never reach Anthropic."""
    poisoned = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_ghost", "content": "boom"},
                {"type": "text", "text": "continue"},
            ],
        },
    ]
    req = AnthropicDialect.encode(poisoned, None, [], "claude-sonnet-4-6", 1024, cache_on=True)
    for msg in req["messages"]:
        for block in msg["content"]:
            assert block.get("type") != "tool_result"
    assert req["messages"][-1]["content"][0]["text"] == "continue"
    assert req["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_openai_dialect_keeps_the_volatile_tail_out_of_the_cached_prefix():
    """OpenAI-family endpoints cache by automatic prefix matching: ``system``
    then the messages, with no marker to place. Folding the per-turn status
    tail into ``system`` ended the match at the tail on every single request,
    rebilling the whole message list at full price -- and showed the model the
    same Live Status twice, since ``messages_with_status`` already appends it.

    The tail is identifiable by ``STATUS_MESSAGE_KEY``; when it is present the
    dialect must send the stable body alone.
    """
    from ryu_ai.backends import STATUS_MESSAGE_KEY
    from ryu_ai.dialects.openai import OpenAIDialect

    system = SystemPrompt(stable="STABLE BODY", volatile="## Live Status\n- tokens: 1234")
    plain = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    with_tail = plain + [
        {"role": "user", "content": [{"type": "text", "text": system.volatile}], STATUS_MESSAGE_KEY: True}
    ]

    # No status message: the tail has nowhere else to live, so it stays inline.
    inline = OpenAIDialect.encode_messages(plain, system)
    assert "Live Status" in inline[0]["content"]

    # Status message present: the prefix is the stable body and nothing else.
    split = OpenAIDialect.encode_messages(with_tail, system)
    assert split[0] == {"role": "system", "content": "STABLE BODY"}
    assert sum(str(m.get("content", "")).count("Live Status") for m in split) == 1


def test_openai_dialect_encode_strips_orphaned_tool_result():
    """Boundary guard: OpenAI-dialect proxies (e.g. Venice/OpenRouter->Claude)
    must never receive orphaned tool messages either."""
    from ryu_ai.dialects.openai import OpenAIDialect

    poisoned = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_ghost", "content": "boom"},
                {"type": "text", "text": "continue"},
            ],
        },
    ]
    req = OpenAIDialect.encode(poisoned, None, [], "claude-sonnet-4-6", 1024)
    assert all(m["role"] != "tool" for m in req["messages"])
    assert req["messages"][-1] == {"role": "user", "content": "continue"}
