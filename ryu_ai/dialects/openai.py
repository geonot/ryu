"""OpenAI chat-completions codec.

Serves openai, google, openrouter and venice. All four speak the same wire
format; they differ only in ``base_url``, credential env var and optional
features (a model catalogue, routing preferences, traits). Those differences
live in :mod:`ryu_ai.profiles`, not here.

Nothing in this module performs I/O. It is pure encode/decode, so every rule
below is testable without a network or an API key.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..ir import (
    SystemPrompt,
    drop_empty_text_blocks,
    is_status_message,
    sanitize_tool_pairs,
    strip_internal_keys,
)

log = logging.getLogger("ryu")

#: finish_reason -> ryu stop reason.
STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}

_EPHEMERAL = {"type": "ephemeral"}


def _mark(msg: dict[str, Any]) -> bool:
    """Put an ephemeral breakpoint on *msg* in place; False if it cannot carry one."""
    content = msg.get("content")
    if msg.get("tool_calls") or not content:
        return False
    if isinstance(content, str):
        msg["content"] = [{"type": "text", "text": content, "cache_control": _EPHEMERAL}]
        return True
    if isinstance(content, list) and isinstance(content[-1], dict) and content[-1].get("type") == "text":
        msg["content"] = [*content[:-1], {**content[-1], "cache_control": _EPHEMERAL}]
        return True
    return False


def with_cache_markers(out: list[dict[str, Any]], tail_in_stream: bool) -> list[dict[str, Any]]:
    """Explicit breakpoints for gateways that forward ``cache_control`` upstream.

    Measured on Venice (claude-opus-5-5, 2026-11-29): with the per-turn status
    message last and a ``tool`` message before it, the gateway's automatic
    caching stopped at tools+system on every request -- cache_read sat at
    12,579 tokens for a whole 74-call session while input grew to 99k. Marking
    the system message and the last two real messages before the status tail
    makes the cached prefix grow with the conversation (cache_read 8.5k ->
    11k -> 13.5k in the same repro). Two message marks, not one, because the
    newest tool result is rewritten to a stub after it is read; the one before
    it is final. System + 2 stays inside Anthropic's 4-breakpoint limit.
    """
    if not out:
        return out
    if out[0].get("role") == "system":
        _mark(out[0])
    end = len(out) - (1 if tail_in_stream else 0)
    marks = 0
    for i in range(end - 1, 0, -1):
        if marks >= 2:
            break
        if _mark(out[i]):
            marks += 1
    return out


class OpenAIDialect:
    """Encodes ryu's internal message list to a chat-completions payload."""

    name = "openai"
    supports_tools = True
    #: OpenAI-family endpoints cache a stable prefix automatically; there is no
    #: marker to place and no 1,024-token minimum to clear.
    supports_explicit_cache = False

    # -- encode ----------------------------------------------------------

    @staticmethod
    def encode_messages(
        messages: list[dict[str, Any]], system: Any = None, cache_markers: bool = False
    ) -> list[dict[str, Any]]:
        """Internal messages -> ``messages`` array for the request.

        Sanitizes first: empty text blocks collapse to useless empty strings
        on OpenAI-shaped paths (and are rejected outright by Anthropic).

        The volatile tail is deliberately kept OUT of the ``system`` message
        when the caller has already injected it as a status message (see
        ``Ryu.messages_with_status``). OpenAI-family endpoints cache by
        automatic prefix matching with no marker to place, so the prefix is
        whatever comes first: ``system``, then the messages. A tail that
        changes every turn sitting inside ``system`` ends the match there and
        rebills every message behind it at full price -- the same defect the
        Anthropic dialect was fixed for, and on this family it is worse
        because there is no breakpoint to move. Folding it in also showed the
        model the same live-status block twice.
        """
        tail_in_stream = bool(messages) and is_status_message(messages[-1])
        messages = drop_empty_text_blocks(strip_internal_keys(messages))
        prompt = SystemPrompt.coerce(system)
        out: list[dict[str, Any]] = []
        text = prompt.stable if tail_in_stream else prompt.to_text()
        if text:
            out.append({"role": "system", "content": text})
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])
            if role == "user":
                if isinstance(content, str):
                    out.append({"role": "user", "content": content})
                    continue
                text_parts: list[str] = []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "tool_result":
                        out.append(
                            {
                                "role": "tool",
                                "tool_call_id": block.get("tool_use_id", ""),
                                "content": block.get("content", ""),
                            }
                        )
                if text_parts:
                    out.append({"role": "user", "content": "\n".join(text_parts)})
            elif role == "assistant":
                if isinstance(content, str):
                    out.append({"role": "assistant", "content": content})
                    continue
                text_parts_a: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts_a.append(block.get("text", ""))
                    elif btype == "tool_use":
                        tool_calls.append(
                            {
                                "id": block.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": block.get("name", ""),
                                    "arguments": json.dumps(block.get("input", {})),
                                },
                            }
                        )
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts_a) if text_parts_a else "",
                }
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                out.append(oai_msg)
        if cache_markers:
            with_cache_markers(out, tail_in_stream)
        return out

    @staticmethod
    def encode_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            }
            for t in tools
        ]

    @classmethod
    def encode(
        cls,
        messages: list[dict[str, Any]],
        system: Any,
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int,
        reasoning_effort: str = "",
        wants_tools: bool = True,
        routing: dict[str, Any] | None = None,
        cache_markers: bool = False,
    ) -> dict[str, Any]:
        """Full request payload for one attempt.

        ``routing`` becomes ``extra_body={"provider": {...}}`` -- OpenRouter's
        per-request upstream preference object. It travels in ``extra_body``
        because the OpenAI SDK types its own ``create()`` signature and drops
        unknown top-level keys; anything not in ``extra_body`` never reaches
        the wire.

        The keys are validated in :mod:`ryu_ai.profiles`, not here: this
        module stays a pure codec, and a malformed routing block should fail
        before a request is attempted, not on the first one.
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": cls.encode_messages(
                sanitize_tool_pairs(drop_empty_text_blocks(messages)), system, cache_markers=cache_markers
            ),
            "max_tokens": max_tokens,
        }
        if tools and wants_tools:
            kwargs["tools"] = cls.encode_tools(tools)
        effort = (reasoning_effort or "").strip().lower()
        if effort and effort != "off":
            kwargs["reasoning_effort"] = effort
        if routing:
            kwargs["extra_body"] = {"provider": dict(routing)}
        return kwargs

    # -- decode ----------------------------------------------------------

    @staticmethod
    def decode(resp: Any) -> dict[str, Any]:
        """SDK response object -> ryu response dict.

        OpenRouter signals upstream failures IN-BAND: HTTP 200 with
        ``choices=None`` and the real error tucked into
        ``model_extra["error"]``. Indexing ``choices[0]`` then raises
        ``'NoneType' object is not subscriptable``, surfacing to callers as an
        opaque ryu crash rather than "the provider 504'd".

        That mattered: in bench run hype1, qwen/qwen3.8-27b scored 0/7 with
        this exact traceback. The 0% was a PROVIDER OUTAGE misreported as model
        incapability. Raise a clear, classifiable error instead.
        """
        choices = getattr(resp, "choices", None)
        if not choices:
            extra = getattr(resp, "model_extra", None) or {}
            err = extra.get("error") or {}
            if not isinstance(err, dict):
                err = {"message": str(err)}
            code = err.get("code", "")
            msg = err.get("message") or "no choices returned"
            raise RuntimeError(f"provider error{f' {code}' if code else ''}: {msg}")
        choice = choices[0]
        message = choice.message
        if choice.finish_reason == "error":
            raise RuntimeError(message.content or "API returned error response (finish_reason=error)")
        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"type": "text", "text": message.content})
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = tc.function.arguments
                    input_data = json.loads(args) if args else {}
                except (json.JSONDecodeError, AttributeError, TypeError):
                    input_data = {}
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.function.name,
                        "input": input_data,
                    }
                )
        result: dict[str, Any] = {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": STOP_MAP.get(choice.finish_reason, "end_turn"),
        }
        usage = getattr(resp, "usage", None)
        if usage:
            input_tokens = getattr(usage, "prompt_tokens", 0) or 0
            output_tokens = getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0
            extra = getattr(usage, "model_extra", None) or {}
            written = (
                getattr(details, "cache_write_tokens", 0)
                or getattr(details, "cache_creation_input_tokens", 0)
                or extra.get("cache_creation_input_tokens", 0)
                or 0
            )
            if input_tokens or output_tokens:
                result["usage"] = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_tokens": cached,
                }
                if written:
                    result["usage"]["cache_write_tokens"] = int(written)
            # Cost lives on `usage.cost`, NOT on a `x_openrouter` attribute.
            #
            # Until v308 this read `resp.x_openrouter.generation_price`, which
            # the OpenAI SDK does not expose at all: hasattr(resp,
            # "x_openrouter") is False on every response, so the branch never
            # once executed and EVERY OpenRouter call was traced as cost=0.
            # That silently zeroed session cost, /cost, and the bench's
            # cost-per-solved-instance metric. Verified live: usage.cost ==
            # 1.07e-06 on a 10-token call.
            cost = getattr(usage, "cost", None)
            if cost is not None:
                result["cost"] = {"total_cost": float(cost)}
        # Which upstream actually served the request. Discarded until v330,
        # which made a routing policy impossible to debug after the fact.
        serving = getattr(resp, "provider", None) or getattr(resp, "system_fingerprint", None)
        if serving:
            result["serving_provider"] = str(serving)
        return result
