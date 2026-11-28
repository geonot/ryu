"""Anthropic Messages API codec.

Serves the single ``anthropic`` backend in both credential modes (metered API
key and Claude Pro/Max subscription OAuth). Credentials are *not* this
module's concern: it shapes the request and reads the reply.

The one substantive difference from the OpenAI dialect is where the system
prompt goes. Anthropic takes a top-level ``system`` parameter as structured
blocks, which is what makes an explicit cache breakpoint expressible. The
stable/volatile split is therefore honoured here and only here -- see
:class:`ryu_ai.ir.SystemPrompt`.
"""

from __future__ import annotations

import logging
from typing import Any

from ..ir import (
    STATUS_MESSAGE_KEY,
    SystemPrompt,
    drop_empty_text_blocks,
    is_status_message,
    sanitize_tool_pairs,
    strip_internal_keys,
)

log = logging.getLogger("ryu")

#: Anthropic stop_reason -> ryu stop reason. ``stop_sequence`` ends a turn.
#:
#: Every value the API can return must appear here. This used to map only
#: four, with an ``end_turn`` default -- so ``refusal``, ``pause_turn`` and
#: ``model_context_window_exceeded`` all arrived at the agent loop as a clean
#: finish. A truncated reply and a declined request were then
#: indistinguishable from successful work, at exit code 0.
STOP_MAP = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "end_turn",
    "refusal": "refusal",
    "pause_turn": "pause_turn",
    "model_context_window_exceeded": "context_exceeded",
}


_CACHEABLE_BLOCKS = ("text", "tool_result", "tool_use", "image")


def _mark_last_block(out: list[dict[str, Any]], idx: int) -> None:
    """Copy-on-write: put an ephemeral breakpoint on the last block of ``out[idx]``."""
    msg = dict(out[idx])
    msg.pop(STATUS_MESSAGE_KEY, None)
    content = msg.get("content")
    if isinstance(content, list) and content:
        tail = content[-1]
        if isinstance(tail, dict) and tail.get("type") in _CACHEABLE_BLOCKS:
            msg["content"] = [*content[:-1], {**tail, "cache_control": {"type": "ephemeral"}}]
            out[idx] = msg
    elif isinstance(content, str) and content:
        msg["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
        out[idx] = msg


class AnthropicDialect:
    """Encodes ryu's internal message list to a Messages API payload."""

    name = "anthropic"
    supports_tools = True
    #: Honours an explicit breakpoint, and ignores one below the prefix
    #: minimum -- which is why the marker goes on the stable block, whose
    #: prefix only clears 1,024 tokens once ``tools`` is included.
    supports_explicit_cache = True

    # -- cache marker placement -----------------------------------------

    @staticmethod
    def with_tools_cache_breakpoint(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mark the final tool so the whole schema block caches as one prefix.

        The schema block is large and fully static -- the single biggest
        cacheable asset in the request.
        """
        if not tools:
            return tools
        out = [dict(t) for t in tools]
        out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}
        return out

    @staticmethod
    def with_message_cache_breakpoint(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Place a single *moving* breakpoint at the tail of the last message.

        Anthropic caches the longest matching prefix up to and including a
        marked block. Marking the last content block of the last real message
        means the next request finds the entire prior conversation cached and
        only the freshly-appended turn is processed at full price -- the single
        highest-leverage cost change for a long agent loop.

        The status tail is skipped when locating the tail: it changes every
        turn, so marking it would move the breakpoint past the stable prefix.

        A second breakpoint goes on the message just before the tail. Cache
        entries are only written AT breakpoints, and the tail is not final: the
        harness swaps a large tool result for an excerpt stub once the model has
        read it (``ToolExecutor.apply_stubs``). With one marker, the entry
        written at the tail never matched again, so every request after a
        stubbed round fell back to whatever older entry still matched -- often
        just tools+system. The message before the tail is already final when
        sent, so its entry is what the next request reads. Breakpoint budget:
        tools, system, and these two = Anthropic's maximum of 4.
        """
        if not messages:
            return messages
        out = list(messages)
        idx = len(out) - 1
        if len(out) >= 2 and is_status_message(out[-1]):
            idx -= 1
        _mark_last_block(out, idx)
        if idx >= 1:
            _mark_last_block(out, idx - 1)
        return out

    # -- encode ----------------------------------------------------------

    @classmethod
    def encode(
        cls,
        messages: list[dict[str, Any]],
        system: Any,
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int,
        cache_on: bool = True,
        system_prefix: str = "",
        thinking_budget: int = 0,
    ) -> dict[str, Any]:
        """Full request payload for one attempt.

        ``system_prefix`` exists for the subscription credential, whose API
        rejects calls that do not identify the caller as Claude Code. It is
        prepended as an uncached block: the breakpoint on the stable block
        already covers it, keeping us inside the four-breakpoint budget
        (identity+system / tools / message tail).
        """
        prompt = SystemPrompt.coerce(system)
        blocks: list[dict[str, Any]] = []
        if system_prefix:
            blocks.append({"type": "text", "text": system_prefix})
        if prompt.stable:
            if cache_on:
                blocks.extend(prompt.to_anthropic_blocks())
            else:
                blocks.append({"type": "text", "text": prompt.stable})

        cleaned = sanitize_tool_pairs(drop_empty_text_blocks(messages))
        body = strip_internal_keys(cls.with_message_cache_breakpoint(cleaned) if cache_on else cleaned)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": body,
            "max_tokens": max_tokens,
        }
        if blocks:
            kwargs["system"] = blocks
        if tools:
            kwargs["tools"] = cls.with_tools_cache_breakpoint(tools) if cache_on else tools
        if thinking_budget > 0:
            # Extended thinking. The caller has already clamped this below
            # max_tokens and above the 1,024 floor -- the API rejects either
            # violation outright, so the guard belongs where both numbers are
            # known (AnthropicBackend._build_request), not here.
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        return kwargs

    # -- decode ----------------------------------------------------------

    @staticmethod
    def decode(resp: Any, model: str) -> dict[str, Any]:
        """Native SDK response object -> ryu response dict (no pricing here).

        Cost is computed by the caller, which knows whether the credential is
        metered or subscription-billed -- the wire format cannot tell you.
        """
        content: list[dict[str, Any]] = []
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                content.append({"type": "text", "text": block.text})
            elif btype == "thinking":
                # MUST be preserved, not just rendered. With extended thinking
                # enabled, Anthropic rejects the next request unless the
                # assistant turn replays its thinking blocks verbatim -- the
                # signature is what proves they were the model's own. Dropping
                # them here is why ``/think`` could never have worked on this
                # backend even once the request side was wired.
                content.append(
                    {
                        "type": "thinking",
                        "thinking": getattr(block, "thinking", ""),
                        "signature": getattr(block, "signature", ""),
                    }
                )
            elif btype == "redacted_thinking":
                content.append({"type": "redacted_thinking", "data": getattr(block, "data", "")})
            elif btype == "tool_use":
                content.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )
        raw_stop = resp.stop_reason or ""
        if raw_stop and raw_stop not in STOP_MAP:
            # Unknown-but-present: surface it rather than claiming the model
            # finished. A new API value must not silently become success.
            log.warning("anthropic: unmapped stop_reason %r, reporting as api_error", raw_stop)
            stop = "api_error"
        else:
            stop = STOP_MAP.get(raw_stop, "end_turn")
        result: dict[str, Any] = {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop,
        }
        if raw_stop and raw_stop != stop:
            # Keep the provider's word available to the tracer / debugging.
            result["provider_stop_reason"] = raw_stop
        usage = getattr(resp, "usage", None)
        if usage:
            result["usage"] = {
                "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            }
            result["_cache"] = {
                "read": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            }
        return result
