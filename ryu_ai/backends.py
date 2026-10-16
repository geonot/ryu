"""Backend ABC and concrete implementations.

OpenRouter and Google speak OpenAI chat format; Bedrock speaks the Converse
API; ``anthropic-aws`` (API key) and ``claude-code`` (Pro/Max subscription
OAuth) share :class:`_AnthropicNativeBackend` and speak Anthropic's native
Messages API.
"""

from __future__ import annotations

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import (
    ANTHROPIC_AWS_PRICING,
    BEDROCK_DEFAULT_GEO,
    BEDROCK_DEFAULT_PROVIDER,
    BEDROCK_DEFAULT_REGION,
    BEDROCK_GEOGRAPHIES,
    BEDROCK_PRICING,
    BEDROCK_REGIONS,
    MODEL_ALIASES,
    Config,
)
from .models import get_openrouter_registry

log = logging.getLogger("ryu")

STATUS_MESSAGE_KEY = "_ryu_status"


def _is_status_message(msg: dict[str, Any]) -> bool:
    """True for the ephemeral status tail (see ``STATUS_MESSAGE_KEY``)."""
    return bool(isinstance(msg, dict) and msg.get(STATUS_MESSAGE_KEY))


def strip_internal_keys(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop ryu-internal bookkeeping keys before a message list goes on the wire.

    Providers reject unknown top-level message keys, so this must run on every
    send path. Copies only the messages that actually carry one.
    """
    if not any(isinstance(m, dict) and STATUS_MESSAGE_KEY in m for m in messages):
        return messages
    return [{k: v for k, v in m.items() if k != STATUS_MESSAGE_KEY} if isinstance(m, dict) else m for m in messages]


def drop_empty_text_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove empty/whitespace-only text blocks before a send.

    The Anthropic API rejects the whole request with

        400 invalid_request_error: messages: text content blocks must be non-empty

    if ANY message carries a ``{"type": "text", "text": ""}`` block. Ryu used to
    mint exactly that block as a placeholder in several paths (core.py's
    end_turn/tool-cap fixups, and every backend's "no content" fallback), so a
    single such turn poisons the conversation PERMANENTLY: the empty block is
    saved into session history and every subsequent send replays it, meaning the
    session 400s forever and cannot be resumed. That is why this is a boundary
    sanitizer rather than only a fix at the mint sites -- it also repairs
    already-poisoned history loaded from disk.

    Safety: a message is dropped only when it becomes empty, which can happen
    only if it held nothing but empty text blocks. Messages carrying tool_use or
    tool_result blocks are therefore never dropped, so pairing stays intact.
    """

    def _is_empty_text(b: Any) -> bool:
        return isinstance(b, dict) and b.get("type") == "text" and not str(b.get("text") or "").strip()

    def _needs_work(m: Any) -> bool:
        if not isinstance(m, dict):
            return False
        c = m.get("content")
        if isinstance(c, list):
            return any(_is_empty_text(b) for b in c)
        return isinstance(c, str) and not c.strip()

    if not any(_needs_work(m) for m in messages):
        return messages

    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        content = m.get("content")
        if isinstance(content, str):
            if content.strip():
                out.append(m)
            continue
        if not isinstance(content, list):
            out.append(m)
            continue
        kept = [b for b in content if not _is_empty_text(b)]
        if not kept:
            continue
        out.append({**m, "content": kept} if len(kept) != len(content) else m)
    return out


class Backend(ABC):
    """Abstract backend that speaks Anthropic message format internally."""

    @abstractmethod
    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Send a message and return a response dict.

        Args:
            messages: Conversation messages in Anthropic format.
            system: Optional system prompt string.
            tools_override: If provided, use this list of tools instead of
                ``config.tools``.  Pass an empty list ``[]`` to disable tool
                use entirely (e.g. for plain text generation calls).
        """
        ...

    def stream_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Send a message, invoking ``on_token`` with incremental text.

        The return value is the same complete response dict that
        :meth:`send_message` produces, so callers get tool_use blocks, stop
        reason and usage exactly as before -- ``on_token`` is purely additive
        for progressive rendering.

        The default implementation is deliberately non-streaming: it calls
        :meth:`send_message` and emits the full text in a single ``on_token``
        callback. That keeps every non-streaming backend working unchanged
        while callers can uniformly use this method.
        """
        resp = self.send_message(messages, system, tools_override)
        if on_token is not None:
            text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
            if text:
                on_token(text)
        return resp

    def supports_streaming(self) -> bool:
        """Whether this backend streams incrementally (vs. one final callback).

        Lets the UI decide whether to show a progressive cursor without
        having to special-case backend names.
        """
        return False

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        """Cheap character-based token *estimate* (no network call).

        This is a deliberate approximation: ``len(json.dumps(...)) / 4``
        is the classic ~4-chars-per-token rule, scaled by a 1.18 safety
        factor.  The buffer is intentionally generous because the estimate
        under-counts for non-ASCII text and JSON-heavy tool payloads (many
        structural punctuation chars tokenize densely).  It is used for
        relative eviction ordering and as a fallback when an accurate
        backend counter (:meth:`count_tokens`) is unavailable.
        """
        text = json.dumps(messages)
        return int(len(text) / 4 * 1.18)

    def count_tokens(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> int | None:
        """Return an *accurate* token count, or ``None`` if unsupported.

        Backends that can call a provider-side token-counting API override
        this.  The base implementation returns ``None`` to signal that
        callers should fall back to :meth:`count_tokens_estimate`.
        """
        return None

    _tiktoken_encoder: Any = None
    _tiktoken_failed: bool = False

    @classmethod
    def _get_tiktoken_encoder(cls) -> Any:
        """Lazily load and cache the ``cl100k_base`` encoder.

        Returns ``None`` when tiktoken is not installed (it is an optional
        extra: ``pip install ryu-ai[tokenizers]``), so callers fall back to
        the character heuristic. The failure is cached too -- without that
        flag a missing package costs an ImportError on every single call.
        """
        if Backend._tiktoken_encoder is not None:
            return Backend._tiktoken_encoder
        if Backend._tiktoken_failed:
            return None
        try:
            import tiktoken

            Backend._tiktoken_encoder = tiktoken.get_encoding("cl100k_base")
            return Backend._tiktoken_encoder
        except Exception as e:
            log.debug("tiktoken unavailable, using char heuristic: %s", e)
            Backend._tiktoken_failed = True
            return None

    def count_tokens_local(self, messages: list[dict[str, Any]]) -> int:
        """Token count via tiktoken when available, else the char heuristic.

        Accuracy note: ``cl100k_base`` is GPT-4's tokenizer. OpenRouter
        proxies Llama/Qwen/DeepSeek and Google serves Gemini (SentencePiece),
        so this stays an *approximation* -- just a far better calibrated one
        than 4-chars-per-token. Measured against the heuristic it corrects
        roughly +16% over-counting on JSON/schema payloads and, more
        importantly, ~18% under-counting on source code and ~47% on CJK text.
        Under-counting is the dangerous direction: it causes real context
        overflow rather than merely premature eviction.
        """
        enc = self._get_tiktoken_encoder()
        if enc is None:
            return Backend.count_tokens_estimate(self, messages)
        try:
            return len(enc.encode(json.dumps(messages)))
        except Exception as e:
            log.debug("tiktoken encode failed, using char heuristic: %s", e)
            return Backend.count_tokens_estimate(self, messages)

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @staticmethod
    def _system_to_text(system: Any) -> str | None:
        """Flatten a system prompt to plain text.

        ``system`` may be a plain string, ``None``, or a list of Anthropic
        content blocks (``{"type": "text", "text": ...}``) carrying optional
        ``cache_control`` markers. Backends that cannot use structured system
        prompts (OpenRouter/Google/Bedrock) call this to recover the flat text;
        the cache markers are simply dropped (no-op for those providers).
        """
        if system is None or isinstance(system, str):
            return system
        if isinstance(system, list):
            parts = [b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text"]
            joined = "\n\n".join(p for p in parts if p)
            return joined or None
        return str(system)

    @staticmethod
    def _split_system(system: Any) -> tuple[str, str]:
        """Split a system prompt into ``(stable, volatile)`` text.

        Structured input is a list of content blocks; the block carrying a
        ``cache_control`` marker (and everything before it) is the stable
        prefix, the rest is volatile. A plain string is treated as entirely
        stable. Returns empty strings for missing parts.
        """
        if system is None:
            return "", ""
        if isinstance(system, str):
            return system, ""
        if isinstance(system, list):
            stable: list[str] = []
            volatile: list[str] = []
            seen_breakpoint = False
            for b in system:
                if not isinstance(b, dict) or b.get("type") != "text":
                    continue
                text = b.get("text", "")
                if not seen_breakpoint:
                    stable.append(text)
                    if b.get("cache_control"):
                        seen_breakpoint = True
                else:
                    volatile.append(text)
            if not seen_breakpoint and len(stable) > 1:
                volatile = stable[1:]
                stable = stable[:1]
            return "\n\n".join(stable), "\n\n".join(volatile)
        return str(system), ""

    def _cache_enabled(self) -> bool:
        """Whether prompt caching breakpoints should be emitted.

        Controlled by ``config.prompt_cache`` (default on). Lets a user disable
        cache markers entirely for providers/models that reject them.
        """
        return bool(getattr(self.config, "prompt_cache", True))


def _openai_format_messages(messages: list[dict[str, Any]], system: Any = None) -> list[dict[str, Any]]:
    # Sanitize first: empty text blocks are rejected outright by Anthropic and
    # collapse to useless empty strings on the OpenAI-shaped paths.
    messages = drop_empty_text_blocks(messages)
    system = Backend._system_to_text(system)
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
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
    return out


def _openai_format_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _openai_format_response(resp: Any) -> dict[str, Any]:
    # OpenRouter signals upstream failures IN-BAND: HTTP 200 with choices=None
    # and the real error tucked into model_extra["error"]. Indexing choices[0]
    # then raises "'NoneType' object is not subscriptable", which surfaces to
    # callers as an opaque Ryu crash rather than "the provider 504'd".
    #
    # That mattered: in bench run hype1, qwen/qwen3.8-27b scored 0/7 with this
    # exact traceback. The 0% was a PROVIDER OUTAGE misreported as model
    # incapability. Raise a clear, classifiable error instead.
    choices = getattr(resp, "choices", None)
    if not choices:
        extra = getattr(resp, "model_extra", None) or {}
        err = extra.get("error") or {}
        if not isinstance(err, dict):
            err = {"message": str(err)}
        code = err.get("code", "")
        msg = err.get("message") or "no choices returned"
        raise Exception(f"provider error{f' {code}' if code else ''}: {msg}")
    choice = choices[0]
    message = choice.message
    if choice.finish_reason == "error":
        raise Exception(message.content or "API returned error response (finish_reason=error)")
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
    _STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
    stop_reason = _STOP_MAP.get(choice.finish_reason, "end_turn")
    result: dict[str, Any] = {
        "content": content if content else [{"type": "text", "text": ""}],
        "stop_reason": stop_reason,
    }
    usage = getattr(resp, "usage", None)
    if usage:
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        if input_tokens or output_tokens:
            result["usage"] = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cached,
            }
        # Cost lives on `usage.cost`, NOT on a `x_openrouter` attribute.
        #
        # Until v308 this read `resp.x_openrouter.generation_price`, which the
        # OpenAI SDK does not expose at all: hasattr(resp, "x_openrouter") is
        # False on every response, so the branch never once executed and EVERY
        # OpenRouter call was traced as cost=0. That silently zeroed session
        # cost, /cost, and the bench's cost-per-solved-instance metric.
        # Verified live: usage.cost == 1.07e-06 on a 10-token call.
        cost = getattr(usage, "cost", None)
        if cost is not None:
            result["cost"] = {"total_cost": float(cost)}
    return result


class OpenRouterBackend(Backend):
    """Talks to OpenRouter via the OpenAI Python SDK, converting between
    Anthropic message format (used internally by Ryu) and OpenAI chat format."""

    MAX_RETRIES = 3
    RETRY_BACKOFF = [2, 5, 15]

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        """Use tiktoken when installed; else the inherited char heuristic.

        OpenRouter exposes no token-counting endpoint, so :meth:`count_tokens`
        stays ``None`` and every caller lands here -- including the per-turn
        eviction scoring in ``ContextManager.index_turns``. Overriding the
        *estimate* (rather than ``count_tokens``) is deliberate: it upgrades
        all call sites at once instead of only the cached whole-conversation
        path.
        """
        return self.count_tokens_local(messages)

    def __init__(self, config: Config):
        self.config = config
        try:
            import openai as _openai

            self._openai = _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the OpenRouter backend.\nInstall it with: pip install openai"
            ) from None
        api_key = config.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OpenRouter API key not configured.\n"
                "Set 'openrouter_api_key' in ~/.ryu/config.yml or export OPENROUTER_API_KEY."
            )
        self.client = _openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=httpx.Timeout(
                connect=config.api_connect_timeout,
                read=config.api_read_timeout,
                write=config.api_write_timeout,
                pool=30.0,
            ),
        )
        self.registry = get_openrouter_registry()
        self.registry.load()
        if self.registry.aliases:
            MODEL_ALIASES["openrouter"] = dict(self.registry.aliases)

    @property
    def backend_name(self) -> str:
        return "openrouter"

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        oai_messages = _openai_format_messages(messages, system)
        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        oai_tools = _openai_format_tools(tools_cfg)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": oai_messages,
            "max_tokens": self.config.max_tokens,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools
        last_err: Exception | None = None
        for attempt in range(self.MAX_RETRIES):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return _openai_format_response(resp)
            except self._openai.RateLimitError as e:
                last_err = e
                sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "OpenRouter 429 rate limited, retrying in %ds (attempt %d/%d)",
                    sleep_time,
                    attempt + 1,
                    self.MAX_RETRIES,
                )
                time.sleep(sleep_time)
            except self._openai.APIStatusError as e:
                if e.status_code in (502, 503):
                    last_err = e
                    sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                    log.warning(
                        "OpenRouter %d, retrying in %ds (attempt %d/%d)",
                        e.status_code,
                        sleep_time,
                        attempt + 1,
                        self.MAX_RETRIES,
                    )
                    time.sleep(sleep_time)
                else:
                    raise
            except (self._openai.APIConnectionError, self._openai.APITimeoutError) as e:
                last_err = e
                sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "OpenRouter connection error, retrying in %ds (attempt %d/%d)",
                    sleep_time,
                    attempt + 1,
                    self.MAX_RETRIES,
                )
                time.sleep(sleep_time)
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"OpenRouter request failed after {self.MAX_RETRIES} retries")

    @staticmethod
    def _to_openai_messages(messages: list[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
        return _openai_format_messages(messages, system)

    @staticmethod
    def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _openai_format_tools(tools)

    @staticmethod
    def _to_anthropic_response(resp: Any) -> dict[str, Any]:
        return _openai_format_response(resp)


class GoogleBackend(Backend):
    """Talks to Google Gemini API via the OpenAI SDK compatibility layer.

    Google provides an OpenAI-compatible endpoint at https://generativelanguage.googleapis.com/v1beta/
    which accepts OpenAI-style requests for Gemini models.

    Handles 429 rate limit errors by rotating through available API keys."""

    MAX_429_RETRIES_PER_KEY = 3
    RETRY_429_SLEEP = 5

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        """Use tiktoken when installed; else the inherited char heuristic.

        Gemini actually uses SentencePiece, not cl100k_base, so this is still
        an approximation -- but a much better calibrated one than 4-chars-per-
        token, especially for the non-ASCII text where the heuristic
        under-counts by ~47%.
        """
        return self.count_tokens_local(messages)

    def __init__(self, config: Config):
        self.config = config
        self._api_keys: list[str] = []
        self._current_key_index: int = 0
        self._load_api_keys()
        if not self._api_keys:
            raise ValueError(
                "Google API key(s) not configured.\n"
                "Set 'google_api_key' or 'google_api_keys' in ~/.ryu/config.yml, or export GOOGLE_API_KEY.\n"
                "For key rotation, configure 'google_api_keys' as a list."
            )
        self._init_client()

    def _load_api_keys(self) -> None:
        keys = list(self.config.google_api_keys or [])
        single_key = self.config.google_api_key or os.environ.get("GOOGLE_API_KEY", "")
        if single_key and single_key not in keys:
            keys.append(single_key)
        gemini_keys_file = Path.home() / ".gemini" / "valid.keys"
        if gemini_keys_file.exists():
            try:
                content = gemini_keys_file.read_text().strip()
                for line in content.splitlines():
                    line = line.strip()
                    if line and line not in keys:
                        keys.append(line)
            except Exception as e:
                log.warning("Failed to load keys from %s: %s", gemini_keys_file, e)
        self._api_keys = [k for k in keys if k]

    def _init_client(self) -> None:
        try:
            import openai as _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the Google backend.\nInstall it with: pip install openai"
            ) from None
        api_key = self._api_keys[self._current_key_index]
        self.client = _openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=httpx.Timeout(
                connect=self.config.api_connect_timeout,
                read=self.config.api_read_timeout,
                write=self.config.api_write_timeout,
                pool=30.0,
            ),
        )

    def _rotate_key(self) -> str:
        if len(self._api_keys) <= 1:
            raise Exception(
                "429 rate limit hit but only one API key available.\n"
                "Add more keys to google_api_keys list in ~/.ryu/config.yml, or add keys to ~/.gemini/valid.keys"
            )
        self._current_key_index = (self._current_key_index + 1) % len(self._api_keys)
        self._init_client()
        return f"key ending in ...{self._api_keys[self._current_key_index][-4:]}"

    @property
    def backend_name(self) -> str:
        return "google"

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        retries_429 = 0
        max_429_total = len(self._api_keys) * self.MAX_429_RETRIES_PER_KEY

        while True:
            try:
                return self._send_message_impl(messages, system, tools_override)
            except Exception as e:
                error_str = str(e).lower()
                is_429 = (
                    getattr(e, "status_code", None) == 429
                    or "429" in error_str
                    or "rate limit" in error_str
                    or "resource exhausted" in error_str
                )
                if not is_429:
                    raise

                retries_429 += 1
                if retries_429 >= max_429_total:
                    raise Exception(
                        f"Google API 429 rate limit after {retries_429} retries across {len(self._api_keys)} keys: {e}"
                    ) from e

                old_key_suffix = self._api_keys[self._current_key_index][-4:]
                try:
                    new_key = self._rotate_key()
                    log.warning(
                        "Google API 429 (key ...%s), rotating to %s, retry %d/%d",
                        old_key_suffix,
                        new_key,
                        retries_429,
                        max_429_total,
                    )
                except Exception as rotation_error:
                    raise Exception(f"Google API 429 rate limit: {e}. Failed to rotate key: {rotation_error}") from e

                time.sleep(self.RETRY_429_SLEEP)

    def _send_message_impl(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        gemini_messages = _openai_format_messages(messages, system)
        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        gemini_tools = _openai_format_tools(tools_cfg)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": gemini_messages,
            "max_tokens": self.config.max_tokens,
        }
        if gemini_tools:
            kwargs["tools"] = gemini_tools
        resp = self.client.chat.completions.create(**kwargs)
        return _openai_format_response(resp)

    @staticmethod
    def _to_gemini_messages(messages: list[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
        return _openai_format_messages(messages, system)

    @staticmethod
    def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _openai_format_tools(tools)

    @staticmethod
    def _to_anthropic_response(resp: Any) -> dict[str, Any]:
        return _openai_format_response(resp)


class CompatBackend(Backend):
    """Generic OpenAI-compatible backend, pointed by ``config.provider``.

    Covers Moonshot/Kimi, DeepSeek, Z.ai GLM, Groq, Cerebras, NVIDIA NIM,
    Together, xAI, Mistral, Chutes, OpenAI, and any local Ollama / LM Studio
    / vLLM server. One class instead of a dozen, because the only things that
    vary are base URL, key env var, and alias table — all declared in
    :mod:`ryu_ai.providers`.

    Rationale: the marginal value of a bespoke backend class per vendor is
    near zero while the marginal maintenance cost is not. Vendors that need
    genuinely different wire semantics (Anthropic native, Bedrock Converse)
    keep their own classes.
    """

    MAX_RETRIES = 3
    RETRY_BACKOFF = [2, 5, 15]

    def __init__(self, config: Config):
        from .providers import get_provider, resolve_model

        self.config = config
        try:
            import openai as _openai

            self._openai = _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the compat backend.\nInstall it with: pip install openai"
            ) from None

        provider_name = (config.provider or "moonshot").strip().lower()
        provider = get_provider(provider_name)
        if provider is None:
            from .providers import provider_names

            raise ValueError(f"Unknown compat provider '{provider_name}'. Available: {', '.join(provider_names())}")
        self.provider = provider

        api_key = self._find_key(provider)
        if provider.needs_key and not api_key:
            raise ValueError(
                f"No API key for provider '{provider.name}'.\n"
                f"Set ${provider.env_var}, or 'compat_api_keys: {{{provider.name}: ...}}' "
                f"in ~/.ryu/config.yml."
            )

        self.client = _openai.OpenAI(
            base_url=provider.base_url,
            api_key=api_key or "local",
            timeout=httpx.Timeout(
                connect=config.api_connect_timeout,
                read=config.api_read_timeout,
                write=config.api_write_timeout,
                pool=30.0,
            ),
        )
        self.config.model = resolve_model(provider, config.model)
        MODEL_ALIASES.setdefault("compat", {}).update(provider.aliases)

    def _find_key(self, provider) -> str:
        """Key lookup order: per-provider config map → generic field → env."""
        keys = getattr(self.config, "compat_api_keys", None) or {}
        if isinstance(keys, dict):
            for candidate in (provider.name, provider.env_var):
                val = keys.get(candidate)
                if val:
                    return str(val)
        if provider.env_var:
            env = os.environ.get(provider.env_var, "")
            if env:
                return env
        return ""

    @property
    def backend_name(self) -> str:
        return "compat"

    def build_model_id(self) -> str:
        return f"{self.provider.name}:{self.config.model}"

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        oai_messages = _openai_format_messages(messages, system)
        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        oai_tools = _openai_format_tools(tools_cfg) if self.provider.tools else []
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": oai_messages,
            "max_tokens": self.config.max_tokens,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools
        effort = (getattr(self.config, "reasoning_effort", "") or "").strip().lower()
        if effort and effort != "off":
            kwargs["reasoning_effort"] = effort

        last_err: Exception | None = None
        for attempt in range(self.MAX_RETRIES):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return _openai_format_response(resp)
            except self._openai.RateLimitError as e:
                last_err = e
                sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "%s 429 rate limited, retrying in %ds (attempt %d/%d)",
                    self.provider.name,
                    sleep_time,
                    attempt + 1,
                    self.MAX_RETRIES,
                )
                time.sleep(sleep_time)
            except self._openai.APIStatusError as e:
                if e.status_code in (500, 502, 503, 529):
                    last_err = e
                    sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                    log.warning(
                        "%s %d, retrying in %ds (attempt %d/%d)",
                        self.provider.name,
                        e.status_code,
                        sleep_time,
                        attempt + 1,
                        self.MAX_RETRIES,
                    )
                    time.sleep(sleep_time)
                else:
                    raise
            except (self._openai.APIConnectionError, self._openai.APITimeoutError) as e:
                last_err = e
                sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "%s connection error, retrying in %ds (attempt %d/%d)",
                    self.provider.name,
                    sleep_time,
                    attempt + 1,
                    self.MAX_RETRIES,
                )
                time.sleep(sleep_time)
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"{self.provider.name} request failed after {self.MAX_RETRIES} retries")


class BedrockBackend(Backend):
    """Talks to AWS Bedrock via the boto3 SDK using the Converse API.

    Model identifier format: {geo.}{provider}.{model}
    - geo: none (no prefix), us (us.), global (global.)
    - provider: anthropic, meta, qwen, etc.
    - model: claude-sonnet-4-6-v1, etc.

    On quota/throttle errors, cycles through all geographies for the current
    region, then advances to the next region and cycles geos again.
    """

    MAX_THROTTLE_ROTATIONS = 12
    RETRY_THROTTLE_SLEEP = 3
    MAX_CONNECTION_RETRIES = 3
    RETRY_BACKOFF = [2, 5, 10]

    def __init__(self, config: Config):
        self.config = config
        try:
            import boto3
            import botocore
        except ImportError:
            raise ImportError(
                "The 'boto3' package is required for the Bedrock backend.\nInstall it with: pip install boto3"
            ) from None

        self._boto3 = boto3
        self._botocore = botocore

        bearer_token = (
            config.bedrock_api_key
            or os.environ.get("BEDROCK_API_KEY", "")
            or os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
        )

        if bearer_token:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = bearer_token
            os.environ["AWS_ACCESS_KEY_ID"] = os.environ.get("AWS_ACCESS_KEY_ID", bearer_token)
            os.environ["AWS_SECRET_ACCESS_KEY"] = os.environ.get("AWS_SECRET_ACCESS_KEY", bearer_token)

        self._session_base: dict[str, Any] = {}
        access_key = config.aws_access_key_id or os.environ.get("AWS_ACCESS_KEY_ID", "")
        secret_key = config.aws_secret_access_key or os.environ.get("AWS_SECRET_ACCESS_KEY", "")
        session_token = config.aws_session_token or os.environ.get("AWS_SESSION_TOKEN", "")
        if access_key and secret_key:
            self._session_base["aws_access_key_id"] = access_key
            self._session_base["aws_secret_access_key"] = secret_key
        if session_token:
            self._session_base["aws_session_token"] = session_token

        if not bearer_token and "aws_access_key_id" not in self._session_base:
            if boto3.Session().get_credentials() is None:
                raise ValueError(
                    "No AWS credentials found for the bedrock backend.\n"
                    "Set 'bedrock_api_key' in ~/.ryu/config.yml (or export "
                    "BEDROCK_API_KEY / AWS_BEARER_TOKEN_BEDROCK),\n"
                    "or 'aws_access_key_id' + 'aws_secret_access_key' (or the "
                    "AWS_* env vars / ~/.aws/credentials via `aws configure`).\n"
                    "Alternatively switch backends, e.g. `backend: claude-code` "
                    "to use a Claude Pro/Max login."
                )

        self._provider: str = config.bedrock_provider or config.provider or BEDROCK_DEFAULT_PROVIDER
        self._geo: str = config.bedrock_geo or config.geo or BEDROCK_DEFAULT_GEO
        if self._geo not in BEDROCK_GEOGRAPHIES:
            self._geo = BEDROCK_DEFAULT_GEO

        self._geos: list[str] = list(BEDROCK_GEOGRAPHIES)
        self._geo_idx: int = self._geos.index(self._geo)

        primary_region = (
            config.aws_region or os.environ.get("AWS_DEFAULT_REGION", os.environ.get("AWS_REGION", ""))
        ) or BEDROCK_DEFAULT_REGION
        self._regions: list[str] = list(config.bedrock_regions) if config.bedrock_regions else list(BEDROCK_REGIONS)
        if primary_region not in self._regions:
            self._regions.insert(0, primary_region)
        self._region_idx: int = self._regions.index(primary_region) if primary_region in self._regions else 0

        self._clients: dict[str, Any] = {}

    @property
    def backend_name(self) -> str:
        return "bedrock"

    @property
    def provider(self) -> str:
        return self._provider

    @provider.setter
    def provider(self, value: str) -> None:
        self._provider = value

    @property
    def geo(self) -> str:
        return self._geos[self._geo_idx]

    @geo.setter
    def geo(self, value: str) -> None:
        if value not in self._geos:
            raise ValueError(f"Unknown geography '{value}'. Available: {', '.join(self._geos)}")
        self._geo_idx = self._geos.index(value)

    @property
    def region(self) -> str:
        return self._regions[self._region_idx]

    @region.setter
    def region(self, value: str) -> None:
        if value not in self._regions:
            self._regions.append(value)
        self._region_idx = self._regions.index(value)
        self._clients.pop(value, None)

    def _get_endpoint_url(self, region: str) -> str:
        custom = (
            self.config.bedrock_endpoint_url
            or os.environ.get("BEDROCK_ENDPOINT_URL", "")
            or os.environ.get("AWS_BEDROCK_ENDPOINT", "")
        )
        if custom:
            return custom
        return f"https://bedrock-runtime.{region}.amazonaws.com"

    def _get_client(self, region: str | None = None):
        region = region or self._regions[self._region_idx]
        if region not in self._clients:
            session = self._boto3.Session(**{**self._session_base, "region_name": region})
            endpoint_url = self._get_endpoint_url(region)
            boto_config = self._botocore.config.Config(
                connect_timeout=self.config.api_connect_timeout,
                read_timeout=self.config.api_read_timeout,
            )
            self._clients[region] = session.client(
                service_name="bedrock-runtime",
                endpoint_url=endpoint_url,
                config=boto_config,
            )
        return self._clients[region]

    def _resolve_model(self) -> str:
        model = self.config.model
        bedrock_aliases = MODEL_ALIASES.get("bedrock", {})
        return bedrock_aliases.get(model, model)

    def build_model_id(self) -> str:
        model = self._resolve_model()
        geo = self._geos[self._geo_idx]
        geo_prefix = "" if geo == "none" else geo + "."
        return f"{geo_prefix}{self._provider}.{model}"

    def _rotate_on_throttle(self) -> tuple[str, str, str]:
        self._geo_idx = (self._geo_idx + 1) % len(self._geos)
        if self._geo_idx == 0:
            self._region_idx = (self._region_idx + 1) % len(self._regions)
        return self._regions[self._region_idx], self._geos[self._geo_idx], self.build_model_id()

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        throttle_rotations = 0
        retries_conn = 0

        while True:
            try:
                return self._send_message_impl(messages, system, tools_override)
            except self._botocore.exceptions.ClientError as e:
                error_code = e.response["Error"]["Code"]
                error_msg = str(e)

                if error_code == "ThrottlingException" or "429" in error_msg or "quota" in error_msg.lower():
                    throttle_rotations += 1
                    if throttle_rotations >= self.MAX_THROTTLE_ROTATIONS:
                        raise Exception(
                            f"Bedrock throttling after {throttle_rotations} rotations across all geos/regions: {error_msg}"
                        ) from e
                    new_region, new_geo, new_model_id = self._rotate_on_throttle()
                    log.warning(
                        "Bedrock throttled (%s), rotating to region=%s geo=%s model=%s (attempt %d/%d)",
                        error_code,
                        new_region,
                        new_geo,
                        new_model_id,
                        throttle_rotations,
                        self.MAX_THROTTLE_ROTATIONS,
                    )
                    time.sleep(self.RETRY_THROTTLE_SLEEP)
                else:
                    raise
            except self._botocore.exceptions.ConnectionError as e:
                retries_conn += 1
                if retries_conn >= self.MAX_CONNECTION_RETRIES:
                    raise Exception(f"Bedrock connection failed after {retries_conn} retries: {e}") from e
                sleep_time = self.RETRY_BACKOFF[min(retries_conn - 1, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "Bedrock connection error, retry %d/%d, sleeping %ds",
                    retries_conn,
                    self.MAX_CONNECTION_RETRIES,
                    sleep_time,
                )
                time.sleep(sleep_time)

    def _send_message_impl(
        self,
        messages: list[dict[str, Any]],
        system: str | None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        region = self._regions[self._region_idx]
        client = self._get_client(region)
        model_id = self.build_model_id()

        bedrock_messages = self._to_bedrock_messages(drop_empty_text_blocks(messages))
        bedrock_messages = self._validate_bedrock_tool_pairs(bedrock_messages)
        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        bedrock_tools = self._to_bedrock_tools(tools_cfg)

        kwargs: dict[str, Any] = {
            "modelId": model_id,
            "messages": bedrock_messages,
            "inferenceConfig": {
                "maxTokens": self.config.max_tokens,
            },
        }
        system_stable, system_volatile = self._split_system(system)
        if system_stable or system_volatile:
            sys_blocks: list[dict[str, Any]] = []
            if system_stable:
                sys_blocks.append({"text": system_stable})
                if self._cache_enabled():
                    sys_blocks.append({"cachePoint": {"type": "default"}})
            if system_volatile:
                sys_blocks.append({"text": system_volatile})
            kwargs["system"] = sys_blocks
        if bedrock_tools:
            kwargs["toolConfig"] = {"tools": bedrock_tools}

        response = client.converse(**kwargs)
        return self._to_anthropic_response(response, model_id)

    def _to_bedrock_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert Anthropic-format messages to Bedrock Converse format.

        Bedrock Converse uses essentially the same format as Anthropic's API,
        which makes conversion straightforward.
        """
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])

            if role == "user":
                if isinstance(content, str):
                    out.append({"role": "user", "content": [{"text": content}]})
                else:
                    bedrock_content = []
                    for block in content:
                        btype = block.get("type")
                        if btype == "text":
                            bedrock_content.append({"text": block.get("text", "")})
                        elif btype == "tool_result":
                            bedrock_content.append(
                                {
                                    "toolResult": {
                                        "toolUseId": block.get("tool_use_id", ""),
                                        "content": [{"text": block.get("content", "")}],
                                    }
                                }
                            )
                    if bedrock_content:
                        out.append({"role": "user", "content": bedrock_content})

            elif role == "assistant":
                if isinstance(content, str):
                    out.append({"role": "assistant", "content": [{"text": content}]})
                else:
                    bedrock_content = []
                    for block in content:
                        btype = block.get("type")
                        if btype == "text":
                            text = block.get("text", "")
                            if text:
                                bedrock_content.append({"text": text})
                        elif btype == "tool_use":
                            bedrock_content.append(
                                {
                                    "toolUse": {
                                        "toolUseId": block.get("id", ""),
                                        "name": block.get("name", ""),
                                        "input": block.get("input", {}),
                                    }
                                }
                            )
                    if bedrock_content:
                        out.append({"role": "assistant", "content": bedrock_content})
        return out

    def _validate_bedrock_tool_pairs(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Last-line-of-defence: enforce tool_use ↔ tool_result pairing in Bedrock format.

        Bedrock raises ``ValidationException`` if any ``toolUse`` block in an
        assistant turn lacks a matching ``toolResult`` block (same ``toolUseId``)
        in the immediately-following user turn, or vice-versa.  This can happen
        when context eviction or compaction splits a tool exchange across turn
        boundaries.  We drop / strip the offending blocks and emit a warning
        rather than letting the call fail.
        """
        if not messages:
            return messages

        sanitized: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "")
            content = msg.get("content", [])
            if not isinstance(content, list):
                sanitized.append(msg)
                i += 1
                continue

            if role == "assistant":
                use_ids = [b["toolUse"]["toolUseId"] for b in content if isinstance(b, dict) and "toolUse" in b]
                if use_ids:
                    next_msg = messages[i + 1] if i + 1 < len(messages) else None
                    next_content = next_msg.get("content", []) if next_msg else []
                    if not isinstance(next_content, list):
                        next_content = []
                    result_ids = {
                        b["toolResult"]["toolUseId"] for b in next_content if isinstance(b, dict) and "toolResult" in b
                    }
                    missing = [uid for uid in use_ids if uid not in result_ids]
                    if missing:
                        log.warning(
                            "BedrockBackend: dropping assistant turn — %d toolUse id(s) have "
                            "no matching toolResult in next message: %s",
                            len(missing),
                            ", ".join(missing),
                        )
                        i += 2 if next_msg and next_msg.get("role") == "user" else 1
                        continue

            elif role == "user":
                prev_msg = sanitized[-1] if sanitized else None
                prev_content = prev_msg.get("content", []) if prev_msg else []
                if not isinstance(prev_content, list):
                    prev_content = []
                live_use_ids = (
                    {b["toolUse"]["toolUseId"] for b in prev_content if isinstance(b, dict) and "toolUse" in b}
                    if prev_msg and prev_msg.get("role") == "assistant"
                    else set()
                )

                orphaned = [
                    b
                    for b in content
                    if isinstance(b, dict)
                    and "toolResult" in b
                    and b["toolResult"].get("toolUseId") not in live_use_ids
                ]
                if orphaned:
                    orphan_ids = [b["toolResult"].get("toolUseId") for b in orphaned]
                    log.warning(
                        "BedrockBackend: stripping %d orphaned toolResult block(s) from user "
                        "turn — no matching toolUse in preceding assistant turn: %s",
                        len(orphaned),
                        ", ".join(str(x) for x in orphan_ids),
                    )
                    clean_content = [b for b in content if b not in orphaned]
                    if not clean_content:
                        i += 1
                        continue
                    msg = {"role": "user", "content": clean_content}

            sanitized.append(msg)
            i += 1

        return sanitized

    def _to_bedrock_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert tool definitions to Bedrock Converse toolConfig format."""
        bedrock_tools = []
        for t in tools:
            bedrock_tools.append(
                {
                    "toolSpec": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "inputSchema": {
                            "json": t.get("input_schema", {}),
                        },
                    }
                }
            )
        return bedrock_tools

    def _to_anthropic_response(self, response: dict[str, Any], model_id: str) -> dict[str, Any]:
        """Convert Bedrock Converse response to Anthropic-format response with cost info."""
        content: list[dict[str, Any]] = []
        output = response.get("output", {})
        message = output.get("message", {})
        response_content = message.get("content", [])

        for block in response_content:
            if "text" in block:
                content.append({"type": "text", "text": block["text"]})
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                content.append(
                    {
                        "type": "tool_use",
                        "id": tool_use.get("toolUseId", ""),
                        "name": tool_use.get("name", ""),
                        "input": tool_use.get("input", {}),
                    }
                )

        stop_reason_map = {
            "end_turn": "end_turn",
            "tool_use": "tool_use",
            "max_tokens": "max_tokens",
            "stop_sequence": "end_turn",
        }
        stop_reason = stop_reason_map.get(response.get("stopReason", "end_turn"), "end_turn")

        result: dict[str, Any] = {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }

        usage = response.get("usage", {})
        pricing_key = model_id
        for pfx in ("us", "global"):
            if model_id.startswith(pfx + "."):
                pricing_key = model_id[len(pfx) + 1 :]
                break
        pricing = BEDROCK_PRICING.get(pricing_key, {})
        if usage and pricing:
            input_tokens = usage.get("inputTokens", 0)
            output_tokens = usage.get("outputTokens", 0)
            cache_read = usage.get("cacheReadInputTokens", 0)
            cache_write = usage.get("cacheWriteInputTokens", 0)

            input_rate = pricing.get("input", 0) / 1_000_000
            output_rate = pricing.get("output", 0) / 1_000_000
            cache_read_rate = pricing.get("cache_read", 0) / 1_000_000
            cache_write_rate = pricing.get("cache_write", 0) / 1_000_000

            input_cost = input_tokens * input_rate
            output_cost = output_tokens * output_rate
            cache_read_cost = cache_read * cache_read_rate
            cache_write_cost = cache_write * cache_write_rate
            total_cost = input_cost + output_cost + cache_read_cost + cache_write_cost

            result["cost"] = {
                "model": model_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read": cache_read,
                "cache_write": cache_write,
                "total_tokens": usage.get("totalTokens", 0),
                "input_cost": round(input_cost, 6),
                "output_cost": round(output_cost, 6),
                "cache_read_cost": round(cache_read_cost, 6),
                "cache_write_cost": round(cache_write_cost, 6),
                "total_cost": round(total_cost, 6),
                "input_rate_per_m": pricing.get("input", 0),
                "output_rate_per_m": pricing.get("output", 0),
            }

        metrics = response.get("metrics", {})
        if metrics.get("latencyMs") is not None:
            result["latency_ms"] = metrics["latencyMs"]

        return result


class _AnthropicNativeBackend(Backend):
    """Shared machinery for backends that speak Anthropic's native Messages API.

    Subclasses supply an authenticated ``anthropic`` SDK client on ``self.client``
    and a ``backend_name``; everything downstream of that — model-alias
    resolution, prompt-cache breakpoint placement, retry policy, token counting
    and response conversion — is identical whether the call is authenticated by
    an API key (:class:`AnthropicAWSBackend`) or a subscription OAuth token
    (:class:`ClaudeCodeBackend`).

    Three hooks let a subclass adapt the request without reimplementing the
    loop: :meth:`_prepare_request` (run before every attempt),
    :meth:`_system_param` (shape the ``system`` argument) and
    :meth:`_should_retry_rate_limit` / :meth:`_recover_auth_error` (decide
    whether a 429 / 401 is worth another attempt).
    """

    MAX_RETRIES = 3
    RETRY_BACKOFF = [2, 5, 15]

    config: Config
    client: Any
    _anthropic: Any

    @staticmethod
    def _import_anthropic(backend_label: str) -> Any:
        try:
            import anthropic as _anthropic
        except ImportError:
            raise ImportError(
                f"The 'anthropic' package is required for the {backend_label} backend.\n"
                "Install it with: pip install anthropic"
            ) from None
        return _anthropic

    def _resolve_model(self) -> str:
        """Resolve model short-aliases (opus/sonnet/haiku) to full model IDs."""
        model = self.config.model
        aliases = MODEL_ALIASES.get(self.backend_name, {})
        return aliases.get(model, model)

    def _prepare_request(self) -> None:
        """Run before each send attempt (credential refresh, etc.). No-op here."""

    def _system_param(self, system: Any, cache_on: bool) -> Any:
        """Return the value to pass as the request's ``system`` argument.

        ``system`` arrives from core as cache-aware structured blocks; pass them
        through so the ephemeral breakpoint on the stable block is honoured, or
        flatten to text when caching is off.
        """
        if not system:
            return None
        return system if cache_on else self._system_to_text(system)

    def _should_retry_rate_limit(self, exc: Any, attempt: int) -> bool:
        """Whether a 429 is worth retrying. Subclasses may raise instead."""
        return True

    def _recover_auth_error(self, exc: Any) -> bool:
        """Attempt to recover from a 401. Return True to retry the request."""
        return False

    def count_tokens(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> int | None:
        """Accurate token count via Anthropic's native ``count_tokens`` API.

        Returns ``None`` (so callers fall back to the char estimate) if the
        API is unavailable, errors, or the SDK lacks the endpoint.  We never
        let token-counting failures break the agent loop — it is advisory.
        """
        if not messages:
            return 0
        try:
            kwargs: dict[str, Any] = {
                "model": self._resolve_model(),
                "messages": drop_empty_text_blocks(strip_internal_keys(messages)),
            }
            sys_param = self._system_param(system, False)
            if sys_param:
                kwargs["system"] = sys_param
            tools_cfg = tools if tools is not None else (getattr(self.config, "tools", []) or [])
            if tools_cfg:
                kwargs["tools"] = tools_cfg
            resp = self.client.messages.count_tokens(**kwargs)
            return int(getattr(resp, "input_tokens", 0)) or None
        except Exception as e:  # noqa: BLE001 — advisory only, never fatal
            log.debug("%s count_tokens unavailable, falling back: %s", self.backend_name, e)
            return None

    @staticmethod
    def _with_tools_cache_breakpoint(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mark the final tool with ``cache_control`` so the whole tool schema
        block (large and fully static) is cached as one prefix segment."""
        if not tools:
            return tools
        out = [dict(t) for t in tools]
        out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}
        return out

    @staticmethod
    def _with_message_cache_breakpoint(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Place a single *moving* ``cache_control`` breakpoint near the tail.

        Anthropic caches the longest matching prefix up to and including a
        marked block. We mark the last content block of the **last** message:
        on the next request the entire prior conversation (everything up to and
        including that block) is a cache hit, and only the freshly-appended
        turn is processed at full price. This is the single highest-leverage
        change for cost: a long agent loop reuses its whole history each turn.

        We never mutate the caller's list/blocks in place; only a shallow copy
        of the final message and its last block is made.
        """
        if not messages:
            return messages
        out = list(messages)
        idx = -1
        if len(out) >= 2 and _is_status_message(out[-1]):
            idx = -2
        last = dict(out[idx])
        last.pop(STATUS_MESSAGE_KEY, None)
        content = last.get("content")
        if isinstance(content, list) and content:
            new_content = list(content)
            tail = new_content[-1]
            if isinstance(tail, dict):
                if tail.get("type") in ("text", "tool_result", "tool_use", "image"):
                    new_content[-1] = {**tail, "cache_control": {"type": "ephemeral"}}
                    last["content"] = new_content
                    out[idx] = last
        elif isinstance(content, str) and content:
            last["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
            out[idx] = last
        return out

    def _build_request(
        self,
        messages: list[dict[str, Any]],
        system: Any,
        tools_override: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Assemble the ``messages.create`` kwargs for one attempt."""
        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        cache_on = self._cache_enabled()
        kwargs: dict[str, Any] = {
            "model": self._resolve_model(),
            "messages": drop_empty_text_blocks(
                strip_internal_keys(self._with_message_cache_breakpoint(messages) if cache_on else messages)
            ),
            "max_tokens": self.config.max_tokens,
        }
        system_param = self._system_param(system, cache_on)
        if system_param:
            kwargs["system"] = system_param
        if tools_cfg:
            kwargs["tools"] = self._with_tools_cache_breakpoint(tools_cfg) if cache_on else tools_cfg
        return kwargs

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Blocking send. Delegates to the shared retry driver."""
        return self._with_retries(
            lambda kwargs: self._to_ryu_response(self.client.messages.create(**kwargs), kwargs["model"]),
            messages,
            system,
            tools_override,
        )

    def supports_streaming(self) -> bool:
        return True

    def stream_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Stream via the SDK's ``messages.stream()`` context manager.

        Correctness note: we emit only ``text`` deltas to ``on_token``, then
        call ``get_final_message()`` and run the result through the *same*
        :meth:`_to_ryu_response` used by the blocking path. That is what keeps
        tool_use/tool_result pairing intact across a streamed turn -- we never
        reassemble tool blocks from partial JSON deltas ourselves, which is
        where hand-rolled streaming implementations usually break.

        A failure mid-stream propagates to :meth:`_with_retries`, which may
        retry the whole request. Callers must therefore treat ``on_token``
        output as provisional until this returns; the returned dict is the
        single source of truth.
        """
        if on_token is None:
            return self.send_message(messages, system, tools_override)

        def perform(kwargs: dict[str, Any]) -> dict[str, Any]:
            with self.client.messages.stream(**kwargs) as stream:
                for chunk in stream.text_stream:
                    if chunk:
                        on_token(chunk)
                final = stream.get_final_message()
            return self._to_ryu_response(final, kwargs["model"])

        return self._with_retries(perform, messages, system, tools_override)

    def _with_retries(
        self,
        perform: Any,
        messages: list[dict[str, Any]],
        system: str | None,
        tools_override: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Run ``perform(kwargs)`` under the shared retry policy.

        Factored out of :meth:`send_message` so the streaming path inherits
        *identical* auth-refresh / 429 / 502 / connection handling rather than
        duplicating it and drifting out of sync.
        """
        name = self.backend_name
        last_err: Exception | None = None
        for attempt in range(self.MAX_RETRIES):
            try:
                self._prepare_request()
                kwargs = self._build_request(messages, system, tools_override)
                return perform(kwargs)
            except self._anthropic.AuthenticationError as e:
                if attempt < self.MAX_RETRIES - 1 and self._recover_auth_error(e):
                    log.warning("%s 401, re-authenticated and retrying", name)
                    continue
                raise
            except self._anthropic.RateLimitError as e:
                if not self._should_retry_rate_limit(e, attempt):
                    raise
                last_err = e
                sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "%s 429 rate limited, retrying in %ds (attempt %d/%d)",
                    name,
                    sleep_time,
                    attempt + 1,
                    self.MAX_RETRIES,
                )
                time.sleep(sleep_time)
            except self._anthropic.APIStatusError as e:
                if e.status_code in (502, 503):
                    last_err = e
                    sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                    log.warning(
                        "%s %d, retrying in %ds (attempt %d/%d)",
                        name,
                        e.status_code,
                        sleep_time,
                        attempt + 1,
                        self.MAX_RETRIES,
                    )
                    time.sleep(sleep_time)
                else:
                    raise
            except (self._anthropic.APIConnectionError, self._anthropic.APITimeoutError) as e:
                last_err = e
                sleep_time = self.RETRY_BACKOFF[min(attempt, len(self.RETRY_BACKOFF) - 1)]
                log.warning(
                    "%s connection error, retrying in %ds (attempt %d/%d)",
                    name,
                    sleep_time,
                    attempt + 1,
                    self.MAX_RETRIES,
                )
                time.sleep(sleep_time)
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"{name} request failed after {self.MAX_RETRIES} retries")

    def _to_ryu_response(self, resp: Any, model: str) -> dict[str, Any]:
        """Convert a native Anthropic SDK response object to Ryu's internal dict format."""
        content: list[dict[str, Any]] = []
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                content.append({"type": "text", "text": block.text})
            elif btype == "tool_use":
                content.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )

        _STOP_MAP = {
            "end_turn": "end_turn",
            "tool_use": "tool_use",
            "max_tokens": "max_tokens",
            "stop_sequence": "end_turn",
        }
        stop_reason = _STOP_MAP.get(resp.stop_reason or "", "end_turn")

        result: dict[str, Any] = {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }

        usage = getattr(resp, "usage", None)
        if usage:
            input_tokens = getattr(usage, "input_tokens", 0) or 0
            output_tokens = getattr(usage, "output_tokens", 0) or 0
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0

            result["usage"] = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }

            pricing_key = model.split("/")[-1]
            pricing = ANTHROPIC_AWS_PRICING.get(pricing_key, {})
            if pricing:
                input_rate = pricing.get("input", 0) / 1_000_000
                output_rate = pricing.get("output", 0) / 1_000_000
                cache_read_rate = pricing.get("cache_read", 0) / 1_000_000
                cache_write_rate = pricing.get("cache_write", 0) / 1_000_000

                input_cost = input_tokens * input_rate
                output_cost = output_tokens * output_rate
                cache_read_cost = cache_read * cache_read_rate
                cache_write_cost = cache_write * cache_write_rate
                total_cost = input_cost + output_cost + cache_read_cost + cache_write_cost

                result["cost"] = {
                    "model": model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read": cache_read,
                    "cache_write": cache_write,
                    "input_cost": round(input_cost, 6),
                    "output_cost": round(output_cost, 6),
                    "cache_read_cost": round(cache_read_cost, 6),
                    "cache_write_cost": round(cache_write_cost, 6),
                    "total_cost": round(total_cost, 6),
                    "input_rate_per_m": pricing.get("input", 0),
                    "output_rate_per_m": pricing.get("output", 0),
                }

        return result


class AnthropicAWSBackend(_AnthropicNativeBackend):
    """Talks to Anthropic's API directly, routed through an AWS-linked workspace.

    Uses the official ``anthropic`` Python SDK.  The workspace is identified via
    the ``anthropic-workspace-id`` request header, which is injected as a
    default header on the client.  This backend requires:

    * ``ANTHROPIC_API_KEY``  (or ``anthropic_api_key`` in config) — standard
      Anthropic API key associated with the AWS-linked workspace.
    * ``ANTHROPIC_WORKSPACE_ID`` (or ``anthropic_workspace_id`` in config) —
      the workspace UUID obtained from console.anthropic.com.

    The request/response format is native Anthropic — no OpenAI-format
    conversion is required.
    """

    def __init__(self, config: Config):
        self.config = config
        self._anthropic = self._import_anthropic("anthropic-aws")

        api_key = config.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError(
                "Anthropic API key not configured for anthropic-aws backend.\n"
                "Set 'anthropic_api_key' in ~/.ryu/config.yml or export ANTHROPIC_API_KEY."
            )

        workspace_id = config.anthropic_workspace_id or os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
        if not workspace_id:
            raise ValueError(
                "Anthropic workspace ID not configured for anthropic-aws backend.\n"
                "Set 'anthropic_workspace_id' in ~/.ryu/config.yml or export ANTHROPIC_WORKSPACE_ID."
            )

        self._workspace_id = workspace_id
        self.client = self._anthropic.Anthropic(
            api_key=api_key,
            default_headers={"anthropic-workspace-id": workspace_id},
            timeout=httpx.Timeout(
                connect=config.api_connect_timeout,
                read=config.api_read_timeout,
                write=config.api_write_timeout,
                pool=30.0,
            ),
        )

    @property
    def backend_name(self) -> str:
        return "anthropic-aws"


class ClaudeCodeBackend(_AnthropicNativeBackend):
    """Talks to Anthropic's API using a Claude Pro/Max subscription.

    Instead of an API key this backend presents the OAuth access token the
    Claude Code CLI stores after ``claude login`` (or the long-lived token
    minted by ``claude setup-token``), so inference is billed against the
    subscription's usage allowance rather than per-token API credit.  Three
    things distinguish it from :class:`AnthropicAWSBackend`:

    * auth is ``Authorization: Bearer <oauth token>`` plus the
      ``oauth-2025-04-20`` beta header, never ``x-api-key``;
    * the first system block must identify the caller as Claude Code — the API
      rejects subscription tokens otherwise, so it is prepended to whatever
      system prompt core supplies;
    * expiring tokens are refreshed transparently (see
      :mod:`ryu_ai.claude_code_auth`), and a 401 triggers one re-auth + retry.

    Subscription usage is flat-rate, so responses report token counts with a
    zero cost rather than a per-token charge.

    Note: subscription credentials are issued for Anthropic's own clients.
    Using them from a third-party agent is a grey area under the Claude
    consumer terms and is done at the account owner's risk; the
    ``anthropic-aws`` / ``bedrock`` backends remain the metered alternative.
    """

    IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."
    OAUTH_BETA = "oauth-2025-04-20"
    MAX_RATE_LIMIT_WAIT = 120

    def __init__(self, config: Config):
        self.config = config
        self._anthropic = self._import_anthropic("claude-code")

        from .claude_code_auth import ClaudeCodeAuthError, ClaudeCodeCredentials, load_credentials

        self._write_back = bool(getattr(config, "claude_code_write_credentials", True))
        raw_path = getattr(config, "claude_code_credentials_path", "") or ""
        self._creds_path = Path(raw_path).expanduser() if raw_path else None
        self._auth_retried = False
        self._auth_error: str | None = None

        try:
            self._creds = load_credentials(
                token_override=getattr(config, "claude_code_oauth_token", "") or "",
                path=self._creds_path,
            )
        except ClaudeCodeAuthError as e:
            self._auth_error = str(e)
            self._creds = ClaudeCodeCredentials(access_token="", source="missing", path=self._creds_path)
            log.warning("claude-code backend unavailable until credentials are configured: %s", e)
            self._build_client()
            return

        if self._creds.scopes and "user:inference" not in self._creds.scopes:
            raise ValueError(
                "The Claude Code credentials found do not carry the 'user:inference' scope "
                f"(scopes: {', '.join(self._creds.scopes)}).\n"
                "Re-authenticate with `claude` to obtain inference access."
            )

        log.info("claude-code backend authenticated (%s)", self._creds.describe())
        self._build_client()

    def _build_client(self) -> None:
        """(Re)construct the SDK client around the current access token.

        Passing ``auth_token`` explicitly also stops the SDK consulting
        ``ANTHROPIC_API_KEY`` — sending both an API key and a bearer token is
        rejected by the API.
        """
        self.client = self._anthropic.Anthropic(
            auth_token=self._creds.access_token,
            default_headers={"anthropic-beta": self.OAUTH_BETA},
            timeout=httpx.Timeout(
                connect=self.config.api_connect_timeout,
                read=self.config.api_read_timeout,
                write=self.config.api_write_timeout,
                pool=30.0,
            ),
        )

    @property
    def backend_name(self) -> str:
        return "claude-code"

    @property
    def subscription_type(self) -> str:
        """The plan backing this credential (``pro``/``max``/…), if known."""
        return self._creds.subscription_type

    def _prepare_request(self) -> None:
        """Refresh the access token when it is expired or close to it."""
        if not self._creds.access_token:
            raise RuntimeError(
                self._auth_error
                or "Claude Code credentials are not configured. Configure `CLAUDE_CODE_OAUTH_TOKEN` or run `claude setup-token`."
            )
        if not self._creds.stale:
            return
        from .claude_code_auth import ClaudeCodeAuthError, ensure_fresh

        try:
            self._creds = ensure_fresh(self._creds, write_back=self._write_back, path=self._creds_path)
        except ClaudeCodeAuthError as e:
            raise RuntimeError(str(e)) from e
        self._build_client()

    def _recover_auth_error(self, exc: Any) -> bool:
        """On a 401, re-read then refresh the credential once per request."""
        if self._auth_retried:
            return False
        self._auth_retried = True

        from .claude_code_auth import (
            ClaudeCodeAuthError,
            read_credentials_file,
            read_keychain_credentials,
            refresh_credentials,
        )

        latest = None
        if self._creds.source == "file":
            latest = read_credentials_file(self._creds_path or self._creds.path)
        elif self._creds.source == "keychain":
            latest = read_keychain_credentials()

        try:
            if latest and latest.access_token != self._creds.access_token:
                self._creds = latest
            else:
                self._creds = refresh_credentials(self._creds, write_back=self._write_back)
        except ClaudeCodeAuthError as e:
            log.warning("claude-code re-authentication failed: %s", e)
            return False

        self._build_client()
        return True

    def _system_param(self, system: Any, cache_on: bool) -> Any:
        """Prepend the mandatory Claude Code identity block to the system prompt.

        The identity block deliberately carries no ``cache_control`` marker: it
        sits ahead of core's stable system block, so the breakpoint already on
        that block covers it, and we stay inside the four-breakpoint budget
        (identity+system / tools / message tail).
        """
        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.IDENTITY}]
        if isinstance(system, str) and system:
            blocks.append({"type": "text", "text": system})
        elif isinstance(system, list):
            for block in system:
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                if not block.get("text"):
                    continue
                blocks.append(block if cache_on else {"type": "text", "text": block["text"]})
        return blocks

    @staticmethod
    def _rate_limit_wait(exc: Any) -> float | None:
        """Seconds until the limit resets, from the response headers, or None."""
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if not headers:
            return None
        retry_after = headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after)
            except (TypeError, ValueError):
                pass
        reset = headers.get("anthropic-ratelimit-unified-reset")
        if reset:
            try:
                return max(0.0, float(reset) - time.time())
            except (TypeError, ValueError):
                pass
        return None

    def _should_retry_rate_limit(self, exc: Any, attempt: int) -> bool:
        wait = self._rate_limit_wait(exc)
        if wait is not None and wait > self.MAX_RATE_LIMIT_WAIT:
            resets_at = time.strftime("%H:%M", time.localtime(time.time() + wait))
            plan = self._creds.subscription_type or "subscription"
            raise RuntimeError(
                f"Claude {plan} usage limit reached — resets at {resets_at} "
                f"(~{int(wait // 60)} min). Switch backend with '/backend anthropic-aws' "
                "to continue on metered API credit, or wait for the window to roll over."
            ) from exc
        return True

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self._auth_retried = False
        return super().send_message(messages, system, tools_override)

    def _to_ryu_response(self, resp: Any, model: str) -> dict[str, Any]:
        """Report token usage but no per-token charge — usage is subscription-billed.

        Cache hit/write counts are surfaced even though nothing is priced: they
        are what determines how fast the plan's usage window is consumed.
        """
        result = super()._to_ryu_response(resp, model)
        usage = result.get("usage")
        if usage:
            raw = getattr(resp, "usage", None)
            result["cost"] = {
                "model": model,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "cache_read": getattr(raw, "cache_read_input_tokens", 0) or 0,
                "cache_write": getattr(raw, "cache_creation_input_tokens", 0) or 0,
                "total_cost": 0.0,
                "billing": f"claude-{self._creds.subscription_type or 'subscription'}",
            }
        return result


def create_backend(config: Config) -> Backend:
    name = config.backend.lower().strip()
    if name in ("openrouter", "or"):
        return OpenRouterBackend(config)
    elif name in ("google", "gemini"):
        return GoogleBackend(config)
    elif name in ("bedrock", "aws"):
        return BedrockBackend(config)
    elif name in ("anthropic-aws", "anthropic_aws"):
        return AnthropicAWSBackend(config)
    elif name in ("claude-code", "claude_code", "claude", "cc"):
        return ClaudeCodeBackend(config)
    elif name in ("compat", "openai-compat", "oai"):
        return CompatBackend(config)
    else:
        from .config import BACKEND_NAMES

        raise ValueError(f"Unknown backend '{config.backend}'. Available: {', '.join(BACKEND_NAMES)}")
