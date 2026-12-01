"""FreebieClient: waterfall LLM caller across ranked free OpenRouter models.

Design contract
---------------
* On first call, loads the ranked list from FreeModelStore.
* Iterates models best-first.
* On *any* transient failure (rate-limit, 429, 502, 503, timeout, connection
  error, upstream-provider error) the current model is immediately blacklisted
  for the session and the next model is tried — **no sleep, no retry**.
* On hard errors (e.g. 401 invalid key, malformed request) the error is raised
  immediately; they are not recoverable via model rotation.
* If all models are exhausted, raises ``FreebieExhaustedError``.

Typical usage
-------------
    from ryu_ai.freebie import FreebieClient

    client = FreebieClient(api_key="sk-or-...")
    response = client.complete(
        messages=[{"role": "user", "content": "Hello!"}],
        system="You are helpful.",
        max_tokens=512,
    )
    print(response["content"])
    print("Used model:", response["model_used"])
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Iterator

import httpx

from ..ir import drop_empty_text_blocks, sanitize_tool_pairs
from .models import RankedFreeModel
from .store import FreeModelStore

log = logging.getLogger("ryu.freebie")

OR_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

_TRANSIENT_HTTP = {429, 500, 502, 503, 504}

_DEFAULT_TIMEOUT = 120.0


class FreebieExhaustedError(RuntimeError):
    """Raised when all ranked free models have been tried and failed."""

    def __init__(self, tried: list[str], retry_in: float | None = None) -> None:
        self.retry_in = retry_in
        self.tried = tried
        super().__init__(
            f"All {len(tried)} free model(s) failed or are rate-limited: "
            + ", ".join(tried[:5])
            + (" …" if len(tried) > 5 else "")
        )


class FreebieClient:
    """Waterfall LLM client across ranked free OpenRouter models.

    Parameters
    ----------
    api_key:
        OpenRouter API key.
    store:
        FreeModelStore instance (created with default path if not provided).
    timeout:
        Per-request timeout in seconds.
    tools_required:
        If True, only consider models that advertise tool/function calling.
    on_model_failure:
        Called as ``(model_id, exc, cooldown_s)`` each time a model is put on
        cooldown, so the caller can trace every rotation step.
    """

    def __init__(
        self,
        api_key: str,
        *,
        store: FreeModelStore | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        tools_required: bool = False,
        on_model_failure: Callable[[str, BaseException, float | None], None] | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self.tools_required = tools_required
        self.on_model_failure = on_model_failure

        self._store = store or FreeModelStore()
        self._store.load()

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Send *messages* to the best available free model.

        Returns a dict with keys:
            content (str):       The model's text reply.
            model_used (str):    The model ID that produced the response.
            usage (dict):        Token counts from the API.
            tried (list[str]):   All models attempted (for diagnostics).
        """
        ranked = self._store.get_ranked(tools_required=bool(tools) or self.tools_required)
        if not ranked:
            self._store.load()
            ranked = self._store.get_ranked(tools_required=bool(tools) or self.tools_required)
        if not ranked:
            raise FreebieExhaustedError([], retry_in=self._store.next_retry_in())

        tried: list[str] = []
        for model in ranked:
            tried.append(model.id)
            log.debug("freebie: trying model %s", model.id)
            try:
                result = self._call(
                    model.id,
                    messages=messages,
                    system=system,
                    max_tokens=_clamp_tokens(max_tokens, model),
                    temperature=temperature,
                    tools=tools,
                )
                result["tried"] = tried
                log.info("freebie: success with %s (tried %d)", model.id, len(tried))
                _note_success(self._store, model.id)
                return result
            except _TransientError as exc:
                log.info("freebie: %s transient failure (%s), advancing to next", model.id, exc)
                cooldown = self._store.mark_session_failure(model.id)
                if self.on_model_failure is not None:
                    try:
                        self.on_model_failure(model.id, exc, cooldown)
                    except Exception:
                        log.debug("on_model_failure hook failed", exc_info=True)
                continue
            except Exception as exc:
                log.warning("freebie: hard error from %s: %s", model.id, exc)
                raise

        raise FreebieExhaustedError(tried, retry_in=self._store.next_retry_in())

    def complete_stream(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> Iterator[tuple[str, str]]:
        """Streaming variant.  Yields ``(chunk_text, model_id)`` tuples.

        Falls back through ranked models on transient errors.  If a stream
        begins but then breaks mid-way through, the partial result is lost and
        the next model is tried from scratch.
        """
        ranked = self._store.get_ranked(tools_required=self.tools_required)
        if not ranked:
            self._store.load()
            ranked = self._store.get_ranked(tools_required=self.tools_required)
        if not ranked:
            raise FreebieExhaustedError([], retry_in=self._store.next_retry_in())

        tried: list[str] = []
        for model in ranked:
            tried.append(model.id)
            try:
                yield from self._call_stream(
                    model.id,
                    messages=messages,
                    system=system,
                    max_tokens=_clamp_tokens(max_tokens, model),
                    temperature=temperature,
                )
                _note_success(self._store, model.id)
                return
            except _TransientError as exc:
                log.info("freebie stream: %s transient failure (%s), advancing", model.id, exc)
                self._store.mark_session_failure(model.id)
                continue
            except Exception:
                raise

        raise FreebieExhaustedError(tried, retry_in=self._store.next_retry_in())

    def reset_session(self) -> None:
        """Clear the session blacklist (e.g. to retry after a quiet period)."""
        self._store.clear_session_failures()

    def get_ranked(self) -> list[RankedFreeModel]:
        return self._store.get_ranked(tools_required=self.tools_required)

    def status(self) -> str:
        ranked = self._store.get_ranked(tools_required=self.tools_required)
        failed = self._store.session_failures
        lines = [
            f"FreebieClient: {len(ranked)} models available, {len(failed)} session failures",
        ]
        if failed:
            lines.append("  Session blacklist: " + ", ".join(sorted(failed)))
        if ranked:
            lines.append(f"  Next model: {ranked[0].id} (score {ranked[0].composite_score:.1f})")
        return "\n".join(lines)

    def _build_messages(
        self,
        messages: list[dict[str, Any]],
        system: str | None,
    ) -> list[dict[str, Any]]:
        """Convert Anthropic-style messages to OpenAI chat format."""
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            if isinstance(content, list):
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                for block in content:
                    bt = block.get("type")
                    if bt == "text":
                        text_parts.append(block.get("text", ""))
                    elif bt == "tool_use":
                        # MUST be preserved: an assistant turn that declared a
                        # tool call has to carry it back to the provider, or the
                        # following ``role: tool`` result references a
                        # ``tool_call_id`` no message ever declared and the
                        # request is rejected. Dropping this is what silently
                        # breaks a failover that happens mid-tool-loop.
                        tool_calls.append(
                            {
                                "id": block.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": block.get("name", ""),
                                    "arguments": json.dumps(block.get("input", {}) or {}),
                                },
                            }
                        )
                    elif bt == "tool_result":
                        tool_results.append(
                            {
                                "role": "tool",
                                "tool_call_id": block.get("tool_use_id", ""),
                                "content": block.get("content", ""),
                            }
                        )
                if role == "assistant":
                    asst: dict[str, Any] = {
                        "role": "assistant",
                        "content": "\n".join(text_parts) if text_parts else "",
                    }
                    if tool_calls:
                        asst["tool_calls"] = tool_calls
                    out.append(asst)
                else:
                    # Tool results belong to the user turn that carries them;
                    # emit them first so they directly follow the assistant
                    # message that declared the matching tool_calls.
                    if tool_results:
                        out.extend(tool_results)
                    if text_parts:
                        out.append({"role": role, "content": "\n".join(text_parts)})
            else:
                out.append({"role": role, "content": str(content)})
        return out

    def _call(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        system: str | None,
        max_tokens: int,
        temperature: float,
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        oai_messages = self._build_messages(sanitize_tool_pairs(drop_empty_text_blocks(messages)), system)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": oai_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", t.get("parameters", {})),
                    },
                }
                for t in tools
            ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = httpx.post(
                OR_CHAT_URL,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            raise _TransientError(str(exc)) from exc

        _check_status(resp)

        try:
            data = resp.json()
        except Exception as exc:
            raise _TransientError(f"Invalid JSON response: {exc}") from exc

        if "error" in data:
            err = data["error"]
            code = err.get("code", 0)
            msg = err.get("message", str(err))
            if _is_account_error(code, msg):
                raise RuntimeError(f"API error {code}: {msg}")
            raise _TransientError(f"API error {code}: {msg}", status_code=code if isinstance(code, int) else None)

        choices = data.get("choices") or []
        if not choices:
            raise _TransientError("Empty choices in response")

        choice = choices[0]
        finish = choice.get("finish_reason", "")
        if finish == "error":
            raise _TransientError("finish_reason=error")

        message = choice.get("message", {})
        content = message.get("content", "") or ""

        tool_calls_raw = message.get("tool_calls") or []
        tool_calls_out: list[dict[str, Any]] = []
        for tc in tool_calls_raw:
            try:
                args = json.loads(tc.get("function", {}).get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError):
                args = {}
            tool_calls_out.append(
                {
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "input": args,
                }
            )

        return {
            "content": content,
            "tool_calls": tool_calls_out,
            "model_used": model_id,
            "usage": data.get("usage", {}),
            "finish_reason": finish,
        }

    def _call_stream(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        system: str | None,
        max_tokens: int,
        temperature: float,
    ) -> Iterator[tuple[str, str]]:
        oai_messages = self._build_messages(sanitize_tool_pairs(drop_empty_text_blocks(messages)), system)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": oai_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        try:
            with httpx.stream(
                "POST",
                OR_CHAT_URL,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            ) as resp:
                _check_status(resp)
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if "error" in chunk:
                        err = chunk["error"]
                        code = err.get("code", 0)
                        msg = err.get("message", str(err))
                        if _is_account_error(code, msg):
                            raise RuntimeError(f"Stream error {code}: {msg}")
                        raise _TransientError(f"Stream error {code}: {msg}")
                    delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "") or ""
                    if delta:
                        yield delta, model_id
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            raise _TransientError(str(exc)) from exc


#: freebie ``finish_reason`` -> ryu stop reason.
_STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}


def to_ryu_response(result: dict[str, Any]) -> dict[str, Any]:
    """Convert a :meth:`FreebieClient.complete` result to ryu's response shape.

    The agent loop consumes ``{"content": [...blocks...], "stop_reason": ...}``.
    Tool-use blocks are carried across unchanged so that a turn which fails
    over onto a free model still drives the loop exactly as the primary
    backend would have -- a fallback that drops tools would turn a recoverable
    throttle into a silently tool-less turn.

    ``cost`` is pinned to 0.0 (free tier) and the serving model is preserved
    under ``_freebie`` for tracing; unknown keys are ignored by callers.
    """
    content: list[dict[str, Any]] = []
    text = result.get("content") or ""
    if text:
        content.append({"type": "text", "text": text})
    for tc in result.get("tool_calls") or []:
        content.append(
            {
                "type": "tool_use",
                "id": tc.get("id", ""),
                "name": tc.get("name", ""),
                "input": tc.get("input", {}) or {},
            }
        )
    if not content:
        content = [{"type": "text", "text": ""}]

    has_tools = any(b.get("type") == "tool_use" for b in content)
    stop_reason = "tool_use" if has_tools else _STOP_MAP.get(result.get("finish_reason", ""), "end_turn")

    usage = result.get("usage", {}) or {}
    return {
        "content": content,
        "stop_reason": stop_reason,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0) or 0,
            "output_tokens": usage.get("completion_tokens", 0) or 0,
        },
        "cost": {"total_cost": 0.0},
        "_freebie": {
            "model_used": result.get("model_used", ""),
            "tried": result.get("tried", []),
        },
    }


class _TransientError(Exception):
    """Internal signal: this model should be skipped, try the next one."""

    def __init__(self, msg: str, status_code: int | None = None) -> None:
        super().__init__(msg)
        self.status_code = status_code


def _check_status(resp: httpx.Response) -> None:
    """Raise _TransientError on recoverable HTTP errors, RuntimeError on hard ones."""
    if resp.status_code in _TRANSIENT_HTTP:
        raise _TransientError(f"HTTP {resp.status_code}", status_code=resp.status_code)
    if resp.status_code == 401:
        raise RuntimeError("OpenRouter: invalid API key (HTTP 401)")
    if resp.status_code == 402:
        raise RuntimeError(f"OpenRouter: account out of credit (HTTP 402): {resp.text[:200]}")
    if resp.status_code == 400:
        raise _TransientError(f"HTTP 400: {resp.text[:200]}", status_code=400)
    if resp.status_code != 200:
        raise _TransientError(f"HTTP {resp.status_code}", status_code=resp.status_code)


def _is_account_error(code: Any, msg: str) -> bool:
    """True for failures no other model can fix (bad key, no credit).

    Everything else is model-specific — a delisted free model (404), a
    provider that rejects the tool schema (400), an upstream outage — and must
    advance the waterfall rather than abort it. The old rule treated only
    429/5xx as skippable, so one retired model in a stale ranking killed the
    whole failover.
    """
    try:
        c = int(code)
    except (TypeError, ValueError):
        c = 0
    low = (msg or "").lower()
    return c in (401, 402) or "invalid api key" in low or "insufficient credit" in low


def _clamp_tokens(max_tokens: int, model: RankedFreeModel) -> int:
    """Never ask a model for more output than it advertises.

    The agent's max_tokens is sized for its primary model (64k is common);
    free endpoints often cap at 4-16k and 400 the whole request otherwise —
    which, before this clamp, burned through every model in the ranking.
    """
    cap = int(getattr(model, "max_completion_tokens", 0) or 0)
    return min(max_tokens, cap) if cap > 0 else max_tokens


def _note_success(store: Any, model_id: str) -> None:
    fn = getattr(store, "mark_success", None)
    if callable(fn):
        fn(model_id)
