"""ryu_ai.client — High-level, dependency-light public API for ryu-ai.

Provides three public objects:

    Settings      – typed, mergeable configuration value-object
    ChatResponse  – typed result from a single chat turn
    RyuClient     – multi-turn conversation client with streaming support

Design constraints enforced here:
  * Zero dependency on ryu_ai.core / ryu_ai.tools / ryu_ai.tasks / ryu_ai.context
  * No YAML file required; all config can be passed inline
  * Thread-safety: a single RyuClient instance must not be shared across threads
    concurrently.  It is safe to use from one thread at a time.  Construct
    separate instances for concurrent workloads.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterator

from .trace import config_ids, emit_api_call, emit_api_error, traced_send

log = logging.getLogger("ryu.client")


@dataclass
class Settings:
    """Configuration value-object for RyuClient.

    All fields are optional; defaults match those of ryu_ai.config.Config so
    that a Settings object created from a Config (via ``from_config``) preserves
    every relevant value.

    Fields
    ------
    backend           : "bedrock" | "openrouter" | "google" | "anthropic-aws" |
                        "claude-code" — which LLM backend to use.
    model             : Model name or short alias (e.g. "sonnet", "haiku").
    system            : Default system prompt injected for every request.
    max_tokens        : Maximum output tokens requested from the model.
    temperature       : Sampling temperature (passed through when backend supports it).
    api_key           : Generic API key (copied to the appropriate backend field when
                        no backend-specific key is set).
    openrouter_api_key: OpenRouter-specific API key.
    google_api_key    : Google / Gemini API key.
    claude_code_oauth_token
                      : Claude Pro/Max OAuth token. Usually left empty — the
                        claude-code backend discovers the token the Claude Code
                        CLI already stores (or $CLAUDE_CODE_OAUTH_TOKEN).
    timeout_connect   : HTTP connect timeout in seconds.
    timeout_read      : HTTP read timeout in seconds.
    """

    backend: str = "venice"
    model: str | None = None
    system: str = ""
    max_tokens: int = 8192
    temperature: float | None = None
    api_key: str = ""
    openrouter_api_key: str = ""
    google_api_key: str = ""
    claude_code_oauth_token: str = ""
    timeout_connect: float = 30.0
    timeout_read: float = 300.0

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = "" if self.backend.strip().lower() == "codex" else "sonnet"

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> Settings:
        """Build Settings by loading ryu_ai.config.Config from YAML.

        Search order (first found wins):
          1. *config_path* when explicitly provided.
          2. ``~/.ryu/config.yml``   (user-level config)
          3. ``.ryu/config.yml``     (project-level config, merged on top of user)

        Note: this is the *only* place in client.py that touches YAML or the
        filesystem.  All other paths are fully in-memory.
        """
        from .config import Config

        project_path: Path | None = None
        if config_path is not None:
            project_path = Path(config_path)

        cfg = Config.load(project_config_path=project_path)
        return cls._from_cfg(cfg)

    @classmethod
    def _from_cfg(cls, cfg: Any) -> Settings:
        """Convert a ryu_ai.config.Config object → Settings (internal helper)."""
        return cls(
            backend=getattr(cfg, "backend", "venice"),
            model=getattr(cfg, "model", "sonnet"),
            system=getattr(cfg, "system_prompt_template", ""),
            max_tokens=getattr(cfg, "max_tokens", 8192) or 8192,
            temperature=None,
            api_key="",
            openrouter_api_key=getattr(cfg, "openrouter_api_key", ""),
            google_api_key=getattr(cfg, "google_api_key", ""),
            timeout_connect=getattr(cfg, "api_connect_timeout", 30.0),
            timeout_read=getattr(cfg, "api_read_timeout", 300.0),
        )

    def to_config(self) -> Any:
        """Convert this Settings object → ryu_ai.config.Config.

        Returns a fully-constructed Config with all Settings values applied.
        Fields not covered by Settings (tools, templates, etc.) keep their
        Config defaults.
        """
        from .config import Config

        cfg = Config()
        cfg.backend = self.backend
        cfg.model = self.model or ""
        cfg.max_tokens = self.max_tokens
        cfg.api_read_timeout = self.timeout_read
        cfg.api_connect_timeout = self.timeout_connect

        cfg.openrouter_api_key = self.openrouter_api_key or (
            self.api_key if self.backend in ("openrouter", "or") else ""
        )
        cfg.google_api_key = self.google_api_key or (self.api_key if self.backend in ("google", "gemini") else "")
        cfg.claude_code_oauth_token = self.claude_code_oauth_token or (
            self.api_key if self.backend in ("claude-code", "claude_code") else ""
        )
        return cfg

    def merge(self, overrides: dict[str, Any]) -> Settings:
        """Return a *new* Settings with override key/value pairs applied.

        Unknown keys are silently ignored so callers can pass raw dicts without
        risk of crashing.

        Example::

            fast = base_settings.merge({"model": "haiku", "max_tokens": 2048})
        """
        valid_field_names = {f.name for f in fields(self)}
        current = asdict(self)
        if str(overrides.get("backend", "")).strip().lower() == "codex" and self.backend.strip().lower() != "codex":
            current["model"] = ""
        for k, v in overrides.items():
            if k in valid_field_names:
                current[k] = v
            else:
                log.debug("Settings.merge: ignoring unknown field %r", k)
        return Settings(**current)

    def __repr__(self) -> str:
        safe = asdict(self)
        for key in ("api_key", "openrouter_api_key", "google_api_key"):
            if safe.get(key):
                safe[key] = "***"
        parts = ", ".join(f"{k}={v!r}" for k, v in safe.items())
        return f"Settings({parts})"


@dataclass
class ChatResponse:
    """Typed result from a single chat turn.

    Attributes
    ----------
    text          : Decoded text from the first text block in the response.
    input_tokens  : Number of prompt tokens consumed (0 when unavailable).
    output_tokens : Number of completion tokens generated (0 when unavailable).
    cost          : Estimated USD cost for the turn (0.0 when unavailable).
    raw           : The full backend response dict for advanced inspection.
    """

    text: str
    input_tokens: int
    output_tokens: int
    cost: float
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def _from_raw(cls, raw: dict[str, Any]) -> ChatResponse:
        """Build a ChatResponse from the internal Anthropic-format response dict."""
        text_parts: list[str] = []
        for block in raw.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        text = "\n".join(text_parts)

        usage = raw.get("usage", {})
        input_tokens = usage.get("input_tokens", 0) or usage.get("inputTokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or usage.get("outputTokens", 0) or 0

        cost_block = raw.get("cost", {})
        if isinstance(cost_block, dict):
            cost = float(cost_block.get("total_cost", 0.0))
        else:
            cost = 0.0

        return cls(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            raw=raw,
        )


class RyuClient:
    """High-level, multi-turn chat client for ryu-ai backends.

    Usage (inline config)::

        client = RyuClient(backend="openrouter", model="haiku",
                           openrouter_api_key="sk-...")
        resp = client.chat("Hello!")
        print(resp.text)

    Usage (from YAML config)::

        settings = Settings.from_config()
        client = RyuClient(settings)

    Usage as context manager::

        with RyuClient(settings) as client:
            resp = client.chat("What is 2+2?")

    Thread-safety
    -------------
    A single RyuClient must NOT be shared across threads concurrently.
    It is safe to use from one thread at a time.  For concurrent workloads
    create independent instances (each constructs its own backend connection).

    Streaming
    ---------
    ``stream()`` returns an ``Iterator[str]`` of text chunks.  When the active
    backend supports native HTTP streaming the chunks arrive incrementally.
    When streaming is not supported the full response is fetched and yielded as
    a single chunk, preserving a uniform interface for callers.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        tracer: Any = None,
        **kwargs: Any,
    ) -> None:
        """Construct a RyuClient.

        Parameters
        ----------
        settings : Settings | None
            Pre-built Settings object.  If *None*, a default Settings() is
            constructed and then *kwargs* are applied as overrides.
        **kwargs :
            Keyword overrides forwarded to ``Settings.merge()``.  Accepted keys
            are the field names of Settings (e.g. backend, model, api_key, …).
            Unknown keys are silently ignored.
        """
        if settings is None:
            settings = Settings()
        if kwargs:
            settings = settings.merge(kwargs)

        self._settings: Settings = settings
        self._messages: list[dict[str, Any]] = []
        self._backend: Any = None
        #: Optional :class:`ryu_ai.trace.SessionTracer`; every send records an
        #: ``api_call``/``api_error`` to it. ``None`` (default) disables tracing.
        self.tracer: Any = tracer

    def _ensure_backend(self) -> Any:
        """Lazy-initialise and return the backend, constructing it if needed."""
        if self._backend is None:
            self._backend = self._build_backend(self._settings)
        return self._backend

    @staticmethod
    def _build_backend(settings: Settings) -> Any:
        """Instantiate the appropriate Backend from Settings."""
        from .backends import create_backend

        cfg = settings.to_config()
        return create_backend(cfg)

    def _effective_system(self, override: str | None) -> str | None:
        """Return the system prompt to use: per-call override > settings default."""
        system = override if override is not None else self._settings.system
        return system if system else None

    @staticmethod
    def _extract_text(raw: dict[str, Any]) -> str:
        """Pull the first text block out of a raw backend response."""
        for block in raw.get("content", []):
            if block.get("type") == "text":
                return block.get("text", "")
        return ""

    def chat(
        self,
        prompt: str,
        system: str | None = None,
    ) -> ChatResponse:
        """Send *prompt* and return a typed ChatResponse.

        Conversation history is maintained internally; each call appends the
        user turn and the assistant reply to ``_messages``.  Call ``reset()``
        to start a fresh conversation.

        Parameters
        ----------
        prompt : str
            User message to send.
        system : str | None
            System prompt override for this specific call.  When *None*, the
            default from ``settings.system`` is used.

        Returns
        -------
        ChatResponse
            Typed response including text, token counts, and cost.
        """
        backend = self._ensure_backend()
        self._messages.append({"role": "user", "content": prompt})

        raw = traced_send(
            getattr(self, "tracer", None),
            "client",
            backend.send_message,
            messages=self._messages,
            system=self._effective_system(system),
            config=getattr(backend, "config", None),
        )

        assistant_content = raw.get("content", [{"type": "text", "text": ""}])
        self._messages.append({"role": "assistant", "content": assistant_content})

        return ChatResponse._from_raw(raw)

    def stream(
        self,
        prompt: str,
        system: str | None = None,
    ) -> Iterator[str]:
        """Stream *prompt* response as an iterator of text chunks.

        OpenAI-dialect endpoints (openai, google, openrouter, venice) stream
        natively through the SDK. Everything else falls back to a single
        blocking ``chat()`` that yields the whole text in one chunk, so callers
        get a uniform interface regardless of backend.

        The conversation history is updated after the full response has been
        collected (matching ``chat()``).

        Yields
        ------
        str
            Incremental text chunks, or the full response as one chunk on a
            non-streaming backend.
        """
        backend = self._ensure_backend()
        from .backends import OpenAIBackend

        if isinstance(backend, OpenAIBackend):
            yield from self._stream_openai_dialect(backend, prompt, system)
        else:
            resp = self.chat(prompt, system)
            yield resp.text

    def _stream_openai_dialect(
        self,
        backend: Any,
        prompt: str,
        system: str | None,
    ) -> Iterator[str]:
        """Stream via the SDK, encoding the request through ``_build_request``.

        This used to hand-roll ``chat.completions.create(model=..., messages=...)``
        in two near-identical copies. That is a second encode path, and it had
        already drifted: streamed calls silently dropped ``routing``,
        ``reasoning_effort``, profile alias expansion and the tool schema,
        because none of those existed in the hand-built payload. Same defect
        class as the three retry loops the backend refactor deleted, so the
        builder is now the only thing that shapes a request.

        ``tools_override=[]`` keeps this text-only: the caller consumes
        ``delta.content`` and never reassembles tool calls, and hand-rebuilding
        ``tool_use`` blocks from partial JSON is precisely where ad-hoc
        streaming implementations break.
        """
        self._messages.append({"role": "user", "content": prompt})
        kwargs = backend._build_request(
            self._messages,
            self._effective_system(system),
            tools_override=[],
        )
        kwargs["stream"] = True

        collected: list[str] = []
        t0 = time.monotonic()
        try:
            with backend.client.chat.completions.create(**kwargs) as stream_resp:
                for chunk in stream_resp:
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if delta and delta.content:
                        collected.append(delta.content)
                        yield delta.content
        except Exception as exc:
            emit_api_error(
                getattr(self, "tracer", None), exc, time.monotonic() - t0, "client.stream", **config_ids(getattr(backend, "config", None))
            )
            # Drop the unanswered user turn so a failed stream does not leave
            # the history in a state where an assistant reply is missing.
            if self._messages and self._messages[-1]["role"] == "user":
                self._messages.pop()
            raise
        # Text-only SDK stream: chunks carry no usage, so the record counts the
        # call and its latency with zero tokens/cost rather than omitting it.
        # Only examples/ryu_chat.py reaches RyuClient.stream; the agent loop,
        # subagents and TUI streaming go through Backend.stream_message, whose
        # final message carries real usage, so stream_options is not worth wiring.
        emit_api_call(getattr(self, "tracer", None), {"stop_reason": "end_turn"}, time.monotonic() - t0, "client.stream")

        self._messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "".join(collected)}],
            }
        )

    def reset(self) -> None:
        """Clear the conversation history.

        After calling ``reset()`` the next ``chat()`` / ``stream()`` call starts
        a brand-new conversation with no prior context.
        """
        self._messages = []

    def reconfigure(self, **kwargs: Any) -> None:
        """Mutate settings and hot-swap the backend.

        Applies *kwargs* as Settings overrides and immediately destroys the
        cached backend so the next call constructs a fresh one with the new
        configuration.  Conversation history is preserved.

        Parameters
        ----------
        **kwargs :
            Any Settings field name → new value.  Unknown keys are ignored.
        """
        self._settings = self._settings.merge(kwargs)
        self._backend = None
        log.debug("RyuClient reconfigured: %r", self._settings)

    def __enter__(self) -> RyuClient:
        return self

    def __exit__(
        self,
        exc_type: type | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        return None

    def __repr__(self) -> str:
        turns = len([m for m in self._messages if m.get("role") == "user"])
        backend_status = "initialised" if self._backend is not None else "lazy"
        return (
            f"RyuClient("
            f"backend={self._settings.backend!r}, "
            f"model={self._settings.model!r}, "
            f"turns={turns}, "
            f"backend_status={backend_status!r})"
        )
