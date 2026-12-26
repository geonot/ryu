"""Backend implementations: two classes, five profiles, two dialects.

The layer used to be six classes (OpenRouter, Google, Compat, Bedrock,
AnthropicAWS, ClaudeCode) plus a 16-row provider table, because "provider"
meant three unrelated things: a Bedrock model-ID vendor prefix, a compat
endpoint selector, and an Anthropic credential mode. See ``docs/backends.md``.

Now:

* ``OpenAIBackend``    -- one class, four profiles (openai, google,
  openrouter, venice). They differ only in base_url, credential source and
  optional features, which are data (:mod:`ryu_ai.profiles`).
* ``AnthropicBackend`` -- one class, two credential modes (metered API key,
  Claude Pro/Max subscription OAuth), selected by ``profile.auth``.

Wire formats live in :mod:`ryu_ai.dialects` as pure encode/decode; retry and
backoff live in :mod:`ryu_ai.policy`. This module owns credentials, transport
and the request lifecycle only.

The legacy class names remain as thin constructors so callers and tests that
name them keep working; they carry no logic of their own.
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

from .config import ANTHROPIC_AWS_PRICING, MODEL_ALIASES, Config
from .dialects.anthropic import AnthropicDialect
from .dialects.openai import OpenAIDialect
from .ir import (
    STATUS_MESSAGE_KEY,
    SystemPrompt,
    drop_empty_text_blocks,
    sanitize_tool_pairs,
    strip_internal_keys,
)
from .models import get_openrouter_registry
from .policy import RETRYABLE_STATUS, RetryPolicy

log = logging.getLogger("ryu")

# Re-exported: core/client/tests import the sanitizers from here historically.
__all__ = [
    "Backend",
    "OpenAIBackend",
    "AnthropicBackend",
    "OpenRouterBackend",
    "GoogleBackend",
    "CompatBackend",
    "AnthropicAWSBackend",
    "ClaudeCodeBackend",
    "create_backend",
    "STATUS_MESSAGE_KEY",
    "strip_internal_keys",
    "drop_empty_text_blocks",
    "sanitize_tool_pairs",
]

class Backend(ABC):
    """Abstract backend that speaks Anthropic message format internally."""

    config: Config

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Provider identity (``"anthropic"``, ``"openrouter"``...) that core and the wizard branch on."""

    def _cache_enabled(self) -> bool:
        """Whether prompt-cache breakpoints should be emitted.

        Controlled by ``config.prompt_cache`` (default on). It is the kill
        switch for providers/models that reject cache markers, and it is what
        ``/context`` and ``workspace._PROJECT_SETTINGS`` both promise the
        operator can set — so it must exist for the value to mean anything.
        """
        return bool(getattr(self.config, "prompt_cache", True))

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

    def supports_thinking(self) -> bool:
        """Whether ``thinking_budget_tokens`` actually reaches the wire.

        Exists so ``/think`` can report the truth instead of inferring support
        from a backend *name* -- which is how the default Claude backend came
        to report "not supported; setting is recorded but inert" while the
        setting was in fact inert on every backend.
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





class OpenAIBackend(Backend):
    """Any OpenAI chat-completions endpoint: openai, google, openrouter, venice.

    One class instead of four, because the only real differences are the base
    URL, the credential env var, the default model and which optional features
    the endpoint offers -- all declared in :mod:`ryu_ai.profiles`.

    ``google`` used to be a 160-line class. Google publishes an
    OpenAI-compatible endpoint, it already called the shared format helpers,
    and its only extra behaviour was rotating through a list of API keys. With
    that removed it was a ``base_url`` and an env var.
    """

    supports_tools = True
    dialect = OpenAIDialect()
    policy = RetryPolicy(label="openai")

    def __init__(self, config: Config, profile: Any = None):
        from .profiles import CATALOG, PROFILES, get_profile, with_base_url

        self.config = config
        self.profile = profile or get_profile(config.backend) or get_profile(config.provider) or PROFILES["openai"]
        # ``base_url`` re-points the chosen backend rather than introducing a
        # backend per gateway: the backend still decides dialect + credential
        # shape, the URL decides where it goes.
        custom_url = (getattr(config, "base_url", "") or "").strip()
        if custom_url:
            self.profile = with_base_url(self.profile, custom_url)
        self.policy = RetryPolicy(label=self.profile.name)

        try:
            import openai as _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for this backend.\nInstall it with: pip install openai"
            ) from None
        self._openai = _openai

        api_key = self._find_key()
        # Only demand a key for endpoints whose credential shape we know. A
        # custom base_url sets needs_key=False: refusing to start with "No API
        # key for backend 'venice'" would name the wrong thing, since the
        # request is not going to Venice. A key that IS configured is still
        # sent, so a keyed gateway works; a missing one surfaces as a 401.
        if self.profile.needs_key and not api_key:
            env_hint = f"Set ${self.profile.env_var}, or " if self.profile.env_var else "Set "
            raise ValueError(
                f"No API key for backend '{self.profile.name}'.\n"
                f"{env_hint}'compat_api_keys: {{{self.profile.name}: ...}}' in ~/.ryu/config.yml."
            )

        headers: dict[str, str] = {}
        if self.profile.name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/geonot/ryu"
            headers["X-Title"] = "ryu"

        self.client = _openai.OpenAI(
            api_key=api_key or "not-needed",
            base_url=self.profile.base_url,
            default_headers=headers or None,
            max_retries=0,
            timeout=httpx.Timeout(
                connect=config.api_connect_timeout,
                read=config.api_read_timeout,
                write=config.api_write_timeout,
                pool=30.0,
            ),
        )

        if not config.model:
            config.model = self.profile.default_model
        config.model = self.profile.aliases.get(str(config.model).strip().lower(), config.model)
        if self.profile.aliases:
            # Per-profile, not global: the old ``MODEL_ALIASES["compat"].update()``
            # leaked one provider's aliases into every other provider, so
            # ``/model uncensored`` resolved to a Venice ID on Moonshot.
            MODEL_ALIASES.setdefault(self.profile.name, {}).update(self.profile.aliases)

        # A live catalogue is a component, not a reason to own a class. Only
        # OpenRouter serves one today; any profile may add it.
        self.registry = None
        if self.profile.has(CATALOG):
            self.registry = get_openrouter_registry()
            self.registry.load()
            if self.registry.aliases:
                MODEL_ALIASES["openrouter"] = dict(self.registry.aliases)

    # -- credentials -----------------------------------------------------

    def _find_key(self) -> str:
        """Key lookup: per-backend config map -> dedicated field -> env."""
        keys = getattr(self.config, "compat_api_keys", None) or {}
        if isinstance(keys, dict):
            for candidate in (self.profile.name, self.profile.env_var):
                val = keys.get(candidate)
                if val:
                    return str(val)
        dedicated = {
            "openrouter": getattr(self.config, "openrouter_api_key", ""),
            "google": getattr(self.config, "google_api_key", ""),
            "openai": getattr(self.config, "openai_api_key", ""),
            "venice": getattr(self.config, "venice_api_key", ""),
        }.get(self.profile.name, "")
        if dedicated:
            return str(dedicated)
        if self.profile.env_var:
            return os.environ.get(self.profile.env_var, "")
        return ""

    # -- identity --------------------------------------------------------

    @property
    def backend_name(self) -> str:
        return self.profile.name

    def build_model_id(self) -> str:
        return f"{self.profile.name}:{self.resolve_model()}"

    def resolve_model(self, model: str | None = None) -> str:
        """The model id that actually goes on the wire.

        One entry point so no surface can disagree about the model: the raw
        ``config.model`` used to be sent by ``_build_request`` while
        ``build_model_id`` reported a namespaced id, and an alias set after
        construction (via ``/model``) was never resolved at all -- the alias
        string reached the provider and came back as a 404.
        """
        raw = str(self.config.model if model is None else model).strip()
        if not raw:
            return getattr(self.profile, "default_model", "") or raw
        name = getattr(self.profile, "name", "") or ""
        aliases = dict(getattr(self.profile, "aliases", None) or {})
        aliases.update(MODEL_ALIASES.get(name, None) or {})
        return aliases.get(raw.lower(), raw)

    # -- send ------------------------------------------------------------

    def _build_request(
        self,
        messages: list[dict[str, Any]],
        system: Any,
        tools_override: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        from .profiles import CACHE_MARKERS, ROUTING

        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        # Routing is gated on the profile, not on the name: a config that still
        # carries a routing: block must not leak an unknown ``provider`` object
        # to an endpoint that would reject it (or silently mis-bill for it).
        routing = getattr(self.config, "routing", None) or None
        if routing and not self.profile.has(ROUTING):
            routing = None
        return self.dialect.encode(
            messages,
            system,
            tools_cfg,
            model=self.resolve_model(),
            max_tokens=self.config.max_tokens,
            reasoning_effort=getattr(self.config, "reasoning_effort", "") or "",
            wants_tools=self.supports_tools,
            routing=routing,
            cache_markers=self._cache_enabled() and self.profile.has(CACHE_MARKERS),
        )

    def _classify(self, exc: BaseException, attempt: int) -> str:
        if isinstance(exc, self._openai.RateLimitError):
            return "retry"
        if isinstance(exc, self._openai.APIStatusError):
            return "retry" if exc.status_code in RETRYABLE_STATUS else "raise"
        if isinstance(exc, (self._openai.APIConnectionError, self._openai.APITimeoutError)):
            return "retry"
        return "raise"

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.policy.run(
            lambda _n: self.dialect.decode(
                self.client.chat.completions.create(**self._build_request(messages, system, tools_override))
            ),
            classify=self._classify,
        )

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        """tiktoken when installed, else the char heuristic.

        ``cl100k_base`` is GPT-4's tokenizer while these endpoints proxy
        Llama/Qwen/DeepSeek/Gemini, so this stays an approximation -- but a
        better calibrated one: it corrects roughly +16% over-counting on
        JSON payloads and, more importantly, ~18% under-counting on source
        code and ~47% on CJK. Under-counting is the dangerous direction; it
        causes real context overflow rather than premature eviction.
        """
        return self.count_tokens_local(messages)


class AnthropicBackend(Backend):
    """Anthropic's Messages API, in either credential mode.

    ``profile.auth`` decides billing and auth shape:

    * ``api_key``      -- ``x-api-key``, metered, priced per token.
    * ``subscription`` -- ``Authorization: Bearer <oauth>``, billed against the
      plan's usage window. Requires the Claude Code identity block, so the API
      accepts a third-party client at all.

    Both share the same wire format, cache-breakpoint placement and request
    lifecycle; only the credential, the identity prefix and the cost model
    differ. Splitting them into two classes duplicated all of that.
    """

    supports_tools = True
    IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."
    OAUTH_BETA = "oauth-2025-04-20"
    MAX_RATE_LIMIT_WAIT = 120
    dialect = AnthropicDialect()
    #: Credential strategy; overridden in __init__. Declared at class level so
    #: methods that consult it are safe on partially-constructed instances.
    auth = "api_key"
    policy = RetryPolicy(label="anthropic")

    @staticmethod
    def _import_anthropic(label: str = "anthropic") -> Any:
        """Import the optional SDK, with an install hint.

        Kept as a static seam so tests can substitute it without the package.
        """
        try:
            import anthropic as _anthropic
        except ImportError:
            raise ImportError(
                f"The 'anthropic' package is required for the {label} backend.\n"
                "Install it with: pip install anthropic"
            ) from None
        return _anthropic

    def __init__(self, config: Config, profile: Any = None, auth: str = ""):
        from .dialects.anthropic import AnthropicDialect as _AD
        from .profiles import get_profile

        self.config = config
        self.profile = profile or get_profile("anthropic")
        self.auth = auth or getattr(self.profile, "auth", "") or "api_key"
        if self.dialect is None:
            self.dialect = _AD()
        self.policy = RetryPolicy(label="anthropic")

        self._anthropic = self._import_anthropic("anthropic")

        if self.auth == "subscription":
            self._init_subscription()
        else:
            self._init_api_key()

    # -- construction ----------------------------------------------------

    def _init_api_key(self) -> None:
        api_key = self.config.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError(
                "Anthropic API key not configured.\n"
                "Set 'anthropic_api_key' in ~/.ryu/config.yml or export ANTHROPIC_API_KEY.\n"
                "To use a Claude Pro/Max subscription instead, set auth: subscription."
            )
        headers: dict[str, str] = {}
        workspace_id = self.config.anthropic_workspace_id or os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
        if workspace_id:
            headers["anthropic-workspace-id"] = workspace_id
        self._workspace_id = workspace_id
        self.client = self._anthropic.Anthropic(
            api_key=api_key,
            default_headers=headers or None,
            max_retries=0,
            timeout=self._timeout(),
        )

    def _init_subscription(self) -> None:
        from .claude_code_auth import ClaudeCodeAuthError, ClaudeCodeCredentials, load_credentials

        self._write_back = bool(getattr(self.config, "claude_code_write_credentials", True))
        raw_path = getattr(self.config, "claude_code_credentials_path", "") or ""
        self._creds_path = Path(raw_path).expanduser() if raw_path else None
        self._auth_error: str | None = None

        try:
            self._creds = load_credentials(
                token_override=getattr(self.config, "claude_code_oauth_token", "") or "",
                path=self._creds_path,
            )
        except ClaudeCodeAuthError as e:
            self._auth_error = str(e)
            self._creds = ClaudeCodeCredentials(access_token="", source="missing", path=self._creds_path)
            log.warning("anthropic subscription unusable until credentials are configured: %s", e)
            self._build_client()
            return

        if self._creds.scopes and "user:inference" not in self._creds.scopes:
            raise ValueError(
                "The Claude credentials found do not carry the 'user:inference' scope "
                f"(scopes: {', '.join(self._creds.scopes)}).\n"
                "Re-authenticate with `claude` to obtain inference access."
            )
        log.info("anthropic subscription authenticated (%s)", self._creds.describe())
        self._build_client()

    def _timeout(self) -> Any:
        return httpx.Timeout(
            connect=self.config.api_connect_timeout,
            read=self.config.api_read_timeout,
            write=self.config.api_write_timeout,
            pool=30.0,
        )

    def _build_client(self) -> None:
        """(Re)construct the SDK client around the current access token.

        Passing ``auth_token`` explicitly also stops the SDK consulting
        ``ANTHROPIC_API_KEY`` -- sending both an API key and a bearer token is
        rejected by the API.
        """
        self.client = self._anthropic.Anthropic(
            auth_token=self._creds.access_token,
            default_headers={"anthropic-beta": self.OAUTH_BETA},
            max_retries=0,
            timeout=self._timeout(),
        )

    # -- identity --------------------------------------------------------

    @property
    def backend_name(self) -> str:
        return "anthropic"

    @property
    def subscription_type(self) -> str:
        return getattr(getattr(self, "_creds", None), "subscription_type", "")

    def supports_thinking(self) -> bool:
        """Extended thinking is wired for this backend (see ``_thinking_budget``)."""
        return True

    #: Tier aliases resolve per credential mode, because the plan and the
    #: metered API expose different model versions under the same name.
    #: Previously this was two backends with two tables, so switching between
    #: them changed the model while keeping the alias.
    _ALIAS_TABLE = {"api_key": "anthropic-aws", "subscription": "claude-code"}

    def resolve_model(self, model: str | None = None) -> str:
        """Resolve a tier alias against this credential mode's table.

        Exact-lookup only was two bugs at once: ``'Opus'``/``'opus '`` (what a
        user types) missed and reached the provider verbatim, and an alias
        belonging to the *other* credential mode -- ``opus`` while on a
        subscription, say -- 404'd instead of resolving. The primary table for
        this mode wins; the other mode's table is a fallback, so a name that is
        an alias in either mode never goes on the wire unresolved.
        """
        raw = str(self.config.model if model is None else model).strip()
        if not raw:
            return getattr(self.profile, "default_model", "") or raw
        primary = self._ALIAS_TABLE.get(self.auth, "anthropic-aws")
        for table_name in (primary, "claude-code", "anthropic-aws"):
            table = MODEL_ALIASES.get(table_name) or {}
            hit = table.get(raw) or table.get(raw.lower())
            if hit:
                return hit
        return raw

    def _resolve_model(self) -> str:
        return self.resolve_model()

    def build_model_id(self) -> str:
        return self.resolve_model()

    # -- credentials -----------------------------------------------------

    def _prepare_request(self) -> None:
        """Refresh the subscription access token when expired or close to it."""
        if self.auth != "subscription":
            return
        if not self._creds.access_token:
            raise RuntimeError(
                self._auth_error
                or "Claude credentials are not configured. Set `CLAUDE_CODE_OAUTH_TOKEN` "
                "or run `claude setup-token`."
            )
        if not self._creds.stale:
            return
        from .claude_code_auth import ClaudeCodeAuthError, ensure_fresh

        try:
            self._creds = ensure_fresh(self._creds, write_back=self._write_back, path=self._creds_path)
        except ClaudeCodeAuthError as e:
            raise RuntimeError(str(e)) from e
        self._build_client()

    def _recover_auth_error(self) -> bool:
        """``on_auth`` hook: re-read then refresh the credential.

        Called by the retry policy at most once per request, so the "already
        retried" flag this used to carry is gone -- the loop's attempt index
        owns that fact, and a per-backend copy of it had to be reset at every
        entry point (two resets, easy to miss when adding a third).
        """
        if self.auth != "subscription":
            return False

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
            log.warning("anthropic re-authentication failed: %s", e)
            return False
        self._build_client()
        return True

    # -- send ------------------------------------------------------------

    def _build_request(
        self,
        messages: list[dict[str, Any]],
        system: Any,
        tools_override: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        tools_cfg = tools_override if tools_override is not None else (getattr(self.config, "tools", []) or [])
        return self.dialect.encode(
            messages,
            system,
            tools_cfg,
            model=self._resolve_model(),
            max_tokens=self.config.max_tokens,
            cache_on=self._cache_enabled(),
            system_prefix=self.IDENTITY if self.auth == "subscription" else "",
            thinking_budget=self._thinking_budget(),
        )

    #: Anthropic's floor for an extended-thinking budget.
    MIN_THINKING_TOKENS = 1024

    def _thinking_budget(self) -> int:
        """Clamp the configured thinking budget to what the API will accept.

        ``/think`` has always recorded ``thinking_budget_tokens`` and nothing
        ever read it, so the setting was inert on every backend despite
        ``/think`` claiming it mapped to Anthropic ``budget_tokens``. It is
        read here -- the one place that knows both the budget and
        ``max_tokens``, which is what the clamp needs:

        * ``budget < max_tokens`` is required -- equal is rejected, and there
          would be no room left for the answer anyway;
        * ``budget >= 1024`` is required (the API's documented floor), unless
          the whole request is smaller than that, in which case thinking is
          simply left off rather than sending a payload guaranteed to 400.
        """
        budget = int(getattr(self.config, "thinking_budget_tokens", 0) or 0)
        if budget <= 0:
            return 0
        max_tokens = int(getattr(self.config, "max_tokens", 0) or 0)
        # Leave the model room to actually answer: half the output budget.
        ceiling = max_tokens // 2 if max_tokens else 0
        budget = min(budget, ceiling)
        if budget < self.MIN_THINKING_TOKENS:
            log.warning(
                "anthropic: thinking budget %d is below the %d-token minimum "
                "(max_tokens=%d); extended thinking left disabled",
                int(getattr(self.config, "thinking_budget_tokens", 0) or 0),
                self.MIN_THINKING_TOKENS,
                max_tokens,
            )
            return 0
        return budget

    def _classify(self, exc: BaseException, attempt: int) -> str:
        if isinstance(exc, self._anthropic.AuthenticationError):
            # Pure decision: "can this credential be recovered", not "recover
            # it". The refresh itself runs in on_auth, once, driven by the
            # policy's attempt index.
            return "auth" if self.auth == "subscription" else "raise"
        if isinstance(exc, self._anthropic.RateLimitError):
            return "retry" if self._should_retry_rate_limit(exc, attempt) else "raise"
        if isinstance(exc, self._anthropic.APIStatusError):
            # RETRYABLE_STATUS, not a local pair. This used to hardcode
            # (502, 503), so a 500 or a 529 "overloaded" aborted the turn here
            # while the identical code was retried on every OpenAI-dialect
            # backend -- the exact drift policy.py exists to prevent.
            return "retry" if exc.status_code in RETRYABLE_STATUS else "raise"
        if isinstance(exc, (self._anthropic.APIConnectionError, self._anthropic.APITimeoutError)):
            return "retry"
        return "raise"

    @staticmethod
    def _rate_limit_wait(exc: Any) -> float | None:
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
            plan = self.subscription_type or "subscription"
            raise RuntimeError(
                f"Claude {plan} usage limit reached -- resets at {resets_at} "
                f"(~{int(wait // 60)} min). Switch auth to api_key to continue on "
                "metered credit, or wait for the window to roll over."
            ) from exc
        return True

    def _to_ryu_response(self, resp: Any, model: str) -> dict[str, Any]:
        result = self.dialect.decode(resp, model)
        cache = result.pop("_cache", {})
        usage = result.get("usage")
        if usage:
            if self.auth == "subscription":
                # Usage is flat-rate: report counts, charge zero. Cache counts
                # still matter -- they decide how fast the window is consumed.
                result["cost"] = {
                    "model": model,
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "cache_read": cache.get("read", 0),
                    "cache_write": cache.get("write", 0),
                    "total_cost": 0.0,
                    "billing": f"claude-{self.subscription_type or 'subscription'}",
                }
            else:
                pricing_key = model.split("/")[-1]
                pricing = ANTHROPIC_AWS_PRICING.get(pricing_key, {})
                if pricing:
                    rates = {k: pricing.get(k, 0) / 1_000_000 for k in ("input", "output", "cache_read", "cache_write")}
                    input_cost = usage.get("input_tokens", 0) * rates["input"]
                    output_cost = usage.get("output_tokens", 0) * rates["output"]
                    read_cost = cache.get("read", 0) * rates["cache_read"]
                    write_cost = cache.get("write", 0) * rates["cache_write"]
                    result["cost"] = {
                        "model": model,
                        "input_tokens": usage.get("input_tokens", 0),
                        "output_tokens": usage.get("output_tokens", 0),
                        "cache_read": cache.get("read", 0),
                        "cache_write": cache.get("write", 0),
                        "input_cost": round(input_cost, 6),
                        "output_cost": round(output_cost, 6),
                        "cache_read_cost": round(read_cost, 6),
                        "cache_write_cost": round(write_cost, 6),
                        "total_cost": round(input_cost + output_cost + read_cost + write_cost, 6),
                        "input_rate_per_m": pricing.get("input", 0),
                        "output_rate_per_m": pricing.get("output", 0),
                    }
                else:
                    # No price entry: this used to return no ``cost`` key at
                    # all, which made ``_record_cost`` fall through to a flat
                    # $0.50/$1.50 estimate. For an Opus-class model that
                    # understates spend by 30-50x, silently, for as long as
                    # the model goes unpriced (a new Claude release, a vendor
                    # prefix we do not know). Say so instead of guessing.
                    log.warning(
                        "anthropic: no price entry for model %r — session cost for this reply is "
                        "NOT included; add it to ANTHROPIC_AWS_PRICING in ryu_ai/config.py",
                        pricing_key,
                    )
                    result["cost"] = {
                        "model": model,
                        "input_tokens": usage.get("input_tokens", 0),
                        "output_tokens": usage.get("output_tokens", 0),
                        "cache_read": cache.get("read", 0),
                        "cache_write": cache.get("write", 0),
                        "total_cost": 0.0,
                        "pricing_known": False,
                    }
        return result

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.policy.run(
            lambda _n: self._to_ryu_response(
                self.client.messages.create(**self._build_request(messages, system, tools_override)),
                self._resolve_model(),
            ),
            classify=self._classify,
            before=self._prepare_request,
            on_auth=self._recover_auth_error,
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
        """Stream via the SDK, then run the final message through the same
        decoder as the blocking path.

        Emitting only text deltas and decoding ``get_final_message()`` is what
        keeps tool_use/tool_result pairing intact across a streamed turn --
        reassembling tool blocks from partial JSON is where hand-rolled
        streaming implementations usually break.
        """
        if on_token is None:
            return self.send_message(messages, system, tools_override)

        def _attempt(_n: int) -> dict[str, Any]:
            kwargs = self._build_request(messages, system, tools_override)
            with self.client.messages.stream(**kwargs) as stream:
                for chunk in stream.text_stream:
                    if chunk:
                        on_token(chunk)
                final = stream.get_final_message()
            return self._to_ryu_response(final, kwargs["model"])

        return self.policy.run(
            _attempt,
            classify=self._classify,
            before=self._prepare_request,
            on_auth=self._recover_auth_error,
        )

    def count_tokens(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> int | None:
        """Accurate count via Anthropic's native endpoint; ``None`` on failure.

        Advisory only -- a token-count failure must never break the loop.
        """
        if not messages:
            return 0
        try:
            kwargs: dict[str, Any] = {
                "model": self._resolve_model(),
                "messages": strip_internal_keys(sanitize_tool_pairs(drop_empty_text_blocks(messages))),
            }
            prompt = SystemPrompt.coerce(system)
            if prompt.stable:
                kwargs["system"] = [{"type": "text", "text": prompt.stable}]
            tools_cfg = tools if tools is not None else (getattr(self.config, "tools", []) or [])
            if tools_cfg:
                kwargs["tools"] = tools_cfg
            resp = self.client.messages.count_tokens(**kwargs)
            return int(getattr(resp, "input_tokens", 0)) or None
        except Exception as e:  # noqa: BLE001 -- advisory only, never fatal
            log.debug("%s count_tokens unavailable, falling back: %s", self.backend_name, e)
            return None


# ---------------------------------------------------------------------------
# Legacy names
#
# Thin constructors. They exist so existing call sites and tests keep working;
# every one of them delegates to the two classes above.
# ---------------------------------------------------------------------------


class OpenRouterBackend(OpenAIBackend):
    """Deprecated alias: use ``OpenAIBackend`` with the openrouter profile."""

    def __init__(self, config: Config):
        from .profiles import get_profile

        super().__init__(config, get_profile("openrouter"))


class GoogleBackend(OpenAIBackend):
    """Deprecated alias: Google is an OpenAI-dialect profile."""

    def __init__(self, config: Config):
        from .profiles import get_profile

        super().__init__(config, get_profile("google"))


class CompatBackend(OpenAIBackend):
    """Deprecated alias: resolve a legacy compat provider name to a profile."""

    def __init__(self, config: Config):
        from .profiles import get_endpoint, get_profile

        raw = (getattr(config, "provider", "") or "").strip().lower()
        if not raw:
            # ``backend: compat`` with no provider was the old "default compat
            # endpoint". ``backend: moonshot`` is the new spelling, and there
            # the name lives in ``backend``, not ``provider``.
            candidate = (getattr(config, "backend", "") or "").strip().lower()
            raw = candidate if candidate not in ("compat", "openai-compat", "oai") else "venice"
        name = raw or "venice"

        # Do NOT map legacy vendors onto a different live endpoint: sending
        # a Kimi model to Venice's base_url fails at best and bills the wrong
        # account at worst. Resolve the real endpoint, or use its base_url.
        profile = get_profile(name) or get_endpoint(name)

        if profile is None:
            raise ValueError(
                f"Unknown backend/provider '{name}'. Available backends: openai, google, "
                "openrouter, venice, anthropic, codex."
            )
        super().__init__(config, profile)


class AnthropicAWSBackend(AnthropicBackend):
    """Deprecated alias: the anthropic backend with api_key auth.

    The name is historical -- nothing about it involves AWS. It predates the
    profile split, when Bedrock was the primary path and this was the
    "direct API" alternative.
    """

    def __init__(self, config: Config):
        super().__init__(config, auth="api_key")


class ClaudeCodeBackend(AnthropicBackend):
    """Deprecated alias: the anthropic backend with subscription auth."""

    def __init__(self, config: Config):
        super().__init__(config, auth="subscription")


def create_backend(config: Config) -> Backend:
    """Construct the backend named by ``config.backend``."""
    from .profiles import get_profile

    name = (config.backend or "").lower().strip()
    if name in ("bedrock", "aws"):
        raise ValueError(
            "The 'bedrock' backend has been removed. Supported backends: "
            "openai, google, openrouter, venice, anthropic, codex."
        )
    if name in ("anthropic-aws", "anthropic_aws", "claude-code", "claude_code", "claude", "cc"):
        return AnthropicBackend(config, auth="subscription" if "claude" in name or "cc" in name else "api_key")
    if name in ("compat", "openai-compat", "oai"):
        return CompatBackend(config)
    profile = get_profile(name)
    if profile is None:
        # Legacy endpoint names (moonshot, groq, ollama, vllm, ...) still
        # resolve so an existing config keeps working. The resolved profile is
        # passed explicitly -- going through CompatBackend would re-derive the
        # name from ``config.provider``, which is empty when the name came from
        # ``backend:`` and would silently land on Venice.
        from .profiles import BACKEND_NAMES, get_endpoint

        legacy = get_endpoint(name)
        if legacy is not None and legacy.name not in BACKEND_NAMES:
            return OpenAIBackend(config, legacy)
        raise ValueError(f"Unknown backend '{config.backend}'. Available: {', '.join(BACKEND_NAMES)}")
    if profile.dialect == "codex":
        from .codex_backend import CodexBackend

        return CodexBackend(config)
    if profile.dialect == "anthropic":
        # ``config.auth`` must be honoured here. AnthropicBackend falls back to
        # ``profile.auth`` (hardcoded "api_key") when not given one, so a
        # subscription config was silently treated as metered -- which picks the
        # wrong alias table and resolves ``opus`` to the API-key generation.
        return AnthropicBackend(config, profile, auth=(config.auth or ""))
    return OpenAIBackend(config, profile)


def _openai_format_messages(messages, system=None):
    """Deprecated: use :meth:`OpenAIDialect.encode_messages`."""
    return OpenAIDialect.encode_messages(messages, system)


def _openai_format_tools(tools):
    """Deprecated: use :meth:`OpenAIDialect.encode_tools`."""
    return OpenAIDialect.encode_tools(tools)


def _openai_format_response(resp):
    """Deprecated: use :meth:`OpenAIDialect.decode`."""
    return OpenAIDialect.decode(resp)
