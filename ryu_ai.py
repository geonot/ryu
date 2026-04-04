
from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import re as _re
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List

import httpx
import yaml

log = logging.getLogger("ryu")


# Patterns considered dangerous for shell execution
_DANGEROUS_COMMAND_PATTERNS: list[str] = [
    r"\brm\s+-[^\s]*r[^\s]*f",      # rm -rf variants
    r"\brm\s+-[^\s]*f[^\s]*r",      # rm -fr variants
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r":(){ :|:& };:",                 # fork bomb
    r"> /dev/sd[a-z]",
    r"\bchmod\s+-R\s+777\s+/\s*$",
    r"\bchown\s+-R\s+.*\s+/\s*$",
]

# ── Google backend model aliases ──────────────────────────────────────
_GOOGLE_ALIASES: dict[str, str] = {
    "gemini": "gemini-2.0-pro",
    "gemini-pro": "gemini-1.5-pro",
    "gemini-flash": "gemini-1.5-flash",
    "gemini-2": "gemini-2.0-pro",
    "gemini-3": "gemini-3.1-pro-preview",
}

# ── Backend registry: model short-name → technical name per backend ──
_EXE_DEV_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4-20250514",
    "haiku": "claude-3-5-haiku-20241022",
}

# Hardcoded fallback aliases for openrouter (used when live fetch fails)
_OPENROUTER_FALLBACK_ALIASES: dict[str, str] = {
    "opus": "anthropic/claude-opus-4-6",
    "sonnet": "anthropic/claude-sonnet-4-20250514",
    "haiku": "anthropic/claude-3.5-haiku",
    "gpt4o": "openai/gpt-4o",
    "deepseek": "deepseek/deepseek-chat-v3-0324",
    "r1": "deepseek/deepseek-r1",
}

MODEL_ALIASES: dict[str, dict[str, str]] = {
    "exe.dev": _EXE_DEV_ALIASES,
    "google": _GOOGLE_ALIASES,
    "openrouter": dict(_OPENROUTER_FALLBACK_ALIASES),
}

BACKEND_NAMES = list(MODEL_ALIASES.keys())


@dataclass
class OpenRouterModel:
    """Metadata for a single OpenRouter model."""
    id: str
    name: str
    context_length: int = 0
    max_completion_tokens: int = 0
    prompt_price: float = 0.0   # $/token
    completion_price: float = 0.0
    modality: str = "text->text"
    supports_tools: bool = False


class OpenRouterModelRegistry:
    """Fetches, caches, and indexes the OpenRouter model catalogue.

    Cache lives at ``~/.ryu/openrouter_models.json`` with a 24-hour TTL.
    """
    CACHE_FILE = Path.home() / ".ryu" / "openrouter_models.json"
    CACHE_TTL = 86400  # 24 hours in seconds
    API_URL = "https://openrouter.ai/api/v1/models"

    # Preferred aliases – (short_name, exact_id_or_prefix)
    # If the value matches an exact model id, use it directly.
    # Otherwise treat as a prefix and pick the shortest matching id (base model).
    _PREFERRED_ALIASES: list[tuple[str, str]] = [
        ("opus", "anthropic/claude-opus-4.6"),
        ("opus4.5", "anthropic/claude-opus-4.5"),
        ("sonnet", "anthropic/claude-sonnet-4.5"),
        ("sonnet4", "anthropic/claude-sonnet-4"),
        ("haiku", "anthropic/claude-haiku-4.5"),
        ("gpt4o", "openai/gpt-4o"),
        ("gpt4.1", "openai/gpt-4.1"),
        ("o3", "openai/o3"),
        ("o4-mini", "openai/o4-mini"),
        ("gemini", "google/gemini-2.5-pro"),
        ("deepseek", "deepseek/deepseek-chat"),
        ("r1", "deepseek/deepseek-r1"),
    ]

    def __init__(self) -> None:
        self.models: dict[str, OpenRouterModel] = {}
        self.aliases: dict[str, str] = {}        # short_name → model id
        self._loaded = False

    # ── public API ────────────────────────────────────────────────────
    def load(self) -> None:
        """Load from cache or fetch from API.  Safe to call multiple times."""
        if self._loaded:
            return
        raw = self._read_cache()
        if raw is None:
            raw = self._fetch()
            if raw is not None:
                self._write_cache(raw)
        if raw:
            self._parse(raw)
            self._build_aliases()
        else:
            # Fallback to hardcoded aliases
            self.aliases = dict(_OPENROUTER_FALLBACK_ALIASES)
        self._loaded = True

    def refresh(self) -> str:
        """Force-refresh from API, bypassing cache."""
        raw = self._fetch()
        if raw is None:
            return "Failed to fetch models from OpenRouter."
        self._write_cache(raw)
        self._parse(raw)
        self._build_aliases()
        # Also update the global alias table
        MODEL_ALIASES["openrouter"] = dict(self.aliases)
        return f"Refreshed: {len(self.models)} models, {len(self.aliases)} aliases."

    def get(self, model_id: str) -> OpenRouterModel | None:
        return self.models.get(model_id)

    def search(self, query: str) -> list[OpenRouterModel]:
        """Substring search across model id and name."""
        q = query.lower()
        return [
            m for m in self.models.values()
            if q in m.id.lower() or q in m.name.lower()
        ]

    def free_models(self) -> list[OpenRouterModel]:
        """Return models with zero prompt+completion pricing."""
        return sorted(
            [m for m in self.models.values()
             if m.prompt_price == 0 and m.completion_price == 0],
            key=lambda m: (-m.context_length, m.id),
        )

    def by_price(self, limit: int = 30) -> list[OpenRouterModel]:
        """Return non-free models sorted by prompt price (cheapest first)."""
        paid = [m for m in self.models.values() if m.prompt_price > 0]
        return sorted(paid, key=lambda m: (m.prompt_price, m.completion_price))[:limit]

    def top_by(self, category: str, limit: int = 15) -> list[OpenRouterModel]:
        """Return top models by a category.

        Categories:
          context  – largest context window
          output   – largest max output tokens
          tools    – tool-capable models sorted by cheapest
          cheap    – cheapest non-free models (alias for by_price)
          new      – most recently created
        """
        cat = category.lower().strip()
        pool = [m for m in self.models.values() if m.prompt_price >= 0]  # exclude sentinels
        if cat == "context":
            return sorted(pool, key=lambda m: -m.context_length)[:limit]
        elif cat == "output":
            return sorted(pool, key=lambda m: -m.max_completion_tokens)[:limit]
        elif cat == "tools":
            with_tools = [m for m in pool if m.supports_tools]
            return sorted(with_tools, key=lambda m: (m.prompt_price, m.id))[:limit]
        elif cat in ("cheap", "cheapest", "price"):
            return self.by_price(limit)
        elif cat in ("new", "newest", "recent"):
            return pool[:limit]  # API returns newest first
        return []

    # ── cache I/O ─────────────────────────────────────────────────────
    def _read_cache(self) -> list[dict] | None:
        if not self.CACHE_FILE.exists():
            return None
        try:
            data = json.loads(self.CACHE_FILE.read_text())
            ts = data.get("fetched_at", 0)
            if time.time() - ts > self.CACHE_TTL:
                return None  # stale
            return data.get("models", [])
        except Exception:
            return None

    def _write_cache(self, raw: list[dict]) -> None:
        try:
            self.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            payload = {"fetched_at": int(time.time()), "models": raw}
            self.CACHE_FILE.write_text(json.dumps(payload))
        except Exception as e:
            log.warning("Failed to write OpenRouter model cache: %s", e)

    # ── API fetch ─────────────────────────────────────────────────────
    def _fetch(self) -> list[dict] | None:
        try:
            resp = httpx.get(self.API_URL, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("data", [])
            log.warning("OpenRouter models API returned %d", resp.status_code)
        except Exception as e:
            log.warning("Failed to fetch OpenRouter models: %s", e)
        return None

    # ── parsing ───────────────────────────────────────────────────────
    def _parse(self, raw: list[dict]) -> None:
        self.models.clear()
        for m in raw:
            mid = m.get("id", "")
            if not mid:
                continue
            pricing = m.get("pricing", {})
            top = m.get("top_provider", {}) or {}
            supported = m.get("supported_parameters") or []
            arch = m.get("architecture", {}) or {}
            self.models[mid] = OpenRouterModel(
                id=mid,
                name=m.get("name", mid),
                context_length=m.get("context_length", 0) or 0,
                max_completion_tokens=top.get("max_completion_tokens", 0) or 0,
                prompt_price=float(pricing.get("prompt", 0) or 0),
                completion_price=float(pricing.get("completion", 0) or 0),
                modality=arch.get("modality", "text->text"),
                supports_tools="tools" in supported,
            )

    def _build_aliases(self) -> None:
        """Build short-name aliases from the fetched model list."""
        aliases: dict[str, str] = {}
        used_ids: set[str] = set()

        for short, prefix in self._PREFERRED_ALIASES:
            # Exact match first
            if prefix in self.models and prefix not in used_ids:
                aliases[short] = prefix
                used_ids.add(prefix)
                continue
            # Prefix match – prefer shortest id (base model), then highest context
            candidates = [
                m for m in self.models.values()
                if m.id.startswith(prefix)
                and ":" not in m.id  # skip variants like :thinking, :free, :extended
                and m.id not in used_ids
            ]
            if candidates:
                best = min(candidates, key=lambda c: (len(c.id), -c.context_length))
                aliases[short] = best.id
                used_ids.add(best.id)

        self.aliases = aliases

    def format_model_line(self, model_id: str, is_active: bool = False) -> str:
        """Format a single model for display with metadata."""
        m = self.models.get(model_id)
        if not m:
            marker = " ← active" if is_active else ""
            return f"{model_id}{marker}"
        ctx_k = f"{m.context_length // 1000}k" if m.context_length else "?"
        out_k = f"{m.max_completion_tokens // 1000}k" if m.max_completion_tokens else "?"
        pin = m.prompt_price * 1_000_000
        pout = m.completion_price * 1_000_000
        price = f"${pin:.2f}/{pout:.2f}"
        tools = "T" if m.supports_tools else " "
        marker = " ← active" if is_active else ""
        return f"{m.id}  ctx:{ctx_k} out:{out_k} {price} [{tools}]{marker}"


# Singleton registry – loaded lazily when the openrouter backend is used
_openrouter_registry: OpenRouterModelRegistry | None = None


def get_openrouter_registry() -> OpenRouterModelRegistry:
    global _openrouter_registry
    if _openrouter_registry is None:
        _openrouter_registry = OpenRouterModelRegistry()
    return _openrouter_registry


@dataclass
class Config:
    proxy_subdomains: list[str] = field(default_factory=list)
    current_proxy_index: int = 0
    backend: str = "exe.dev"
    model: str = ""
    openrouter_api_key: str = ""
    google_api_key: str = ""
    aws_region: str = "us-east-1"
    max_tokens: int = 0
    max_context_token_count: int = 0
    max_response_token_count: int = 0
    max_compaction_token_count: int = 0
    data_root: Path = field(default_factory=lambda: Path.cwd() / ".ryu")
    system_prompt_template: str = ""
    planner_prompt_template: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    log_level: str = "WARNING"
    shell_timeout: int = 120
    api_read_timeout: float = 300.0
    api_connect_timeout: float = 30.0
    dangerous_commands: str = "warn"  # warn | block | allow

    def get_proxy_url(self) -> str:
        if not self.proxy_subdomains:
            raise ValueError("No proxy subdomains configured")
        subdomain = self.proxy_subdomains[self.current_proxy_index % len(self.proxy_subdomains)]
        return f"https://{subdomain}.exe.xyz:8080"

    def rotate_proxy(self) -> str:
        if not self.proxy_subdomains:
            raise ValueError("No proxy subdomains configured")
        self.current_proxy_index = (self.current_proxy_index + 1) % len(self.proxy_subdomains)
        return self.get_proxy_url()

    def get_context_dir(self) -> Path:
        return self.data_root / "context"

    def ensure_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.get_context_dir().mkdir(exist_ok=True)

    @classmethod
    def load(cls, project_config_path: Path | None = None) -> "Config":
        cfg = cls()
        
        user_config = Path.home() / ".ryu" / "config.yml"
        if not user_config.exists():
            raise FileNotFoundError(
                f"Required config file not found: {user_config}\n"
                "Please create ~/.ryu/config.yml with your configuration."
            )
        
        user_data = yaml.safe_load(user_config.read_text()) or {}
        for k, v in user_data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        
        project_config = project_config_path or (Path.cwd() / ".ryu" / "config.yml")
        if project_config.exists():
            project_data = yaml.safe_load(project_config.read_text()) or {}
            for k, v in project_data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        
        package_templates = Path(__file__).parent / "templates"
        system_template = package_templates / "system_prompt.txt"
        if system_template.exists():
            cfg.system_prompt_template = system_template.read_text()
        planner_template = package_templates / "planner_prompt.txt"
        if planner_template.exists():
            cfg.planner_prompt_template = planner_template.read_text()

        package_tools = Path(__file__).parent / "tools.json"
        if package_tools.exists():
            try:
                cfg.tools = json.loads(package_tools.read_text())
            except Exception:
                cfg.tools = []

        # Configure structured logging
        level = getattr(logging, cfg.log_level.upper(), logging.WARNING)
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        log.setLevel(level)

        return cfg


# ── Backend interface ──────────────────────────────────────────────────
class Backend(ABC):
    """Abstract backend that speaks Anthropic message format internally."""

    @abstractmethod
    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        """Send *messages* (Anthropic format) and return an Anthropic-shaped response dict."""
        ...

    def count_tokens_estimate(self, messages: list[dict[str, Any]]) -> int:
        text = json.dumps(messages)
        return int(len(text) / 4 * 1.1)

    @property
    @abstractmethod
    def backend_name(self) -> str: ...


# ── exe.dev proxy backend ─────────────────────────────────────────────
class ExeDevBackend(Backend):
    MAX_429_RETRIES_PER_SUBDOMAIN = 1
    MAX_402_RETRIES_PER_SUBDOMAIN = 1  # Treat 402 same as 429 for retry purposes
    MAX_503_RETRIES = 3
    RETRY_503_SLEEP = 30
    MAX_CONNECT_RETRIES = 3
    CONNECT_RETRY_BACKOFF = [2, 5, 10]  # seconds between connection retries

    def __init__(self, config: Config):
        self.config = config

    @property
    def backend_name(self) -> str:
        return "exe.dev"

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        tools = getattr(self.config, "tools", [])
        api_tools = [{k: v for k, v in t.items() if k != "composed"} for t in tools]
        payload = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "tools": api_tools,
            "messages": messages,
        }
        if system:
            payload["system"] = system

        num_subdomains = len(self.config.proxy_subdomains)
        max_429_total = num_subdomains * self.MAX_429_RETRIES_PER_SUBDOMAIN
        max_402_total = num_subdomains * self.MAX_402_RETRIES_PER_SUBDOMAIN  # Treat 402 same as 429 for retry purposes
        retries_429 = 0
        retries_402 = 0
        retries_503 = 0
        retries_connect = 0

        timeout = httpx.Timeout(connect=self.config.api_connect_timeout, read=self.config.api_read_timeout, write=30.0, pool=30.0)
        with httpx.Client(timeout=timeout) as client:
            while True:
                proxy_url = self.config.get_proxy_url()
                try:
                    resp = client.post(proxy_url, json=payload, headers={"Content-Type": "application/json"})
                except httpx.ConnectError as e:
                    retries_connect += 1
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        raise Exception(
                            f"Connection failed after {retries_connect} retries to {proxy_url}: {e}\n"
                            "Check that the proxy host is reachable and DNS resolves correctly."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    log.warning("Connection error to %s (%s), rotating to %s, sleeping %ds", proxy_url, e, new_url, sleep_time)
                    time.sleep(sleep_time)
                    continue
                except httpx.TimeoutException as e:
                    retries_connect += 1
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        timeout_type = type(e).__name__
                        raise Exception(
                            f"{timeout_type} after {retries_connect} retries to {proxy_url}: {e}\n"
                            "The server may be overloaded or unreachable."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    log.warning("Timeout to %s (%s), rotating to %s, sleeping %ds", proxy_url, type(e).__name__, new_url, sleep_time)
                    time.sleep(sleep_time)
                    continue
                except httpx.NetworkError as e:
                    retries_connect += 1
                    if retries_connect >= self.MAX_CONNECT_RETRIES:
                        raise Exception(
                            f"Network error after {retries_connect} retries to {proxy_url}: {e}\n"
                            "Check your network connection."
                        ) from e
                    sleep_time = self.CONNECT_RETRY_BACKOFF[min(retries_connect - 1, len(self.CONNECT_RETRY_BACKOFF) - 1)]
                    new_url = self.config.rotate_proxy()
                    log.warning("Network error to %s (%s), rotating to %s, sleeping %ds", proxy_url, e, new_url, sleep_time)
                    time.sleep(sleep_time)
                    continue

                # Reset connection retry counter on successful HTTP response
                retries_connect = 0

                if resp.status_code == 200:
                    #reset 429 and 402 retry counters on success
                    retries_429 = 0
                    retries_402 = 0
                    return resp.json()
                
                if resp.status_code == 429:
                    retries_429 += 1
                    if retries_429 >= max_429_total:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 429 after {retries_429} retries across all subdomains: {detail}")
                    old_url = proxy_url
                    new_url = self.config.rotate_proxy()
                    log.warning("429 from %s, rotating to %s", old_url, new_url)
                    continue
                
                if resp.status_code == 402:
                    retries_402 += 1
                    if retries_402 >= max_402_total:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 402 after {retries_402} retries across all subdomains: {detail}")
                    old_url = proxy_url
                    new_url = self.config.rotate_proxy()
                    log.warning("402 from %s, rotating to %s", old_url, new_url)
                    continue
                

                if resp.status_code == 503:
                    retries_503 += 1
                    if retries_503 >= self.MAX_503_RETRIES:
                        detail = resp.text[:500] if resp.text else "(empty)"
                        raise Exception(f"API error 503 after {retries_503} retries: {detail}")
                    log.warning("503 from %s, sleeping %ds", proxy_url, self.RETRY_503_SLEEP)
                    time.sleep(self.RETRY_503_SLEEP)
                    continue
                
                detail = resp.text[:500] if resp.text else "(empty)"
                raise Exception(f"API error {resp.status_code}: {detail}")


# ── OpenRouter backend (OpenAI SDK) ───────────────────────────────────
class OpenRouterBackend(Backend):
    """Talks to OpenRouter via the OpenAI Python SDK, converting between
    Anthropic message format (used internally by Ryu) and OpenAI chat format."""

    def __init__(self, config: Config):
        self.config = config
        try:
            import openai as _openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the OpenRouter backend.\n"
                "Install it with: pip install openai"
            )
        api_key = config.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OpenRouter API key not configured.\n"
                "Set 'openrouter_api_key' in ~/.ryu/config.yml or export OPENROUTER_API_KEY."
            )
        self.client = _openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=config.api_read_timeout,
        )
        # Load the model registry (from cache or API)
        self.registry = get_openrouter_registry()
        self.registry.load()
        # Update global alias table with live data
        if self.registry.aliases:
            MODEL_ALIASES["openrouter"] = dict(self.registry.aliases)

    @property
    def backend_name(self) -> str:
        return "openrouter"

    # ── public API ────────────────────────────────────────────────────
    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        oai_messages = self._to_openai_messages(messages, system)
        tools_cfg = getattr(self.config, "tools", []) or []
        oai_tools = self._to_openai_tools(tools_cfg)

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": oai_messages,
            "max_tokens": self.config.max_tokens,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools

        resp = self.client.chat.completions.create(**kwargs)
        return self._to_anthropic_response(resp)

    # ── message conversion: Anthropic → OpenAI ────────────────────────
    @staticmethod
    def _to_openai_messages(messages: list[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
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
                        out.append({
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": block.get("content", ""),
                        })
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
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts_a) if text_parts_a else None,
                }
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                out.append(oai_msg)

        return out

    # ── tool definition conversion: Anthropic → OpenAI ────────────────
    @staticmethod
    def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in tools:
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            })
        return out

    # ── response conversion: OpenAI → Anthropic ───────────────────────
    @staticmethod
    def _to_anthropic_response(resp: Any) -> dict[str, Any]:
        choice = resp.choices[0]
        message = choice.message

        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"type": "text", "text": message.content})
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    input_data = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, AttributeError):
                    input_data = {}
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": input_data,
                })

        _STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
        stop_reason = _STOP_MAP.get(choice.finish_reason, "end_turn")

        return {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }


class GoogleBackend(Backend):
    """Talks to Google Gemini API via the OpenAI SDK compatibility layer.

    Google provides an OpenAI-compatible endpoint at https://generativelanguage.googleapis.com/v1beta/
    which accepts OpenAI-style requests for Gemini models.

    Supports key rotation:
    - First checks GOOGLE_API_KEY / GEMINI_API_KEY env vars or google_api_key config
    - Falls back to ~/.gemini/valid.keys file (one key per line)
    - Rotates through keys on authentication errors"""

    def __init__(self, config: Config):
        self.config = config
        self._keys: list[str] = []
        self._current_key_index: int = 0
        self._failed_keys: set[int] = set()
        self._load_keys(config)
        if not self._keys:
            raise ValueError(
                "Google API key not configured.\n"
                "Set 'google_api_key' in ~/.ryu/config.yml, export GOOGLE_API_KEY or GEMINI_API_KEY,\n"
                "or create ~/.gemini/valid.keys with one API key per line."
            )
        try:
            import openai  # noqa: F401
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the Google backend.\n"
                "Install it with: pip install openai"
            )
        self._init_client()

    def _load_keys(self, config: Config) -> None:
        env_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if env_key:
            self._keys = [env_key]
            return
        if config.google_api_key:
            self._keys = [config.google_api_key]
            return
        keys_file = Path.home() / ".gemini" / "valid.keys"
        if keys_file.exists():
            with open(keys_file) as f:
                lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
            self._keys = lines

    def _init_client(self) -> None:
        import openai as _openai
        api_key = self._keys[self._current_key_index]
        self.client = _openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=self.config.api_read_timeout,
        )

    @property
    def backend_name(self) -> str:
        return "google"

    def send_message(self, messages: list[dict[str, Any]], system: str | None = None) -> dict[str, Any]:
        total_keys = len(self._keys)
        attempts = 0
        last_error: Exception | None = None

        while attempts < total_keys:
            try:
                return self._send_message_impl(messages, system)
            except Exception as e:
                last_error = e
                self._failed_keys.add(self._current_key_index)
                key_label = f"key #{self._current_key_index + 1}/{total_keys}"
                print(f"[GoogleBackend] {key_label} failed: {type(e).__name__}: {e}", file=sys.stderr)
                if self._failed_keys == set(range(total_keys)):
                    print(f"[GoogleBackend] All {total_keys} keys exhausted", file=sys.stderr)
                    raise
                self._rotate_key()
                attempts += 1

        raise last_error or RuntimeError("All API keys failed")

    def _send_message_impl(self, messages: list[dict[str, Any]], system: str | None) -> dict[str, Any]:
        gemini_messages = self._to_gemini_messages(messages, system)
        tools_cfg = getattr(self.config, "tools", []) or []
        gemini_tools = self._to_gemini_tools(tools_cfg)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": gemini_messages,
            "max_tokens": self.config.max_tokens,
        }
        if gemini_tools:
            kwargs["tools"] = gemini_tools
        resp = self.client.chat.completions.create(**kwargs)
        return self._to_anthropic_response(resp)

    def _rotate_key(self) -> None:
        self._current_key_index = (self._current_key_index + 1) % len(self._keys)
        while self._current_key_index in self._failed_keys:
            self._current_key_index = (self._current_key_index + 1) % len(self._keys)
        self._init_client()

    @staticmethod
    def _to_gemini_messages(messages: list[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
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
                        out.append({
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": block.get("content", ""),
                        })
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
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts_a) if text_parts_a else None,
                }
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                out.append(oai_msg)
        return out

    @staticmethod
    def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in tools:
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            })
        return out

    @staticmethod
    def _to_anthropic_response(resp: Any) -> dict[str, Any]:
        choice = resp.choices[0]
        message = choice.message
        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"type": "text", "text": message.content})
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    input_data = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, AttributeError):
                    input_data = {}
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": input_data,
                })
        _STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
        stop_reason = _STOP_MAP.get(choice.finish_reason, "end_turn")
        return {
            "content": content if content else [{"type": "text", "text": ""}],
            "stop_reason": stop_reason,
        }


# ── Backend factory ───────────────────────────────────────────────────
def create_backend(config: Config) -> Backend:
    name = config.backend.lower().strip()
    if name in ("exe.dev", "exe", "exedev"):
        return ExeDevBackend(config)
    elif name in ("openrouter", "or"):
        return OpenRouterBackend(config)
    elif name in ("google", "gemini"):
        return GoogleBackend(config)
    else:
        raise ValueError(f"Unknown backend '{config.backend}'. Available: {', '.join(BACKEND_NAMES)}")


# ── Smart context management ──────────────────────────────────────────

@dataclass
class ConversationTurn:
    """Metadata for a single user→assistant exchange including tool loops."""
    turn_id: int
    start_idx: int          # inclusive index into messages list
    end_idx: int            # exclusive index into messages list
    token_cost: int         # estimated tokens for this turn
    category: str           # instruction | tool_chain | file_read | error | compaction
    tool_names: list[str]
    summary: str
    file_paths: list[str] = field(default_factory=list)
    evicted: bool = False


class ContextManager:
    """Priority-based context eviction manager.

    Indexes conversation into logical *turns* (user instruction + all
    assistant/tool exchanges until the next user instruction). Each turn
    gets a priority score; the lowest-scoring turns are evicted first,
    replaced with compact placeholders that preserve conversation flow.
    """

    SOFT_THRESHOLD = 0.65   # fraction of available context – consider eviction
    HARD_THRESHOLD = 0.80   # fraction – aggressive eviction
    PROTECTED_TAIL = 4      # recent turns that are never auto-evicted

    def __init__(self, config: "Config", backend: Backend):
        self.config = config
        self.backend = backend
        self.turns: list[ConversationTurn] = []

    # ── turn indexing ─────────────────────────────────────────────────
    def index_turns(self, messages: list[dict[str, Any]]) -> list[ConversationTurn]:
        """Walk *messages* and build turn metadata."""
        self.turns = []
        if not messages:
            return self.turns

        turn_id = 0
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "")
            content = msg.get("content", [])

            if role == "user" and self._has_text(content):
                start = i
                j = i + 1
                while j < len(messages):
                    nxt = messages[j]
                    if nxt.get("role") == "user" and self._has_text(nxt.get("content", [])):
                        break
                    j += 1
                end = j

                turn_msgs = messages[start:end]
                token_cost = self.backend.count_tokens_estimate(turn_msgs)
                tool_names = self._extract_tool_names(turn_msgs)
                category = self._categorize(turn_msgs, tool_names)
                summary = self._make_summary(turn_msgs, tool_names)

                file_paths = self._extract_file_paths(turn_msgs)

                self.turns.append(ConversationTurn(
                    turn_id=turn_id,
                    start_idx=start,
                    end_idx=end,
                    token_cost=token_cost,
                    category=category,
                    tool_names=tool_names,
                    summary=summary,
                    file_paths=file_paths,
                ))
                turn_id += 1
                i = end
            else:
                i += 1

        return self.turns

    # ── priority scoring ──────────────────────────────────────────────
    def score_turn(self, turn: ConversationTurn) -> float:
        """Return 0.0 (evict first) … 1.0 (keep / protected)."""
        total = len(self.turns)

        if turn.turn_id == 0 or turn.turn_id >= total - self.PROTECTED_TAIL:
            return 1.0
        if turn.evicted:
            return 1.0

        _CATEGORY_BASE: dict[str, float] = {
            "compaction": 0.90,
            "instruction": 0.60,
            "tool_chain": 0.40,
            "file_read": 0.25,
            "error": 0.15,
        }
        base = _CATEGORY_BASE.get(turn.category, 0.40)

        if total > 1:
            position = turn.turn_id / (total - 1)
            recency = 0.25 * (position ** 1.5)
        else:
            recency = 0.25

        size_penalty = min(0.10, turn.token_cost / 50_000)

        return max(0.0, min(1.0, base + recency - size_penalty))

    def get_eviction_candidates(self) -> list[tuple[ConversationTurn, float]]:
        """Turns sorted by priority, lowest first."""
        scored = []
        for turn in self.turns:
            if turn.evicted:
                continue
            score = self.score_turn(turn)
            if score < 1.0:
                scored.append((turn, score))
        scored.sort(key=lambda x: x[1])
        return scored

    # ── eviction logic ────────────────────────────────────────────────
    def _available_tokens(self) -> int:
        return self.config.max_context_token_count - self.config.max_response_token_count

    def should_evict(self, messages: list[dict[str, Any]]) -> bool:
        current = self.backend.count_tokens_estimate(messages)
        return current > self._available_tokens() * self.SOFT_THRESHOLD

    def auto_evict(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Evict lowest-priority turns if over soft threshold.

        Returns ``(messages, tokens_freed)``.  *messages* is the same
        list reference when nothing changed, or a **new** list after eviction.
        """
        self.index_turns(messages)

        current = self.backend.count_tokens_estimate(messages)
        avail = self._available_tokens()

        if current <= avail * self.SOFT_THRESHOLD:
            return messages, 0

        target = int(avail * self.SOFT_THRESHOLD * 0.90)
        to_free = current - target
        if to_free <= 0:
            return messages, 0

        candidates = self.get_eviction_candidates()
        evict_ids: list[int] = []
        freed = 0
        for turn, _score in candidates:
            if freed >= to_free:
                break
            evict_ids.append(turn.turn_id)
            freed += turn.token_cost

        if not evict_ids:
            return messages, 0

        log.info("Auto-evicting %d turns to free ~%d tokens", len(evict_ids), freed)
        return self._do_evict(messages, evict_ids), freed

    def evict_specific(self, messages: list[dict[str, Any]], turn_ids: list[int]) -> tuple[list[dict[str, Any]], int]:
        """Evict specific turns by ID.  Returns ``(messages, tokens_freed)``."""
        self.index_turns(messages)
        valid: list[int] = []
        for tid in turn_ids:
            turn = next((t for t in self.turns if t.turn_id == tid), None)
            if turn and not turn.evicted and self.score_turn(turn) < 1.0:
                valid.append(tid)
        if not valid:
            return messages, 0
        freed = sum(t.token_cost for t in self.turns if t.turn_id in valid)
        return self._do_evict(messages, valid), freed

    def evict_auto_target(self, messages: list[dict[str, Any]], target_pct: float = 0.55) -> tuple[list[dict[str, Any]], int]:
        """Evict until context falls below *target_pct* of available tokens."""
        self.index_turns(messages)
        current = self.backend.count_tokens_estimate(messages)
        avail = self._available_tokens()
        target = int(avail * target_pct)
        to_free = current - target
        if to_free <= 0:
            return messages, 0
        candidates = self.get_eviction_candidates()
        evict_ids: list[int] = []
        freed = 0
        for turn, _score in candidates:
            if freed >= to_free:
                break
            evict_ids.append(turn.turn_id)
            freed += turn.token_cost
        if not evict_ids:
            return messages, 0
        return self._do_evict(messages, evict_ids), freed

    def _do_evict(self, messages: list[dict[str, Any]], turn_ids: list[int]) -> list[dict[str, Any]]:
        evictions: dict[int, ConversationTurn] = {}
        for tid in turn_ids:
            turn = next((t for t in self.turns if t.turn_id == tid), None)
            if turn:
                evictions[tid] = turn
                turn.evicted = True
        if not evictions:
            return messages

        new_msgs: list[dict[str, Any]] = []
        skip_until = -1

        for i, msg in enumerate(messages):
            if i < skip_until:
                continue

            evicted_turn = None
            for turn in evictions.values():
                if turn.start_idx == i:
                    evicted_turn = turn
                    break

            if evicted_turn:
                tools_str = ", ".join(dict.fromkeys(evicted_turn.tool_names)) if evicted_turn.tool_names else "none"
                summary = evicted_turn.summary[:200]
                placeholder = (
                    f"[context evicted — turn {evicted_turn.turn_id}: {summary} | "
                    f"tools: {tools_str} | freed ~{evicted_turn.token_cost} tokens]"
                )
                new_msgs.append({"role": "user", "content": [{"type": "text", "text": placeholder}]})
                new_msgs.append({"role": "assistant", "content": [{"type": "text", "text": "[acknowledged — context evicted]"}]})
                skip_until = evicted_turn.end_idx
            else:
                new_msgs.append(msg)

        return new_msgs

    # ── file-content eviction ─────────────────────────────────────────
    def evict_file(self, messages: list[dict[str, Any]], file_path: str) -> tuple[list[dict[str, Any]], int]:
        """Evict all non-protected turns that contain reads of *file_path*."""
        self.index_turns(messages)
        norm = str(Path(file_path).expanduser().resolve())
        evict_ids: list[int] = []
        for turn in self.turns:
            if turn.evicted:
                continue
            if self.score_turn(turn) >= 1.0:
                continue
            normalized_paths = [str(Path(p).expanduser().resolve()) for p in turn.file_paths]
            if norm in normalized_paths:
                evict_ids.append(turn.turn_id)
        if not evict_ids:
            return messages, 0
        freed = sum(t.token_cost for t in self.turns if t.turn_id in evict_ids)
        return self._do_evict(messages, evict_ids), freed

    # ── reporting ─────────────────────────────────────────────────────
    def get_context_report(self, messages: list[dict[str, Any]]) -> str:
        self.index_turns(messages)
        current = self.backend.count_tokens_estimate(messages)
        avail = self._available_tokens()
        pct = (current / avail * 100) if avail > 0 else 0

        lines = [
            f"Context: {current:,} / {avail:,} tokens ({pct:.1f}%)",
            f"Turns: {len(self.turns)} ({sum(1 for t in self.turns if t.evicted)} evicted)",
            "",
            f"{'':2s}{'ID':>3}  {'Tokens':>8}  {'Score':>5}  {'Cat':<12}  {'Files':<20}  Summary",
            f"{'':2s}{'':->3}  {'':->8}  {'':->5}  {'':->12}  {'':->20}  {'':->40}",
        ]
        for turn in self.turns:
            score = self.score_turn(turn)
            flag = "x " if turn.evicted else ("P " if score >= 1.0 else "  ")
            files_str = ", ".join(Path(f).name for f in turn.file_paths[:3]) if turn.file_paths else ""
            if len(turn.file_paths) > 3:
                files_str += f" +{len(turn.file_paths) - 3}"
            lines.append(
                f"{flag}{turn.turn_id:>3}  {turn.token_cost:>8,}  {score:>5.2f}  {turn.category:<12}  "
                f"{files_str:<20}  {turn.summary[:50]}"
            )
        return "\n".join(lines)

    # ── helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _has_text(content: Any) -> bool:
        if isinstance(content, str):
            return True
        if isinstance(content, list):
            return any(b.get("type") == "text" for b in content)
        return False

    @staticmethod
    def _extract_tool_names(messages: list[dict[str, Any]]) -> list[str]:
        names: list[str] = []
        for msg in messages:
            for block in (msg.get("content") or []):
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    names.append(block.get("name", "unknown"))
        return names

    @staticmethod
    def _categorize(messages: list[dict[str, Any]], tool_names: list[str]) -> str:
        first_content = messages[0].get("content", [])
        first_text = ""
        if isinstance(first_content, list):
            for b in first_content:
                if b.get("type") == "text":
                    first_text = b.get("text", "")
                    break
        elif isinstance(first_content, str):
            first_text = first_content

        if first_text.startswith("[COMPACTION CONTEXT]") or first_text.startswith("[CRASHOVER"):
            return "compaction"

        if not tool_names:
            return "instruction"

        has_error = False
        for msg in messages:
            for block in (msg.get("content") or []):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    txt = block.get("content", "")
                    if isinstance(txt, str) and txt.startswith("Error"):
                        has_error = True

        read_tools = {"str_replace_based_edit_tool", "multi_file_read"}
        if all(t in read_tools for t in tool_names):
            view_only = True
            for msg in messages:
                for block in (msg.get("content") or []):
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        if block.get("name") == "str_replace_based_edit_tool":
                            if block.get("input", {}).get("command") != "view":
                                view_only = False
            if view_only:
                return "file_read"

        if has_error and len(tool_names) <= 2:
            return "error"

        return "tool_chain"

    @staticmethod
    def _extract_file_paths(messages: list[dict[str, Any]]) -> list[str]:
        """Extract file paths referenced in tool_use blocks (views/reads/edits)."""
        paths: list[str] = []
        for msg in messages:
            for block in (msg.get("content") or []):
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                inp = block.get("input", {}) or {}
                if name == "str_replace_based_edit_tool":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
                elif name == "multi_file_read":
                    for f in (inp.get("files") or []):
                        p = f.get("path", "")
                        if p:
                            paths.append(p)
                elif name == "multi_file_edit":
                    for e in (inp.get("edits") or []):
                        p = e.get("path", "")
                        if p:
                            paths.append(p)
                elif name == "file_overview":
                    p = inp.get("path", "")
                    if p:
                        paths.append(p)
        return list(dict.fromkeys(paths))

    @staticmethod
    def _make_summary(messages: list[dict[str, Any]], tool_names: list[str]) -> str:
        first_text = ""
        content = messages[0].get("content", [])
        if isinstance(content, list):
            for b in content:
                if b.get("type") == "text":
                    first_text = b.get("text", "")[:120]
                    break
        elif isinstance(content, str):
            first_text = content[:120]
        if tool_names:
            tools_str = ", ".join(dict.fromkeys(tool_names))
            return f"{first_text.strip()} [tools: {tools_str}]"
        return first_text.strip()


class Ryu:
    def __init__(self, config_path: Path | None = None, allow_user_input: bool = True):
        self.config = Config.load(config_path)
        self.allow_user_input = allow_user_input
        if not allow_user_input:
            self.config.tools = [t for t in self.config.tools if t.get("name") != "get_user_input"]
        self.api: Backend = create_backend(self.config)
        self.messages: List[dict[str, Any]] = []
        self._undo_history: dict[str, list[str]] = {}
        self.system_mode: str = "code"
        self.context_mgr = ContextManager(self.config, self.api)
        self.config.ensure_dirs()
        # Cache the initial mode by building the system prompt once
        self._build_system_prompt()

    def get_system_mode(self) -> str:
        return self.system_mode

    def get_system_mode_display(self) -> str:
        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        if self.system_mode == "custom" and mode_path.exists():
            content = mode_path.read_text().strip()
            if content.startswith("custom:"):
                domain = content[7:][:12]
                return f"custom:{domain}"
        return self.system_mode

    # ── slash command handling ─────────────────────────────────────────
    def handle_slash_command(self, text: str) -> str | None:
        """Process a /command.  Returns a status string, or None if not a command."""
        parts = text.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/model":
            return self._cmd_model(arg)
        elif cmd == "/models":
            return self._cmd_models(arg)
        elif cmd == "/backend":
            return self._cmd_backend(arg)
        elif cmd == "/backends":
            return self._cmd_backends()
        elif cmd == "/status":
            return self._cmd_status()
        elif cmd == "/context":
            return self.context_mgr.get_context_report(self.messages)
        elif cmd == "/help":
            return self._cmd_help()
        return None  # not a known command

    def _cmd_model(self, arg: str) -> str:
        if not arg:
            return f"Current model: {self.config.model} (backend: {self.api.backend_name})"
        backend_key = self.api.backend_name
        aliases = MODEL_ALIASES.get(backend_key, {})
        if arg in aliases:
            resolved = aliases[arg]
            self.config.model = resolved
            return f"Model set to {resolved} (alias '{arg}', backend: {backend_key})"
        # treat as a raw model identifier
        self.config.model = arg
        return f"Model set to {arg} (raw, backend: {backend_key})"

    def _cmd_models(self, arg: str = "") -> str:
        backend_key = self.api.backend_name

        # For openrouter: rich sub-commands
        if backend_key == "openrouter" and isinstance(self.api, OpenRouterBackend):
            reg = self.api.registry
            parts = arg.split(None, 1) if arg else []
            subcmd = parts[0].lower() if parts else ""
            subarg = parts[1].strip() if len(parts) > 1 else ""

            if subcmd == "refresh":
                return reg.refresh()

            if subcmd == "free":
                free = reg.free_models()
                if not free:
                    return "No free models found."
                lines = [f"Free models ({len(free)}):"]
                for m in free[:30]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(free) > 30:
                    lines.append(f"  ... and {len(free) - 30} more")
                return "\n".join(lines)

            if subcmd in ("cheap", "price", "cheapest"):
                cheap = reg.by_price(30)
                if not cheap:
                    return "No paid models found."
                lines = ["Cheapest models (by input price, $/M tokens):"]
                for m in cheap:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                return "\n".join(lines)

            if subcmd == "top":
                cat = subarg or "context"
                valid_cats = ["context", "output", "tools", "cheap", "new"]
                if cat not in valid_cats:
                    return f"Unknown category '{cat}'. Options: {', '.join(valid_cats)}"
                results = reg.top_by(cat, 15)
                if not results:
                    return f"No models found for category '{cat}'."
                lines = [f"Top models by '{cat}':"]
                for m in results:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                return "\n".join(lines)

            if subcmd and subcmd not in ("refresh", "free", "cheap", "cheapest", "price", "top"):
                # Treat as a search query
                results = reg.search(arg)
                if not results:
                    return f"No models matching '{arg}'."
                lines = [f"Models matching '{arg}' ({len(results)}):"]
                for m in results[:25]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(results) > 25:
                    lines.append(f"  ... and {len(results) - 25} more")
                return "\n".join(lines)

            # Default: show aliases with metadata
            aliases = MODEL_ALIASES.get(backend_key, {})
            if not aliases:
                return f"No model aliases defined for backend '{backend_key}'."
            lines = [f"Models for '{backend_key}' ({len(reg.models)} available):"]
            for short, full in aliases.items():
                is_active = full == self.config.model
                detail = reg.format_model_line(full, is_active)
                lines.append(f"  {short:12s} → {detail}")
            lines.append("")
            lines.append("  /models <query>    search all models")
            lines.append("  /models free       list free models")
            lines.append("  /models cheap      sort by price (cheapest first)")
            lines.append("  /models top [cat]  top by: context|output|tools|cheap|new")
            lines.append("  /models refresh    refresh model list from API")
            return "\n".join(lines)

        # Non-openrouter backends – simple alias list
        aliases = MODEL_ALIASES.get(backend_key, {})
        if not aliases:
            return f"No model aliases defined for backend '{backend_key}'."
        lines = [f"Available models for '{backend_key}':"]
        for short, full in aliases.items():
            marker = " ← active" if full == self.config.model else ""
            lines.append(f"  {short:12s} → {full}{marker}")
        return "\n".join(lines)

    def _cmd_backend(self, arg: str) -> str:
        if not arg:
            return f"Current backend: {self.api.backend_name}"
        # Try to keep the same model alias across backends
        old_backend = self.api.backend_name
        old_model = self.config.model
        old_aliases = MODEL_ALIASES.get(old_backend, {})
        current_alias = None
        for alias, full in old_aliases.items():
            if full == old_model:
                current_alias = alias
                break
        self.config.backend = arg
        try:
            self.api = create_backend(self.config)
            self.context_mgr = ContextManager(self.config, self.api)
        except (ValueError, ImportError) as e:
            self.config.backend = old_backend
            self.api = create_backend(self.config)
            self.context_mgr = ContextManager(self.config, self.api)
            return f"Failed to switch backend: {e}"
        # Re-map model alias if possible
        if current_alias:
            new_aliases = MODEL_ALIASES.get(self.api.backend_name, {})
            if current_alias in new_aliases:
                self.config.model = new_aliases[current_alias]
        return (
            f"Backend switched to {self.api.backend_name}\n"
            f"Model: {self.config.model}"
        )

    def _cmd_backends(self) -> str:
        lines = ["Available backends:"]
        for name in BACKEND_NAMES:
            marker = " ← active" if name == self.api.backend_name else ""
            lines.append(f"  {name}{marker}")
        return "\n".join(lines)

    def _cmd_status(self) -> str:
        ctx = self.api.count_tokens_estimate(self.messages)
        avail = self.config.max_context_token_count - self.config.max_response_token_count
        pct = (ctx / avail * 100) if avail > 0 else 0
        self.context_mgr.index_turns(self.messages)
        n_turns = len(self.context_mgr.turns)
        n_evicted = sum(1 for t in self.context_mgr.turns if t.evicted)
        return (
            f"backend: {self.api.backend_name}\n"
            f"model:   {self.config.model}\n"
            f"context: {ctx:,} / {avail:,} tokens ({pct:.1f}%)\n"
            f"turns:   {n_turns} ({n_evicted} evicted)\n"
            f"mode:    {self.get_system_mode_display()}"
        )

    @staticmethod
    def _cmd_help() -> str:
        return (
            "Slash commands:\n"
            "  /model [name]        Show or set the model (alias or raw name)\n"
            "  /models              List model aliases for the current backend\n"
            "  /models <query>      Search models by name\n"
            "  /models free         List free models\n"
            "  /models cheap        Sort by price (cheapest first)\n"
            "  /models top [cat]    Top by: context|output|tools|cheap|new\n"
            "  /models refresh      Refresh model list from API\n"
            "  /backend [name]      Show or switch the API backend\n"
            "  /backends            List available backends\n"
            "  /context             Show context turn breakdown with priorities\n"
            "  /status              Show current config summary\n"
            "  /help                Show this help"
        )

    def repl(self) -> None:
        while True:
            try:
                line = input(" >>  ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not line:
                continue

            if line.startswith("/"):
                result = self.handle_slash_command(line)
                if result is not None:
                    print(result)
                    continue
                # unknown slash command – fall through to send as message

            if line.startswith("! "):
                cmd = line[len("! "):]
                try:
                    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                    out = (result.stdout or "") + (result.stderr or "")
                    print(out.strip() if out.strip() else "(no output)")
                except subprocess.TimeoutExpired:
                    print("Error: Command timed out")
                except Exception as e:
                    print(f"Error running command: {e}")
                continue

            # Otherwise send as normal user message
            self.send_user_message(line)

    def _format_tool_call(self, name: str, inp: dict) -> str:
        def _trunc(s: str, n: int) -> str:
            return s[:n - 3] + "..." if len(s) > n else s

        def _fmt_task_create(inp: dict) -> str:
            pri = inp.get("priority", "medium")
            pri_marker = f" [{pri}]" if pri != "medium" else ""
            return f"task_create: {inp.get('task_id', 'auto')} - {_trunc(inp.get('title', ''), 40)}{pri_marker}"

        def _fmt_task_list(inp: dict) -> str:
            pid = inp.get("parent_id", "")
            all_m = " (all)" if inp.get("show_all", False) else ""
            return f"task_list: {pid if pid else '(top)'}{all_m}"

        def _fmt_edit(inp: dict) -> str:
            subcmd = inp.get("command", "")
            path = inp.get("path", "")
            if subcmd == "view":
                vr = inp.get("view_range")
                return f"view {path} [{vr[0]}:{vr[1]}]" if vr else f"view {path}"
            elif subcmd == "create":
                return f"create {path}"
            elif subcmd == "str_replace":
                return f"str_replace {path}"
            elif subcmd == "insert":
                return f"insert {path}:{inp.get('insert_line', 0)}"
            elif subcmd == "undo_edit":
                return f"undo_edit {path}"
            return f"edit:{subcmd} {path}"

        def _fmt_sequence(inp: dict) -> str:
            return f"sequence: {' -> '.join(s.get('tool', '?') for s in inp.get('steps', []))}"

        _FORMATTERS: dict[str, Any] = {
            "task_create": _fmt_task_create,
            "task_list": _fmt_task_list,
            "task_get": lambda i: f"task_get: {i.get('task_id', '')}",
            "task_update": lambda i: f"task_update: {i.get('task_id', '')}",
            "task_delete": lambda i: f"task_delete: {i.get('task_id', '')}",
            "task_complete": lambda i: f"task_complete: {i.get('task_id', '')}",
            "task_next": lambda i: "task_next",
            "task_expand": lambda i: f"task_expand: {i.get('task_id', '')}",
            "bash": lambda i: f"bash: {_trunc(i.get('command', ''), 80)}",
            "str_replace_based_edit_tool": _fmt_edit,
            "file_overview": lambda i: f"file_overview: {_trunc(i.get('path', ''), 60)}",
            "multi_file_read": lambda i: f"multi_file_read: {len(i.get('files', []))} files",
            "multi_file_edit": lambda i: f"multi_file_edit: {len(i.get('edits', []))} edits",
            "evict_file": lambda i: f"evict_file: {_trunc(i.get('path', ''), 50)}",
            "save": lambda i: f"save: {_trunc(i.get('message', ''), 50)}",
            "upgrade": lambda i: f"upgrade: {_trunc(i.get('message', ''), 50)}",
            "clear_context": lambda i: "clear_context",
            "context_status": lambda i: "context_status",
            "context_evict": lambda i: f"context_evict: {i.get('strategy', 'manual')} {i.get('turn_ids', '')}",
            "get_user_input": lambda i: f"get_user_input: {_trunc(i.get('prompt', ''), 50)}",
            "compact": lambda i: f"compact: {_trunc(i.get('summary', ''), 50)}",
            "sequence": _fmt_sequence,
            "finish": lambda i: f"finish: {_trunc(i.get('message', ''), 50)}",
            "update_metadata": lambda i: f"update_metadata: {i.get('key', '')}={_trunc(i.get('value', ''), 30)}",
            "set_system": lambda i: f"set_system: {_trunc(i.get('domain', ''), 30)}",
        }

        formatter = _FORMATTERS.get(name)
        if formatter:
            return formatter(inp)
        return f"{name}"

    def _truncate_output(self, text: str, max_len: int) -> str:
        text = text.replace("\n", " ").strip()
        if len(text) <= max_len:
            return text
        return text[:max_len - 3] + "..."

    # --------------------- Tool implementations ---------------------

    # Helper methods for executing tools invoked by the model (do not append tool_use/tool_result here)
    def _get_tool_def(self, name: str) -> dict[str, Any] | None:
        for t in self.config.tools:
            if t.get("name") == name:
                return t
        return None

    def _exec_composed_tool(self, tool_def: dict[str, Any], inp: dict[str, Any]) -> str:
        composed = tool_def.get("composed", {})
        comp_type = composed.get("type")

        if comp_type == "sequence":
            steps = composed.get("steps", [])
            results = []
            for i, step in enumerate(steps):
                tool_name = step.get("tool")
                input_map = step.get("input_map", {})
                tool_input = {k: inp.get(v) for k, v in input_map.items() if inp.get(v) is not None}
                if step.get("input"):
                    tool_input.update(step.get("input", {}))
                fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"composed_{i}_{int(time.time())}"}
                result = self._exec_tool_do(fake_tool_use)
                if result == "__CLEAR_CONTEXT__":
                    results.append(f"{tool_name}: Context cleared")
                    return "__CLEAR_CONTEXT__"
                if result.startswith("__COMPACT__:"):
                    results.append(f"{tool_name}: Compaction triggered")
                    return result
                results.append(f"{tool_name}: {result}")
                if "Error" in result or "failed" in result.lower():
                    break
            return "\n".join(results)
        else:
            return f"Error: Unknown composed type '{comp_type}'"

    def _get_tasks_dir(self) -> Path:
        tasks_dir = Path.cwd() / ".ryu" / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)
        return tasks_dir

    def _validate_task_id(self, task_id: str) -> bool:
        return bool(_re.match(r'^\d+(-\d+)*$', task_id))

    def _parse_task_file(self, path: Path) -> dict[str, Any]:
        content = path.read_text()
        try:
            task = yaml.safe_load(content) or {}
        except yaml.YAMLError:
            task = {}
        task["id"] = path.stem
        task.setdefault("title", "Untitled")
        task.setdefault("status", "pending")
        task.setdefault("atomic", False)
        task.setdefault("priority", "medium")
        task.setdefault("blocked_by", [])
        task.setdefault("description", "")
        task.setdefault("result", "")
        task.setdefault("created_at", "")
        task.setdefault("updated_at", "")
        return task

    def _write_task_file(self, task_id: str, title: str, description: str, 
                         atomic: bool = False, status: str = "pending", result: str = "",
                         priority: str = "medium", blocked_by: list[str] | None = None,
                         created_at: str | None = None, updated_at: str | None = None) -> Path:
        tasks_dir = self._get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        now = datetime.now().isoformat(timespec='seconds')
        task_data = {
            "title": title,
            "status": status,
            "atomic": atomic,
            "priority": priority,
            "blocked_by": blocked_by or [],
            "created_at": created_at or now,
            "updated_at": now,
            "result": result,
            "description": description,
        }
        path.write_text(yaml.dump(task_data, default_flow_style=False, sort_keys=False, allow_unicode=True))
        return path

    def _get_next_task_id(self, parent_id: str | None = None) -> str:
        tasks_dir = self._get_tasks_dir()
        if parent_id:
            prefix = f"{parent_id}-"
            existing = [f.stem for f in tasks_dir.glob(f"{prefix}*.task") if "-" not in f.stem[len(prefix):]]
            if not existing:
                return f"{parent_id}-1"
            nums = []
            for e in existing:
                try:
                    nums.append(int(e[len(prefix):]))
                except ValueError:
                    pass
            return f"{parent_id}-{max(nums) + 1 if nums else 1}"
        else:
            existing = [f.stem for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            if not existing:
                return "1"
            nums = []
            for e in existing:
                try:
                    nums.append(int(e))
                except ValueError:
                    pass
            return str(max(nums) + 1 if nums else 1)

    def _get_child_tasks(self, parent_id: str) -> list[dict[str, Any]]:
        tasks_dir = self._get_tasks_dir()
        prefix = f"{parent_id}-"
        children = []
        for f in tasks_dir.glob(f"{prefix}*.task"):
            suffix = f.stem[len(prefix):]
            if "-" not in suffix:
                children.append(self._parse_task_file(f))
        return sorted(children, key=lambda t: int(t["id"].split("-")[-1]) if t["id"].split("-")[-1].isdigit() else 0)

    def _get_all_descendants(self, parent_id: str) -> list[dict[str, Any]]:
        descendants = []
        children = self._get_child_tasks(parent_id)
        for child in children:
            descendants.append(child)
            descendants.extend(self._get_all_descendants(child["id"]))
        return descendants

    def _update_parent_status(self, task_id: str) -> None:
        parts = task_id.split("-")
        if len(parts) <= 1:
            return
        parent_id = "-".join(parts[:-1])
        tasks_dir = self._get_tasks_dir()
        parent_path = tasks_dir / f"{parent_id}.task"
        if not parent_path.exists():
            return
        children = self._get_child_tasks(parent_id)
        if children and all(c.get("status") == "complete" for c in children):
            parent = self._parse_task_file(parent_path)
            self._write_task_file(
                parent_id, parent.get("title", ""), parent.get("description", ""),
                parent.get("atomic", False), "complete", "All subtasks complete",
                parent.get("priority", "medium"), parent.get("blocked_by", []),
                parent.get("created_at")
            )
            self._update_parent_status(parent_id)

    def _is_task_blocked(self, task: dict[str, Any]) -> tuple[bool, list[str]]:
        blocked_by = task.get("blocked_by", [])
        if not blocked_by:
            return False, []
        tasks_dir = self._get_tasks_dir()
        blocking = []
        for blocker_id in blocked_by:
            blocker_path = tasks_dir / f"{blocker_id}.task"
            if blocker_path.exists():
                blocker = self._parse_task_file(blocker_path)
                if blocker.get("status") != "complete":
                    blocking.append(blocker_id)
        return len(blocking) > 0, blocking

    def _find_next_atomic_task(self, parent_id: str | None = None) -> dict[str, Any] | None:
        tasks_dir = self._get_tasks_dir()
        if parent_id:
            children = self._get_child_tasks(parent_id)
        else:
            top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            children = sorted([self._parse_task_file(f) for f in top_level], 
                             key=lambda t: int(t["id"]) if t["id"].isdigit() else 0)
        
        priority_order = {"high": 0, "medium": 1, "low": 2}
        children = sorted(children, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))
        
        for child in children:
            if child.get("status") == "complete":
                continue
            is_blocked, _ = self._is_task_blocked(child)
            if is_blocked:
                continue
            if child.get("atomic"):
                return child
            subtask = self._find_next_atomic_task(child["id"])
            if subtask:
                return subtask
        return None

    def _audit_log(self, tool_name: str, tool_input: dict[str, Any], result: str) -> None:
        """Append a JSONL audit entry for tool execution."""
        audit_path = self.config.data_root / "audit.log"
        try:
            entry = {
                "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "tool": tool_name,
                "input": tool_input,
                "result_len": len(result),
                "result_preview": result[:500] if result else "",
                "error": result.startswith("Error") if result else False,
            }
            with open(audit_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            log.debug("Failed to write audit log entry", exc_info=True)

    @staticmethod
    def _append_changelog(cwd: Path, version: int, message: str) -> None:
        """Append a changelog entry to CHANGELOG.md."""
        changelog = cwd / "CHANGELOG.md"
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
        entry = f"- **[{version}]** ({ts}) {message}\n"
        try:
            if changelog.exists():
                existing = changelog.read_text()
                # Insert after the first heading line if present
                if existing.startswith("# "):
                    first_nl = existing.index("\n") + 1
                    updated = existing[:first_nl] + entry + existing[first_nl:]
                else:
                    updated = entry + existing
            else:
                updated = "# Changelog\n" + entry
            changelog.write_text(updated)
        except Exception:
            log.debug("Failed to append changelog entry", exc_info=True)

    def _exec_tool_do(self, tool_use: dict[str, Any]) -> str:
        """Execute a tool_use dict coming from the model and return a string result."""
        name = tool_use.get("name")
        inp = tool_use.get("input", {}) or {}

        tool_def = self._get_tool_def(name)
        if tool_def and "composed" in tool_def:
            result = self._exec_composed_tool(tool_def, inp)
            self._audit_log(name, inp, result)
            return result

        try:
            if name == "task_create":
                task_id = inp.get("task_id", "auto")
                title = inp.get("title", "")
                description = inp.get("description", "")
                atomic = inp.get("atomic", False)
                priority = inp.get("priority", "medium")
                blocked_by = inp.get("blocked_by", [])
                if not title:
                    return "Error: No title provided"
                if not description:
                    return "Error: No description provided"
                if priority not in ("high", "medium", "low"):
                    return "Error: priority must be 'high', 'medium', or 'low'"
                if task_id == "auto":
                    task_id = self._get_next_task_id()
                elif "-" in task_id:
                    parts = task_id.split("-")
                    if parts[-1] == "auto":
                        parent_id = "-".join(parts[:-1])
                        if not self._validate_task_id(parent_id):
                            return f"Error: Invalid parent task ID format: {parent_id}"
                        task_id = self._get_next_task_id(parent_id)
                    elif not self._validate_task_id(task_id):
                        return f"Error: Invalid task ID format: {task_id}"
                elif task_id != "auto" and not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                if blocked_by:
                    tasks_dir = self._get_tasks_dir()
                    for blocker_id in blocked_by:
                        if not self._validate_task_id(blocker_id):
                            return f"Error: Invalid blocker ID format: {blocker_id}"
                        if not (tasks_dir / f"{blocker_id}.task").exists():
                            return f"Error: Blocker task {blocker_id} does not exist"
                path = self._write_task_file(task_id, title, description, atomic, "pending", "", priority, blocked_by)
                return f"Task created: {task_id} - {title} [{priority}]\nPath: {path}"

            elif name == "task_list":
                parent_id = inp.get("parent_id")
                show_all = inp.get("show_all", False)
                tasks_dir = self._get_tasks_dir()
                if parent_id:
                    if not self._validate_task_id(parent_id):
                        return f"Error: Invalid task ID format: {parent_id}"
                    children = self._get_child_tasks(parent_id)
                    if not children:
                        return f"No subtasks found for {parent_id}"
                    lines = [f"Subtasks of {parent_id}:"]
                else:
                    top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
                    children = sorted([self._parse_task_file(f) for f in top_level],
                                     key=lambda t: int(t["id"]) if t["id"].isdigit() else 0)
                    if not children:
                        return "No tasks found"
                    lines = ["Tasks:"]
                priority_order = {"high": 0, "medium": 1, "low": 2}
                children = sorted(children, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))
                for t in children:
                    if not show_all and t.get("status") == "complete":
                        continue
                    status_marker = "✓" if t.get("status") == "complete" else "○"
                    is_blocked, blockers = self._is_task_blocked(t)
                    if is_blocked:
                        status_marker = "⊘"
                    atomic_marker = " [atomic]" if t.get("atomic") else ""
                    priority_marker = f" [{t.get('priority', 'medium')}]" if t.get("priority") != "medium" else ""
                    subtask_count = len(self._get_child_tasks(t["id"]))
                    subtask_info = f" ({subtask_count} subtasks)" if subtask_count > 0 else ""
                    blocked_info = f" ⊘blocked:{','.join(blockers)}" if is_blocked else ""
                    lines.append(f"  {status_marker} {t['id']}: {t.get('title', 'Untitled')}{atomic_marker}{priority_marker}{subtask_info}{blocked_info}")
                if not show_all:
                    lines.append("\n  (use show_all=true to see completed tasks)")
                return "\n".join(lines)

            elif name == "task_get":
                task_id = inp.get("task_id", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                children = self._get_child_tasks(task_id)
                is_blocked, blockers = self._is_task_blocked(task)
                lines = [
                    f"Task: {task_id}",
                    f"Title: {task.get('title', 'Untitled')}",
                    f"Status: {task.get('status', 'pending')}" + (" (BLOCKED by: " + ", ".join(blockers) + ")" if is_blocked else ""),
                    f"Priority: {task.get('priority', 'medium')}",
                    f"Atomic: {task.get('atomic', False)}",
                    f"Created: {task.get('created_at', 'unknown')}",
                    f"Updated: {task.get('updated_at', 'unknown')}",
                ]
                if task.get("blocked_by"):
                    lines.append(f"Blocked by: {', '.join(task.get('blocked_by', []))}")
                if task.get("result"):
                    lines.append(f"Result: {task.get('result')}")
                lines.append(f"\nDescription:\n{task.get('description', '')}")
                if children:
                    lines.append(f"\nSubtasks ({len(children)}):")
                    for c in children:
                        status_marker = "✓" if c.get("status") == "complete" else "○"
                        lines.append(f"  {status_marker} {c['id']}: {c.get('title', 'Untitled')}")
                return "\n".join(lines)

            elif name == "task_update":
                task_id = inp.get("task_id", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                title = inp.get("title", task.get("title", ""))
                description = inp.get("description", task.get("description", ""))
                atomic = inp.get("atomic", task.get("atomic", False))
                priority = inp.get("priority", task.get("priority", "medium"))
                blocked_by = inp.get("blocked_by", task.get("blocked_by", []))
                if priority not in ("high", "medium", "low"):
                    return "Error: priority must be 'high', 'medium', or 'low'"
                if blocked_by:
                    for blocker_id in blocked_by:
                        if not self._validate_task_id(blocker_id):
                            return f"Error: Invalid blocker ID format: {blocker_id}"
                        if blocker_id == task_id:
                            return "Error: Task cannot block itself"
                        if not (tasks_dir / f"{blocker_id}.task").exists():
                            return f"Error: Blocker task {blocker_id} does not exist"
                self._write_task_file(
                    task_id, title, description, atomic,
                    task.get("status", "pending"), task.get("result", ""),
                    priority, blocked_by, task.get("created_at")
                )
                changes = []
                if inp.get("title") and inp.get("title") != task.get("title"):
                    changes.append("title")
                if inp.get("description") and inp.get("description") != task.get("description"):
                    changes.append("description")
                if "atomic" in inp and inp.get("atomic") != task.get("atomic"):
                    changes.append("atomic")
                if inp.get("priority") and inp.get("priority") != task.get("priority"):
                    changes.append("priority")
                if "blocked_by" in inp:
                    changes.append("blocked_by")
                return f"Task {task_id} updated: {', '.join(changes) if changes else 'no changes'}"

            elif name == "task_delete":
                task_id = inp.get("task_id", "")
                delete_children = inp.get("delete_children", False)
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                children = self._get_child_tasks(task_id)
                if children and not delete_children:
                    return f"Error: Task {task_id} has {len(children)} subtasks. Use delete_children=true to delete them too."
                deleted = [task_id]
                if delete_children:
                    descendants = self._get_all_descendants(task_id)
                    for d in descendants:
                        d_path = tasks_dir / f"{d['id']}.task"
                        if d_path.exists():
                            d_path.unlink()
                            deleted.append(d["id"])
                path.unlink()
                return f"Deleted {len(deleted)} task(s): {', '.join(deleted)}"

            elif name == "task_complete":
                task_id = inp.get("task_id", "")
                result = inp.get("result", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                children = self._get_child_tasks(task_id)
                if children and not all(c.get("status") == "complete" for c in children):
                    return f"Error: Task {task_id} has incomplete subtasks. Complete those first."
                is_blocked, blockers = self._is_task_blocked(task)
                if is_blocked:
                    return f"Error: Task {task_id} is blocked by: {', '.join(blockers)}"
                self._write_task_file(
                    task_id, task.get("title", ""), task.get("description", ""),
                    task.get("atomic", False), "complete", result,
                    task.get("priority", "medium"), task.get("blocked_by", []),
                    task.get("created_at")
                )
                self._update_parent_status(task_id)
                return f"Task {task_id} marked complete" + (f": {result}" if result else "")

            elif name == "task_next":
                task = self._find_next_atomic_task()
                if not task:
                    return "No pending atomic tasks found. Use task_list to see all tasks."
                lines = [
                    f"Next task: {task['id']}",
                    f"Title: {task.get('title', 'Untitled')}",
                    f"Priority: {task.get('priority', 'medium')}",
                    f"Atomic: {task.get('atomic', False)}",
                    f"\nDescription:\n{task.get('description', '')}"
                ]
                return "\n".join(lines)

            elif name == "task_expand":
                task_id = inp.get("task_id", "")
                if not task_id:
                    return "Error: No task_id provided"
                if not self._validate_task_id(task_id):
                    return f"Error: Invalid task ID format: {task_id}"
                tasks_dir = self._get_tasks_dir()
                path = tasks_dir / f"{task_id}.task"
                if not path.exists():
                    return f"Error: Task {task_id} not found"
                task = self._parse_task_file(path)
                if task.get("atomic"):
                    return f"Error: Task {task_id} is atomic. Set atomic=false first to expand it."
                children = self._get_child_tasks(task_id)
                if children:
                    return f"Error: Task {task_id} already has {len(children)} subtasks."
                return self._expand_task_with_ai(task)

            elif name == "bash":
                cmd = inp.get("command", "")
                if not cmd:
                    return "Error: No command provided"
                # Shell command guardrails
                danger_mode = self.config.dangerous_commands
                if danger_mode != "allow":
                    for pattern in _DANGEROUS_COMMAND_PATTERNS:
                        if _re.search(pattern, cmd):
                            warning = f"WARNING: Dangerous command detected (matched: {pattern}): {cmd}"
                            log.warning(warning)
                            if danger_mode == "block":
                                return f"Error: Command blocked by safety guardrail.\n{warning}"
                            # warn mode: prepend warning to output but still execute
                            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout)
                            out = warning + "\n" + (result.stdout or "") + (result.stderr or "")
                            if result.returncode != 0:
                                out += f"\n[Exit code: {result.returncode}]"
                            return out.strip()
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout)
                out = (result.stdout or "") + (result.stderr or "")
                if result.returncode != 0:
                    out += f"\n[Exit code: {result.returncode}]"
                return out.strip()

            elif name == "file_overview":
                path = inp.get("path", "")
                if not path:
                    return "Error: No path provided"
                p = Path(path).expanduser()
                if p.is_dir():
                    return self._dir_overview(p, inp.get("depth", 2), inp.get("include_structure", True))
                if not p.exists():
                    return f"Error: '{p}' does not exist"
                return self._file_structure_overview(p)

            elif name == "multi_file_read":
                files = inp.get("files") or []
                if not files:
                    return "Error: No files provided"
                parts: list[str] = []
                for f in files:
                    fp = Path(f.get("path", "")).expanduser()
                    if not fp.exists():
                        parts.append(f"--- {fp} ---\nError: file not found")
                        continue
                    content = fp.read_text()
                    vr = f.get("view_range")
                    if vr and len(vr) == 2:
                        lines = content.splitlines()
                        start = max(1, vr[0]) - 1
                        end = min(len(lines), vr[1])
                        content = "\n".join(lines[start:end])
                    parts.append(f"--- {fp} ---\n{content}")
                return "\n\n".join(parts)

            elif name == "multi_file_edit":
                edits = inp.get("edits") or []
                if not edits:
                    return "Error: No edits provided"
                continue_on_error = inp.get("continue_on_error", False)
                results: list[str] = []
                for i, edit in enumerate(edits):
                    ep = Path(edit.get("path", "")).expanduser()
                    if not ep.exists():
                        results.append(f"Edit {i + 1}: Error: '{ep}' not found")
                        if not continue_on_error:
                            break
                        continue
                    content = ep.read_text()
                    old = edit.get("old_str", "")
                    new = edit.get("new_str", "")
                    count = content.count(old)
                    if count == 0:
                        results.append(f"Edit {i + 1} ({ep.name}): Error: string not found")
                        if not continue_on_error:
                            break
                        continue
                    if count > 1:
                        results.append(f"Edit {i + 1} ({ep.name}): Error: string appears {count} times")
                        if not continue_on_error:
                            break
                        continue
                    if str(ep) not in self._undo_history:
                        self._undo_history[str(ep)] = []
                    self._undo_history[str(ep)].append(content)
                    ep.write_text(content.replace(old, new, 1))
                    results.append(f"Edit {i + 1} ({ep.name}): OK")
                return "\n".join(results)

            elif name == "evict_file":
                path = inp.get("path", "")
                if not path:
                    return "Error: No path provided"
                self.messages, freed = self.context_mgr.evict_file(self.messages, path)
                if freed:
                    new_tokens = self.api.count_tokens_estimate(self.messages)
                    return (
                        f"Evicted all turns containing '{Path(path).name}', "
                        f"freed ~{freed:,} tokens. Context now at {new_tokens:,} tokens."
                    )
                return f"No evictable turns found containing '{Path(path).name}'."

            elif name == "str_replace_based_edit_tool":
                cmd = inp.get("command", "")
                path = inp.get("path", "")
                if cmd == "view":
                    p = Path(path).expanduser()
                    if not p.exists():
                        return f"Error: '{p}' does not exist"
                    content = p.read_text()
                    view_range = inp.get("view_range")
                    if view_range and len(view_range) == 2:
                        lines = content.splitlines()
                        start = max(1, view_range[0]) - 1
                        end = min(len(lines), view_range[1])
                        return "\n".join(lines[start:end])
                    return content
                elif cmd == "create":
                    p = Path(path).expanduser()
                    p.parent.mkdir(parents=True, exist_ok=True)
                    text = inp.get("file_text", "")
                    if p.exists():
                        if str(p) not in self._undo_history:
                            self._undo_history[str(p)] = []
                        self._undo_history[str(p)].append(p.read_text())
                    p.write_text(text)
                    return f"File created: {p}"
                elif cmd == "str_replace":
                    p = Path(path).expanduser()
                    if not p.exists():
                        return f"Error: File '{p}' does not exist"
                    content = p.read_text()
                    old = inp.get("old_str", "")
                    new = inp.get("new_str", "")
                    count = content.count(old)
                    if count == 0:
                        return "Error: String not found in file"
                    if count > 1:
                        return f"Error: String appears {count} times. Must be unique."
                    # backup
                    if str(p) not in self._undo_history:
                        self._undo_history[str(p)] = []
                    self._undo_history[str(p)].append(content)
                    new_content = content.replace(old, new, 1)
                    p.write_text(new_content)
                    return f"Successfully replaced string in {p}"
                elif cmd == "insert":
                    p = Path(path).expanduser()
                    if not p.exists():
                        return f"Error: File '{p}' does not exist"
                    original = p.read_text()
                    lines = original.splitlines(keepends=True)
                    idx = max(0, min(len(lines), int(inp.get("insert_line", 0))))
                    if str(p) not in self._undo_history:
                        self._undo_history[str(p)] = []
                    self._undo_history[str(p)].append(original)
                    new_str = inp.get("new_str", "")
                    if not new_str.endswith("\n"):
                        new_str += "\n"
                    lines.insert(idx, new_str)
                    p.write_text("".join(lines))
                    return f"Successfully inserted text at line {idx} in {p}"
                elif cmd == "undo_edit":
                    p = Path(path).expanduser()
                    if str(p) not in self._undo_history or not self._undo_history[str(p)]:
                        return f"Error: No undo history for '{p}'"
                    prev = self._undo_history[str(p)].pop()
                    p.write_text(prev)
                    return f"Successfully undid last edit to {p}"
                else:
                    return f"Error: Unknown editor command '{cmd}'"

            elif name == "save":
                msg = inp.get("message", "")
                if not msg:
                    return "Error: No message provided"
                cwd = Path.cwd().resolve()
                version_file = cwd / "VERSION"
                try:
                    version = int(version_file.read_text().strip())
                except (FileNotFoundError, ValueError):
                    version = 0
                version += 1
                version_file.write_text(str(version) + "\n")
                commit_msg = f"[{version}] {msg}"
                result = subprocess.run(
                    ["git", "add", "--all"],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git add failed: {result.stderr}"
                result = subprocess.run(
                    ["git", "commit", "-a", "-m", commit_msg],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git commit failed: {result.stderr}"
                self._append_changelog(cwd, version, msg)
                return f"Saved: {commit_msg}"

            elif name == "context_status":
                return self.context_mgr.get_context_report(self.messages)

            elif name == "context_evict":
                strategy = inp.get("strategy", "manual")
                turn_ids = inp.get("turn_ids") or []
                if strategy == "auto":
                    target_pct = 0.55
                    self.messages, freed = self.context_mgr.evict_auto_target(
                        self.messages, target_pct
                    )
                    if freed:
                        new_tokens = self.api.count_tokens_estimate(self.messages)
                        return (
                            f"Auto-evicted turns, freed ~{freed:,} tokens. "
                            f"Context now at {new_tokens:,} tokens."
                        )
                    return "No turns eligible for eviction."

                elif strategy == "aggressive":
                    self.messages, freed = self.context_mgr.evict_auto_target(
                        self.messages, 0.40
                    )
                    if freed:
                        new_tokens = self.api.count_tokens_estimate(self.messages)
                        return (
                            f"Aggressively evicted turns, freed ~{freed:,} tokens. "
                            f"Context now at {new_tokens:,} tokens."
                        )
                    return "No turns eligible for eviction."

                else:  # manual
                    if not turn_ids:
                        return "Error: turn_ids required for manual eviction. Use context_status to see turn IDs."
                    self.messages, freed = self.context_mgr.evict_specific(
                        self.messages, turn_ids
                    )
                    if freed:
                        new_tokens = self.api.count_tokens_estimate(self.messages)
                        return (
                            f"Evicted {len(turn_ids)} turn(s), freed ~{freed:,} tokens. "
                            f"Context now at {new_tokens:,} tokens."
                        )
                    return "No turns were evicted (IDs may be protected or already evicted)."

            elif name == "clear_context":
                self.messages = []
                return "__CLEAR_CONTEXT__"

            elif name == "get_user_input":
                if not self.allow_user_input:
                    return "Error: get_user_input is not available in non-interactive mode"
                prompt = inp.get("prompt", "Input required: ")
                try:
                    user_input = input(f"\n[user input requested] {prompt}\n >> ")
                    return user_input if user_input else "(empty response)"
                except (EOFError, KeyboardInterrupt):
                    return "(user cancelled input)"

            elif name == "compact":
                summary = inp.get("summary", "")
                if not summary:
                    return "Error: No summary provided"
                return f"__COMPACT__:{summary}"

            elif name == "sequence":
                steps = inp.get("steps", [])
                if not steps:
                    return "Error: No steps provided"
                continue_on_error = inp.get("continue_on_error", False)
                results = []
                for i, step in enumerate(steps):
                    tool_name = step.get("tool")
                    tool_input = step.get("input", {})
                    if not tool_name:
                        results.append(f"Step {i+1}: Error - no tool name")
                        if not continue_on_error:
                            break
                        continue
                    fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"seq_{i}_{int(time.time())}"}
                    result = self._exec_tool_do(fake_tool_use)
                    if result == "__CLEAR_CONTEXT__":
                        results.append(f"Step {i+1} ({tool_name}): Context cleared")
                        return "__CLEAR_CONTEXT__"
                    if result.startswith("__COMPACT__:"):
                        results.append(f"Step {i+1} ({tool_name}): Compaction triggered")
                        return result
                    results.append(f"Step {i+1} ({tool_name}): {result}")
                    if not continue_on_error and ("Error" in result or "failed" in result.lower()):
                        break
                return "\n".join(results)

            elif name == "upgrade":
                msg = inp.get("message", "")
                if not msg:
                    return "Error: No message provided"
                ryu_dir = Path(__file__).parent
                version_file = ryu_dir / "VERSION"
                try:
                    version = int(version_file.read_text().strip())
                except (FileNotFoundError, ValueError):
                    version = 0
                version += 1
                version_file.write_text(str(version) + "\n")
                commit_msg = f"[{version}] {msg}"
                result = subprocess.run(
                    ["git", "add", "--all"],
                    cwd=ryu_dir,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git add failed: {result.stderr}"
                result = subprocess.run(
                    ["git", "commit", "-a", "-m", commit_msg],
                    cwd=ryu_dir,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git commit failed: {result.stderr}"
                result = subprocess.run(
                    ["pip", "install", "-e", "."],
                    cwd=ryu_dir,
                    capture_output=True,
                    text=True,
                    timeout=120
                )
                if result.returncode != 0:
                    return f"Saved [{version}] but pip install failed: {result.stderr}"
                return f"Upgraded: {commit_msg}\npip install -e . successful"

            elif name == "update_metadata":
                key = inp.get("key", "")
                value = inp.get("value", "")
                if not key:
                    return "Error: No key provided"
                metadata_path = Path.cwd() / ".ryu" / "metadata.json"
                metadata_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
                except (json.JSONDecodeError, FileNotFoundError):
                    metadata = {}
                metadata[key] = value
                metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
                return f"Metadata '{key}' updated successfully"

            elif name == "set_system":
                project_desc = inp.get("project_description", "")
                task_desc = inp.get("task_description", "")
                domain = inp.get("domain", "")
                if not project_desc:
                    return "Error: No project_description provided"
                if not domain:
                    return "Error: No domain provided"
                return self._generate_custom_system_prompt(project_desc, task_desc, domain)

            elif name == "finish":
                msg = inp.get("message", "")
                if not msg:
                    return "Error: No message provided"
                ryu_dir = Path(__file__).parent.resolve()
                cwd = Path.cwd().resolve()
                is_ryu_project = cwd == ryu_dir or cwd.is_relative_to(ryu_dir)
                
                if is_ryu_project:
                    lint_result = subprocess.run(
                        ["ruff", "check", "."],
                        cwd=ryu_dir,
                        capture_output=True,
                        text=True,
                        timeout=60
                    )
                    if lint_result.returncode != 0:
                        lint_output = (lint_result.stdout or "") + (lint_result.stderr or "")
                        return f"Lint failed - aborting finish:\n{lint_output}"
                    
                    smoke_result = subprocess.run(
                        [sys.executable, "-c", "import ryu_ai; import tui"],
                        cwd=ryu_dir,
                        capture_output=True,
                        text=True,
                        timeout=30
                    )
                    if smoke_result.returncode != 0:
                        smoke_output = (smoke_result.stdout or "") + (smoke_result.stderr or "")
                        return f"Smoke test failed - aborting finish:\n{smoke_output}"
                
                version_file = cwd / "VERSION"
                try:
                    version = int(version_file.read_text().strip())
                except (FileNotFoundError, ValueError):
                    version = 0
                version += 1
                version_file.write_text(str(version) + "\n")
                commit_msg = f"[{version}] {msg}"
                result = subprocess.run(
                    ["git", "add", "--all"],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git add failed: {result.stderr}"
                result = subprocess.run(
                    ["git", "commit", "-a", "-m", commit_msg],
                    cwd=cwd,
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    return f"git commit failed: {result.stderr}"
                
                if is_ryu_project:
                    result = subprocess.run(
                        ["pip", "install", "-e", "."],
                        cwd=ryu_dir,
                        capture_output=True,
                        text=True,
                        timeout=120
                    )
                    if result.returncode != 0:
                        return f"Saved [{version}] but pip install failed: {result.stderr}"
                
                self.messages = []
                self._append_changelog(cwd, version, msg)
                return f"__FINISH__:{commit_msg}"

            else:
                return f"Error: Unknown tool '{name}'"

        except subprocess.TimeoutExpired:
            result = "Error: Command timed out"
            self._audit_log(name, inp, result)
            return result
        except Exception as e:
            result = f"Error executing tool {name}: {e}"
            self._audit_log(name, inp, result)
            return result

    # ── file overview helpers ─────────────────────────────────────────
    def _file_structure_overview(self, path: Path) -> str:
        content = path.read_text()
        lines = content.splitlines()
        line_count = len(lines)
        size = path.stat().st_size
        header = f"## {path.name}  ({line_count} lines, {size:,} bytes)"
        if path.suffix == ".py":
            return self._python_overview(path, content, header)
        if path.suffix in (".js", ".ts", ".jsx", ".tsx"):
            return self._js_overview(content, header)
        if path.suffix in (".json", ".yaml", ".yml", ".toml"):
            return self._data_file_overview(content, header, path.suffix)
        return self._generic_overview(content, header)

    def _python_overview(self, path: Path, content: str, header: str) -> str:
        try:
            tree = ast.parse(content, filename=str(path))
        except SyntaxError as e:
            return f"{header}\n  (syntax error: {e})\n{self._generic_overview(content, '')}"

        parts: list[str] = [header]
        imports: list[str] = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = ", ".join(a.name for a in node.names[:5])
                if len(node.names) > 5:
                    names += f" +{len(node.names) - 5}"
                imports.append(f"{mod}: {names}")
        if imports:
            parts.append("  Imports: " + "; ".join(imports[:15]))
            if len(imports) > 15:
                parts.append(f"    ... +{len(imports) - 15} more")

        globals_: list[str] = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        globals_.append(f"{target.id} (L{node.lineno})")
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                globals_.append(f"{node.target.id} (L{node.lineno})")
        if globals_:
            parts.append("  Globals: " + ", ".join(globals_[:10]))

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = ", ".join(a.arg for a in node.args.args[:5])
                end = getattr(node, "end_lineno", node.lineno)
                parts.append(f"  def {node.name}({args})  L{node.lineno}-{end}")
            elif isinstance(node, ast.ClassDef):
                bases = ", ".join(
                    getattr(b, "id", getattr(b, "attr", "?")) for b in node.bases[:3]
                )
                end = getattr(node, "end_lineno", node.lineno)
                parts.append(f"  class {node.name}({bases})  L{node.lineno}-{end}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = ", ".join(a.arg for a in item.args.args[:5])
                        iend = getattr(item, "end_lineno", item.lineno)
                        parts.append(f"    def {item.name}({args})  L{item.lineno}-{iend}")
                    elif isinstance(item, ast.ClassDef):
                        parts.append(f"    class {item.name}  L{item.lineno}")
        return "\n".join(parts)

    @staticmethod
    def _js_overview(content: str, header: str) -> str:
        parts: list[str] = [header]
        patterns = [
            (r"^(?:export\s+)?(?:default\s+)?class\s+(\w+)", "class"),
            (r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)", "function"),
            (r"^(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(", "fn"),
            (r"^(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=", "const"),
            (r"^import\s+.*from\s+['\"]([^'\"]+)['\"]", "import"),
        ]
        for i, line in enumerate(content.splitlines(), 1):
            stripped = line.strip()
            for pat, kind in patterns:
                m = _re.match(pat, stripped)
                if m:
                    parts.append(f"  {kind} {m.group(1)}  L{i}")
                    break
        return "\n".join(parts)

    @staticmethod
    def _data_file_overview(content: str, header: str, suffix: str) -> str:
        parts: list[str] = [header]
        if suffix == ".json":
            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    parts.append("  Top-level keys: " + ", ".join(list(data.keys())[:20]))
                elif isinstance(data, list):
                    parts.append(f"  Array with {len(data)} items")
            except json.JSONDecodeError:
                parts.append("  (invalid JSON)")
        elif suffix in (".yaml", ".yml"):
            try:
                data = yaml.safe_load(content)
                if isinstance(data, dict):
                    parts.append("  Top-level keys: " + ", ".join(str(k) for k in list(data.keys())[:20]))
            except yaml.YAMLError:
                parts.append("  (invalid YAML)")
        else:
            for i, line in enumerate(content.splitlines()[:30], 1):
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    parts.append(f"  L{i}: {stripped[:80]}")
        return "\n".join(parts)

    @staticmethod
    def _generic_overview(content: str, header: str) -> str:
        lines = content.splitlines()
        parts: list[str] = []
        if header:
            parts.append(header)
        if len(lines) <= 20:
            parts.append("  (small file - full content advisable)")
            return "\n".join(parts)
        parts.append("  First 10 lines:")
        for i, line in enumerate(lines[:10], 1):
            parts.append(f"    {i:>4}: {line[:100]}")
        parts.append(f"  ... ({len(lines) - 20} lines omitted)")
        parts.append("  Last 10 lines:")
        for i, line in enumerate(lines[-10:], len(lines) - 9):
            parts.append(f"    {i:>4}: {line[:100]}")
        return "\n".join(parts)

    def _dir_overview(self, path: Path, depth: int = 2, include_structure: bool = True) -> str:
        parts: list[str] = [f"## Directory: {path}"]
        file_count = 0
        max_files = 100

        def _walk(p: Path, d: int, prefix: str) -> None:
            nonlocal file_count
            if d < 0 or file_count >= max_files:
                return
            try:
                entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            except PermissionError:
                parts.append(f"{prefix}  (permission denied)")
                return
            skip = {"__pycache__", "node_modules", ".git", "venv", ".venv", ".ryu"}
            for entry in entries:
                if entry.name.startswith(".") and entry.name not in (".env",):
                    continue
                if entry.name in skip:
                    continue
                if entry.is_dir():
                    parts.append(f"{prefix}{entry.name}/")
                    _walk(entry, d - 1, prefix + "  ")
                else:
                    file_count += 1
                    if file_count > max_files:
                        parts.append(f"{prefix}... (truncated at {max_files} files)")
                        return
                    try:
                        size = entry.stat().st_size
                    except OSError:
                        size = 0
                    try:
                        lc = sum(1 for _ in entry.open())
                    except (UnicodeDecodeError, PermissionError, OSError):
                        lc = 0
                    hint = ""
                    if include_structure and entry.suffix == ".py" and size < 500_000:
                        try:
                            tree = ast.parse(entry.read_text(), filename=str(entry))
                            classes = [n.name for n in ast.iter_child_nodes(tree) if isinstance(n, ast.ClassDef)]
                            funcs = [n.name for n in ast.iter_child_nodes(tree)
                                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                            syms: list[str] = []
                            if classes:
                                syms.append("cls: " + ", ".join(classes[:5]))
                            if funcs:
                                syms.append("fn: " + ", ".join(funcs[:5]))
                            if syms:
                                hint = "  [" + "; ".join(syms) + "]"
                        except (SyntaxError, UnicodeDecodeError):
                            pass
                    parts.append(f"{prefix}{entry.name}  ({lc}L, {size:,}B){hint}")

        _walk(path, depth, "  ")
        parts.append(f"\n  Total files shown: {min(file_count, max_files)}")
        return "\n".join(parts)

    def _load_project_metadata(self) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        if not metadata_path.exists():
            return ""
        try:
            metadata = json.loads(metadata_path.read_text())
            if not metadata:
                return ""
            lines = ["\n## Project Metadata"]
            for key, value in metadata.items():
                lines.append(f"- **{key}**: {value}")
            return "\n".join(lines)
        except (json.JSONDecodeError, FileNotFoundError):
            return ""

    def _expand_task_with_ai(self, task: dict[str, Any]) -> str:
        task_id = task["id"]
        title = task.get("title", "Untitled")
        description = task.get("description", "")
        
        expand_prompt = f"""You are a task decomposition expert. Break down the following task into 3-7 atomic subtasks.

TASK TO DECOMPOSE:
- ID: {task_id}
- Title: {title}
- Description:
{description}

REQUIREMENTS:
1. Each subtask should be atomic (completable in one focused work session)
2. Subtasks should be in logical order (dependencies flow naturally)
3. Each subtask needs a clear, actionable title (max 80 chars)
4. Each subtask needs a description explaining what to do and what "done" looks like
5. If a subtask depends on another, note it in the description

OUTPUT FORMAT (YAML):
Return ONLY valid YAML, nothing else. Format:
```yaml
subtasks:
  - title: "First subtask title"
    description: "What to do and definition of done"
    atomic: true
  - title: "Second subtask title"  
    description: "What to do and definition of done"
    atomic: true
```"""

        try:
            resp = self.api.send_message(
                [{"role": "user", "content": [{"type": "text", "text": expand_prompt}]}],
                system="You are a task decomposition expert. Output only valid YAML as requested."
            )
        except Exception as e:
            return f"Error calling API for task expansion: {e}"

        response_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                response_text += block.get("text", "")

        yaml_match = response_text
        if "```yaml" in response_text:
            yaml_match = response_text.split("```yaml")[1].split("```")[0]
        elif "```" in response_text:
            yaml_match = response_text.split("```")[1].split("```")[0]

        try:
            parsed = yaml.safe_load(yaml_match)
            subtasks = parsed.get("subtasks", [])
        except yaml.YAMLError as e:
            return f"Error parsing AI response as YAML: {e}\n\nRaw response:\n{response_text}"

        if not subtasks:
            return "Error: AI generated no subtasks"

        created = []
        for i, st in enumerate(subtasks, 1):
            st_title = st.get("title", f"Subtask {i}")
            st_desc = st.get("description", "")
            st_atomic = st.get("atomic", True)
            st_id = f"{task_id}-{i}"
            self._write_task_file(st_id, st_title, st_desc, st_atomic)
            created.append(f"  {st_id}: {st_title}")

        return f"Task {task_id} expanded into {len(created)} subtasks:\n" + "\n".join(created)

    def _generate_custom_system_prompt(self, project_desc: str, task_desc: str, domain: str) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        metadata = {}
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            pass

        meta_prompt = f"""You are a world-class prompt engineer. Your task is to create an exceptional, highly focused system prompt for an AI assistant.

CONTEXT:
- Domain: {domain}
- Project Description: {project_desc}
- Current Task: {task_desc or "General project work"}
- Project Metadata: {json.dumps(metadata, indent=2) if metadata else "None"}

REQUIREMENTS:
1. Create a system prompt that transforms the AI into a world-class expert in the specified domain
2. The prompt should be specific, actionable, and focused on excellence
3. Include domain-specific guidance, best practices, and quality standards
4. Incorporate the project context and goals naturally
5. The tone should be confident and expert, like the best practitioners in the field
6. Keep it concise but comprehensive (aim for 300-500 words)
7. Do NOT include generic filler - every sentence should add value
8. The prompt should make the AI an invaluable collaborator for this specific project

OUTPUT FORMAT:
Return ONLY the system prompt text, nothing else. No preamble, no explanation, just the prompt itself.
Start directly with "You are..." or similar."""

        try:
            resp = self.api.send_message(
                [{"role": "user", "content": [{"type": "text", "text": meta_prompt}]}],
                system="You are an expert prompt engineer. Generate only the requested system prompt, nothing else."
            )
        except Exception as e:
            return f"Error calling API to generate system prompt: {e}"

        custom_prompt = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                custom_prompt += block.get("text", "")

        if not custom_prompt.strip():
            return "Error: Generated prompt was empty"

        custom_prompt = custom_prompt.strip()

        tools_section = """

## Available Tools
- **bash**: Execute shell commands
- **str_replace_based_edit_tool**: View and edit files (view, create, str_replace, insert, undo_edit)
- **save**: Save work with version increment and git commit
- **clear_context**: Clear conversation context
- **get_user_input**: Request input from user
- **compact**: Compact context when nearing limits
- **sequence**: Execute multiple tools in sequence
- **update_metadata**: Update project metadata
- **set_system**: Generate custom system prompt (already done)

## Context Management
- Current context token count: {{ context_token_count }}
- Max context token count: {{ max_context_token_count }}
- Working Directory: `{{ cwd }}`
{{ project_metadata }}
"""
        full_prompt = custom_prompt + tools_section

        prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(full_prompt)

        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        mode_path.write_text(f"custom:{domain}")

        self.system_mode = "custom"

        return f"Custom system prompt generated and saved to {prompt_path}. It will be used for all subsequent interactions in this project."

    def _build_system_prompt(self) -> str:
        custom_prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        
        is_first_message = len(self.messages) <= 1
        
        if custom_prompt_path.exists():
            base_system = custom_prompt_path.read_text()
            self.system_mode = "custom"
        elif is_first_message and self.config.planner_prompt_template:
            base_system = self.config.planner_prompt_template
            self.system_mode = "plan"
        else:
            base_system = self.config.system_prompt_template or ""
            self.system_mode = "code"
        
        context_token_count = self.api.count_tokens_estimate(self.messages)
        
        base_system = base_system.replace("{{ current_datetime }}", datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z").strip())
        base_system = base_system.replace("{{ cwd }}", str(Path.cwd()))
        base_system = base_system.replace("{{ context_token_count }}", str(context_token_count))
        base_system = base_system.replace("{{ max_context_token_count }}", str(self.config.max_context_token_count))
        base_system = base_system.replace("{{ max_response_token_count }}", str(self.config.max_response_token_count))
        base_system = base_system.replace("{{ max_compaction_token_count }}", str(self.config.max_compaction_token_count))
        
        metadata_section = self._load_project_metadata()
        base_system = base_system.replace("{{ project_metadata }}", metadata_section)
        
        tools_list = getattr(self.config, "tools", []) or []
        if tools_list:
            tools_text_lines = ["\n\nAvailable tools (the model may choose to call these):"]
            for t in tools_list:
                name = t.get("name")
                desc = t.get("description", "")
                inp = t.get("input_schema", {})
                tools_text_lines.append(f"- {name}: {desc} Inputs: {inp}")
            base_system = base_system + "\n" + "\n".join(tools_text_lines)
        
        return base_system

    # --------------------- Conversation ---------------------
    def send_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
        self.messages, freed = self.context_mgr.auto_evict(self.messages)
        if freed:
            print(f"[context] Auto-evicted turns, freed ~{freed:,} tokens")
        try:
            augmented_system = self._build_system_prompt()
            resp = self.api.send_message(self.messages, system=augmented_system)
        except Exception as e:
            log.error("API error: %s", e)
            print(f"API error: {e}")
            return

        while True:
            assistant_content = resp.get("content", [])
            self.messages.append({"role": "assistant", "content": assistant_content})

            tool_uses = []
            for block in assistant_content:
                btype = block.get("type")
                if btype == "text":
                    text_block = block.get("text", "")
                    print(text_block)
                elif btype == "thinking":
                    log.debug("Thinking: %s", block.get("thinking", ""))
                    print("[thinking]", block.get("thinking", ""))
                elif btype == "tool_use":
                    tool_uses.append(block)

            # If there are no tool uses requested, we're done with this turn
            stop_reason = resp.get("stop_reason")
            if not tool_uses or stop_reason in ("end_turn", "stop_sequence"):
                break

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
            for tool_use in tool_uses:
                tool_id = tool_use.get("id")
                tool_name = tool_use.get("name")
                tool_input = tool_use.get("input", {}) or {}

                if tool_name == "clear_context":
                    tool_desc = self._format_tool_call(tool_name, tool_input)
                    log.info("Tool: %s", tool_desc)
                    print(f"[tool] {tool_desc}")
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": "Context cleared."})
                    self.messages = []
                    log.info("Context cleared")
                    print("[result] Context cleared")
                    context_cleared = True
                    break

                if tool_name == "compact":
                    tool_desc = self._format_tool_call(tool_name, tool_input)
                    log.info("Tool: %s", tool_desc)
                    print(f"[tool] {tool_desc}")
                    result = self._exec_tool_do(tool_use)
                    if result.startswith("__COMPACT__:"):
                        compaction_summary = result[len("__COMPACT__:"):]
                        log.info("Compacting context")
                        print("[result] Compacting context...")
                        compaction_triggered = True
                    else:
                        log.info("Compact result: %s", result)
                        print(f"[result] {result}")
                        tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result})
                    break

                tool_desc = self._format_tool_call(tool_name, tool_input)
                log.info("Tool: %s", tool_desc)
                print(f"[tool] {tool_desc}")

                result = self._exec_tool_do(tool_use)

                if result == "__CLEAR_CONTEXT__":
                    log.info("Context cleared")
                    print("[result] Context cleared")
                    context_cleared = True
                    break

                if result.startswith("__FINISH__:"):
                    finish_msg = result[len("__FINISH__:"):]
                    log.info("Finished: %s", finish_msg)
                    print(f"[result] Finished: {finish_msg}")
                    print("[finish] Context cleared.")
                    context_cleared = True
                    break

                if result.startswith("__COMPACT__:"):
                    compaction_summary = result[len("__COMPACT__:"):]
                    log.info("Compacting context")
                    print("[result] Compacting context...")
                    compaction_triggered = True
                    break

                if result:
                    result_preview = self._truncate_output(result, 200)
                    log.info("Result: %s", result_preview)
                    print(f"[result] {result_preview}")
                else:
                    log.info("Result: %s completed", tool_name)
                    print(f"[result] {tool_name} completed successfully")

                tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result if result else f"{tool_name} completed successfully."})

            if context_cleared:
                break

            if compaction_triggered:
                self._execute_compaction(compaction_summary)
                return

            if tool_results:
                self.messages.append({"role": "user", "content": tool_results})

            self.messages, freed = self.context_mgr.auto_evict(self.messages)
            if freed:
                print(f"[context] Auto-evicted turns, freed ~{freed:,} tokens")
            try:
                augmented_system = self._build_system_prompt()
                resp = self.api.send_message(self.messages, system=augmented_system)
            except Exception as e:
                log.error("API error after tool results: %s", e)
                print(f"API error while continuing after tool results: {e}")
                return

    def _execute_compaction(self, summary: str) -> None:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"compaction_{ts}.txt"
        path.write_text(summary)
        log.info("Compaction context saved to %s", path)

        self.messages = []
        self.messages.append({"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{summary}"}]})
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]})

        log.info("Context cleared and reset, continuing")
        self.send_user_message("Compaction complete. Continue.")

    def _build_crashover_context(self) -> str:
        """Build a focused context for crashover instead of dumping all messages.

        Includes: last 5 user text messages, last assistant text, and a summary
        of tools executed. Capped at ~50k tokens (~200k chars).
        """
        MAX_CHARS = 200_000
        parts: list[str] = []

        # Collect last assistant text response
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant":
                for block in (msg.get("content") or []):
                    if block.get("type") == "text" and block.get("text", "").strip():
                        parts.append(f"[Last assistant response]\n{block['text']}")
                        break
                if parts:
                    break

        # Collect last 5 user text messages (no tool_results)
        user_texts: list[str] = []
        for msg in reversed(self.messages):
            if msg.get("role") == "user":
                for block in (msg.get("content") or []):
                    if block.get("type") == "text" and block.get("text", "").strip():
                        user_texts.append(block["text"])
                        break
            if len(user_texts) >= 5:
                break
        user_texts.reverse()
        if user_texts:
            parts.append("[Recent user messages]\n" + "\n---\n".join(user_texts))

        # Summarize tools executed
        tool_names: list[str] = []
        for msg in self.messages:
            if msg.get("role") == "assistant":
                for block in (msg.get("content") or []):
                    if block.get("type") == "tool_use":
                        tool_names.append(block.get("name", "?"))
        if tool_names:
            parts.append(f"[Tools executed ({len(tool_names)} total)]\n" + ", ".join(tool_names))

        result = "\n\n".join(parts)
        if len(result) > MAX_CHARS:
            result = result[:MAX_CHARS] + "\n...(truncated)"
        return result

    def request_crashover(self) -> None:
        prompt = (
            "CONTEXT CRASHOVER REQUEST:\n"
            "Context must be cleared completely. Produce a short, structured summary\n"
            "that contains ONLY the essential facts required to continue work (bulleted), any pending tasks,\n"
            "and the minimal state needed for the next user instruction. Respond concisely with \n\n"
            "a short instruction set that will be re-sent after context is cleared.\n\n"
        )

        try:
            base_system = self.config.system_prompt_template or ""
            crashover_context = self._build_crashover_context()

            resp = self.api.send_message([
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": "I'll analyze the context and produce a summary."}]},
                {"role": "user", "content": [{"type": "text", "text": crashover_context}]}
            ], system=base_system)
        except Exception as e:
            log.error("Crashover API error: %s", e)
            return

        # Extract text
        summary_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                summary_text += block.get("text", "") + "\n"

        if not summary_text.strip():
            log.warning("Crashover: model returned no summary")
            return

        # Save summary
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"crashover_{ts}.txt"
        path.write_text(summary_text)
        log.info("Crashover summary saved to %s", path)

        # Sanitize messages: remove any tool_use/tool_result blocks, then clear
        sanitized_message = None
        for msg in reversed(self.messages):
            role = msg.get("role")
            content = msg.get("content", []) if isinstance(msg.get("content", []), list) else []
            if role == "user":
                non_tool = [c for c in content if c.get("type") != "tool_result"]
                if non_tool:
                    sanitized_message = {"role": "user", "content": non_tool}
                    break
            elif role == "assistant":
                non_tool = [c for c in content if c.get("type") != "tool_use"]
                if non_tool:
                    sanitized_message = {"role": "assistant", "content": non_tool}
                    break

        # Clear and re-add sanitized message and a special user note with summary
        self.messages = []
        if sanitized_message:
            self.messages.append(sanitized_message)

        # Add a user message carrying the crashover summary (so future turns have access)
        self.messages.append({"role": "user", "content": [{"type": "text", "text": "[CRASHOVER_SUMMARY]\n" + summary_text}]})


def main():
    parser = argparse.ArgumentParser(description="Ryu AI agent")
    parser.add_argument("-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER,
                        help="Execute a command non-interactively and exit")
    args = parser.parse_args()

    if args.exec_cmd:
        prompt = " ".join(args.exec_cmd)
        r = Ryu(allow_user_input=False)
        r.send_user_message(prompt)
    else:
        r = Ryu()
        r.repl()


if __name__ == "__main__":
    main()
