"""OpenRouter model registry with caching, alias generation, and filtering."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import MODEL_ALIASES, _OPENROUTER_FALLBACK_ALIASES

log = logging.getLogger("ryu")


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
        ("qwen", "qwen/qwen3.6-plus:free"),
    ]

    def __init__(self) -> None:
        self.models: dict[str, OpenRouterModel] = {}
        self.aliases: dict[str, str] = {}
        self._loaded = False

    # ── public API ────────────────────────────────────────────────────
    def load(self) -> None:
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
            self.aliases = dict(_OPENROUTER_FALLBACK_ALIASES)
        self._loaded = True

    def refresh(self) -> str:
        raw = self._fetch()
        if raw is None:
            return "Failed to fetch models from OpenRouter."
        self._write_cache(raw)
        self._parse(raw)
        self._build_aliases()
        MODEL_ALIASES["openrouter"] = dict(self.aliases)
        return f"Refreshed: {len(self.models)} models, {len(self.aliases)} aliases."

    def get(self, model_id: str) -> OpenRouterModel | None:
        return self.models.get(model_id)

    def search(self, query: str) -> list[OpenRouterModel]:
        q = query.lower()
        return [
            m for m in self.models.values()
            if q in m.id.lower() or q in m.name.lower()
        ]

    def free_models(self) -> list[OpenRouterModel]:
        return sorted(
            [m for m in self.models.values()
             if m.prompt_price == 0 and m.completion_price == 0],
            key=lambda m: (-m.context_length, m.id),
        )

    def by_price(self, limit: int = 30) -> list[OpenRouterModel]:
        paid = [m for m in self.models.values() if m.prompt_price > 0]
        return sorted(paid, key=lambda m: (m.prompt_price, m.completion_price))[:limit]

    def top_by(self, category: str, limit: int = 15) -> list[OpenRouterModel]:
        cat = category.lower().strip()
        pool = [m for m in self.models.values() if m.prompt_price >= 0]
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
            return pool[:limit]
        return []

    # ── cache I/O ─────────────────────────────────────────────────────
    def _read_cache(self) -> list[dict] | None:
        if not self.CACHE_FILE.exists():
            return None
        try:
            data = json.loads(self.CACHE_FILE.read_text())
            ts = data.get("fetched_at", 0)
            if time.time() - ts > self.CACHE_TTL:
                return None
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
        aliases: dict[str, str] = {}
        used_ids: set[str] = set()
        for short, preferred in self._PREFERRED_ALIASES:
            if preferred in self.models and preferred not in used_ids:
                aliases[short] = preferred
                used_ids.add(preferred)
                continue
            has_colon = ":" in preferred
            candidates = [
                m for m in self.models.values()
                if m.id.startswith(preferred)
                and (has_colon or ":" not in m.id)
                and m.id not in used_ids
            ]
            if candidates:
                best = min(candidates, key=lambda c: (len(c.id), -c.context_length))
                aliases[short] = best.id
                used_ids.add(best.id)
        self.aliases = aliases

    def format_model_line(self, model_id: str, is_active: bool = False) -> str:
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
