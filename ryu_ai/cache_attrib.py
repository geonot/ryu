"""Per-call prompt-cache miss attribution.

Each API call records a cheap fingerprint of what it sent (model, system,
tools, per-message hashes). When the next call reads far less from cache
than its prompt size, ``classify`` compares the two fingerprints and names
the cause, so trace consumers can tell a TTL expiry from a prefix edit.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

TTL_S = 300.0
MISS_RATIO = 0.5


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _h(obj: Any) -> str:
    raw = json.dumps(_strip(obj), sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:12]


def fingerprint(model: str, system: Any, tools: Any, messages: list[Any]) -> dict[str, Any]:
    return {
        "model": model or "",
        "sys_hash": _h(system),
        "tools_hash": _h(tools),
        "msg_hashes": [_h(m) for m in messages or []],
    }


def first_divergence(prev: list[str], cur: list[str]) -> int | None:
    """Index of the first message of ``prev``'s cacheable history that differs.

    The last message of ``prev`` is the volatile tail (status / new input) and
    is expected to change, so only ``prev[:-1]`` must be a prefix of ``cur``.
    """
    stable = prev[:-1]
    for i, h in enumerate(stable):
        if i >= len(cur) or cur[i] != h:
            return i
    return None


def is_miss(cache_read: int, prompt_tokens: int) -> bool:
    return prompt_tokens > 0 and cache_read < MISS_RATIO * prompt_tokens


def classify(
    prev: dict[str, Any] | None,
    cur: dict[str, Any],
    gap_s: float | None,
    cache_read: int,
    prompt_tokens: int,
) -> str | None:
    """Name the cause of a cache miss, or ``None`` when the call was a hit."""
    if not is_miss(cache_read, prompt_tokens):
        return None
    if prev is None:
        return "first_call"
    if prev.get("model") != cur.get("model"):
        return "model_switch"
    if prev.get("tools_hash") != cur.get("tools_hash"):
        return "prefix_changed:tools"
    if prev.get("sys_hash") != cur.get("sys_hash"):
        return "prefix_changed:system"
    idx = first_divergence(prev.get("msg_hashes") or [], cur.get("msg_hashes") or [])
    if idx is not None:
        return f"prefix_changed:history@{idx}"
    if gap_s is not None and gap_s > TTL_S:
        return "ttl_gap"
    return "unexplained"
