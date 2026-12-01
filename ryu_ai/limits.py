"""Per-model context and output ceilings.

THE BUG THIS FIXES (one flag, two symptoms): the token budget was a single
global pair of numbers -- ``max_context_token_count`` / ``max_response_token_count``
-- independent of which model was answering. Every model therefore inherited
whatever the operator typed once:

* Too large is *unsafe*. A 128k model budgeted at 200k does not fail early; it
  fails at the provider, mid-session, with a 400 after the prefix has already
  been paid for. ``gpt-4o`` (128k) and ``venice-uncensored-1-2`` (128k) are
  both reachable from the shipped packages.
* Too large on the *output* side is unsafe too, and more common: ``max_tokens``
  of 64k against a model that advertises 16k (``openai-gpt-oss-120b``) or 8k
  (``venice-uncensored-1-2``) is rejected outright -- the whole request, not
  just the truncated tail.
* Too small is the *common* case, and it is the one this module was first
  written wrong about. See THE RULE below.

THE RULE: the model's window **is** the budget. ``max_context_token_count`` is
set *from* the active model, raising it as readily as lowering it. A 1M model
gets a 1M budget; the number typed into config.yml is a leftover from whatever
model was active the day it was typed, not a preference. The first version of
this module clamped *down to* that number, which left a 1M window running at
200k -- 20% of capacity, evicting at 78% of that fifth. That is the bug, not
the fix.

The config value survives for one purpose: a model whose limit is *unknown* is
the only case where it is the sole evidence available.

Output is asymmetric, deliberately. ``max_tokens`` is a request parameter and
is clamped DOWN to the model's output ceiling (asking a 16k model for 64k
rejects the whole request, not just the tail). A model able to emit more than
we ask for is spare capacity, not waste -- so it is never raised.

WHERE LIMITS COME FROM
  1. A live catalogue, when the active backend serves one (OpenRouter). Exact
     ID first, then the longest registered prefix.
  2. :data:`KNOWN_LIMITS` -- a conservative table of ceilings verified against
     the vendors' own catalogues. Conservative is load-bearing: a wrong entry
     that is too *high* reintroduces the overflow this module exists to
     prevent, while one that is too low only costs headroom.
  3. Unknown model -> ``None``. No clamp, and callers must say "unknown"
     rather than invent a number. Guessing in this particular dimension is
     how a session dies at token 60,000 of 40,000.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .profiles import BACKEND_NAMES, PROFILES

#: A usable window smaller than this is not worth budgeting for: eviction and
#: compaction both need room to work with. When a model's advertised context
#: minus the reserved output falls below it, the reservation is reduced.
MIN_USABLE_WINDOW = 8_000

#: Never shrink the output reservation below this unless the whole context is
#: smaller -- some providers reject a ``max_tokens`` under a few hundred.
MIN_RESERVED = 1_024


@dataclass(frozen=True)
class ModelLimit:
    """What one model advertises: context window and maximum output."""

    context: int = 0
    max_output: int = 0
    source: str = ""

    def describe(self) -> str:
        ctx = f"{self.context:,}" if self.context else "?"
        out = f"{self.max_output:,}" if self.max_output else "?"
        return f"{ctx} ctx / {out} out ({self.source})"


#: Ceilings for models ryu names by default or by alias, verified against the
#: Venice model API and the OpenRouter catalogue (both read live, 2026-11-23).
#:
#: Deliberately ABSENT: every vendor whose numbers differ between the aggregator
#: and the direct API (Moonshot, Z.ai, DeepSeek direct, xAI, Groq, Mistral).
#: Those resolve to ``None`` and are left alone. A missing entry costs headroom;
#: a wrong one that runs high costs the session.
#:
#: Keys are lowercase prefixes; the longest match wins, so a dated sibling
#: (``deepseek-v4-1-flash-1017-ultrafast``) inherits its family row unless it
#: has one of its own -- and siblings with a *smaller* output cap get their own.
KNOWN_LIMITS: dict[str, ModelLimit] = {
    # -- Venice (live GET /api/v1/models) ---------------------------------
    "deepseek-v4-1-flash-1017-ultrafast": ModelLimit(1_000_000, 131_072, "venice catalogue"),
    "deepseek-v4-1-flash-1017": ModelLimit(1_000_000, 262_144, "venice catalogue"),
    "deepseek-v4-1-flash": ModelLimit(1_000_000, 262_144, "venice catalogue"),
    "deepseek-v4-flash": ModelLimit(1_000_000, 262_144, "venice catalogue"),
    "deepseek-v4-pro": ModelLimit(1_000_000, 262_144, "venice catalogue"),
    "deepseek-v3.2": ModelLimit(160_000, 32_768, "venice catalogue"),
    "zai-org-glm-4.7": ModelLimit(198_000, 16_384, "venice catalogue"),
    "openai-gpt-oss-120b": ModelLimit(128_000, 16_384, "venice catalogue"),
    "qwen3-coder-480b-a35b-instruct-turbo": ModelLimit(256_000, 65_536, "venice catalogue"),
    "venice-uncensored-1-2": ModelLimit(128_000, 8_192, "venice catalogue"),
    "kimi-k3": ModelLimit(1_000_000, 131_072, "venice catalogue"),
    # -- OpenAI -----------------------------------------------------------
    "gpt-4o": ModelLimit(128_000, 16_384, "openai docs"),
    "gpt-4.1": ModelLimit(1_047_576, 32_768, "openai docs"),
    "gpt-4-turbo": ModelLimit(128_000, 4_096, "openai docs"),
    # -- Google -----------------------------------------------------------
    "gemini-2.5-pro": ModelLimit(1_048_576, 65_536, "google docs"),
    "gemini-2.5-flash": ModelLimit(1_048_576, 65_535, "google docs"),
    "gemini-2.0-flash": ModelLimit(1_048_576, 8_192, "google docs"),
    # -- Anthropic --------------------------------------------------------
    # 200k is the documented non-beta window; the 1M variants need a beta
    # header ryu does not always send, so the conservative figure is used for
    # the 4.x generation. The 5-series (Claude Code subscription) is 1M.
    "claude-opus-5": ModelLimit(1_000_000, 128_000, "anthropic docs"),
    "claude-sonnet-5": ModelLimit(1_000_000, 128_000, "anthropic docs"),
    "claude-fable": ModelLimit(1_000_000, 128_000, "anthropic docs"),
    "claude-opus-4": ModelLimit(200_000, 64_000, "anthropic docs"),
    "claude-sonnet-4": ModelLimit(200_000, 64_000, "anthropic docs"),
    "claude-haiku-4": ModelLimit(200_000, 64_000, "anthropic docs"),
}


def _normalise(model: str) -> str:
    """Lowercase, and drop a backend prefix from ``backend:model`` ids.

    ``OpenAIBackend.build_model_id`` reports ``venice:deepseek-v4-1-flash-1017``;
    left attached, that prefix defeats every table match. Stripping it here is
    safe because no entry in the table (or any vendor catalogue) is namespaced.
    """
    key = (model or "").strip().lower()
    if ":" in key:
        head, _, tail = key.partition(":")
        # Only strip a known backend namespace, not a model id that legitimately
        # contains a colon (OpenRouter serves ``:free`` / ``:batch`` variants).
        if head in BACKEND_NAMES or head in PROFILES:
            key = tail
    return key


def lookup(model: str) -> ModelLimit | None:
    """Longest-prefix match in :data:`KNOWN_LIMITS`, or ``None``."""
    key = _normalise(model)
    if not key:
        return None
    best: tuple[int, ModelLimit] | None = None
    for prefix, limit in KNOWN_LIMITS.items():
        if key.startswith(prefix) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), limit)
    return best[1] if best else None


def from_registry(registry: object, model: str) -> ModelLimit | None:
    """Read a ceiling out of a live catalogue (``OpenRouterModelRegistry``).

    Duck-typed rather than imported: any object exposing ``get``/``models``
    with ``context_length``/``max_completion_tokens`` works, and the freebie
    store already has the same shape.
    """
    if registry is None:
        return None
    mid = _normalise(model)
    getter = getattr(registry, "get", None)
    entry = getter(model) or getter(mid) if callable(getter) else None
    if entry is None:
        # The catalogue may key a dated sibling (``…-1017-ultrafast``) that the
        # exact ID misses. Longest registered prefix wins, like the table.
        prefix = mid
        candidates = []
        pool = getattr(registry, "models", {}) or {}
        # The OpenRouter registry is keyed by id, so iterating it yields strings;
        # the freebie store is a list. Accept both shapes.
        if isinstance(pool, dict):
            pool = pool.values()
        for candidate in pool:
            cid = _normalise(getattr(candidate, "id", "") or "")
            if cid and prefix.startswith(cid):
                candidates.append((len(cid), candidate))
        if candidates:
            entry = max(candidates, key=lambda x: x[0])[1]
    if entry is None:
        return None
    ctx = int(getattr(entry, "context_length", 0) or 0)
    out = int(getattr(entry, "max_completion_tokens", 0) or 0)
    if not ctx and not out:
        return None
    return ModelLimit(ctx, out, "live catalogue")


def resolve_limit(backend: str, model: str, registry: object = None) -> ModelLimit | None:
    """Best available ceiling for *model* on *backend*, or ``None`` if unknown.

    The live catalogue wins over the static table: it is fetched, dated and
    refreshed by the operator, while the table is a fallback for backends that
    publish no machine-readable limits at all.
    """
    live = from_registry(registry, model)
    if live is not None:
        return live
    return lookup(model)


def apply_limits(config: Any, limit: ModelLimit | None) -> list[str]:
    """Make the model's advertised window THE budget. Returns change notes.

    THE MISTAKE THIS REPLACES: clamping *down to* the configured number left a
    1M model running at whatever was typed once -- 200k, i.e. 20% of capacity,
    evicting at 78% of that fifth. The window is not a preference to negotiate
    against; it is a property of the model. A 1M model gets a 1M budget.

    ``max_context_token_count`` is therefore SET from the model, raising or
    lowering it. The config value survives only as the fallback for a model
    whose limit is unknown -- the one case where it is the only evidence there
    is.

    ONE EXCEPTION: a value the operator wrote down explicitly (present in
    ``config.explicit``, i.e. ``~/.ryu/config.yml`` or a project's
    ``.ryu/config.yml``) that is SMALLER than the model's window is a cost
    ceiling, not a stale leftover. Overriding it upward spent 3x the context
    per request on a model whose window was 1M while the operator had asked for
    200k -- every call rebilled the extra prefix. Explicit and larger than the
    model still clamps DOWN (that direction is a real overflow bug).

    Output is asymmetric on purpose: ``max_tokens`` is a *request* parameter and
    is clamped DOWN to the model's output ceiling (asking a 16k model for 64k
    rejects the whole request). A model able to emit more than we ask for is
    fine; that is spare capacity, not waste. The reservation follows the same
    logic -- reserving room the model could never fill is pure loss.
    """
    notes: list[str] = []
    ctx = int(getattr(config, "max_context_token_count", 0) or 0)
    reserved = int(getattr(config, "max_response_token_count", 0) or 0)
    max_tokens = int(getattr(config, "max_tokens", 0) or 0)
    explicit = getattr(config, "explicit", None) or ()

    if limit is not None and limit.context:
        pinned_by_operator = "max_context_token_count" in explicit and 0 < ctx < limit.context
        if pinned_by_operator:
            notes.append(
                f"max_context_token_count kept at {ctx:,} (set explicitly; "
                f"the model's {limit.context:,} window would only raise cost, {limit.source})"
            )
        elif ctx != limit.context:
            verb = "raised" if limit.context > ctx else "lowered"
            notes.append(
                f"max_context_token_count {ctx:,} → {limit.context:,} "
                f"({verb} to the model's window, {limit.source})"
            )
            config.max_context_token_count = ctx = limit.context

    if limit is not None and limit.max_output:
        if max_tokens > limit.max_output:
            notes.append(
                f"max_tokens {max_tokens:,} → {limit.max_output:,} "
                f"(model output ceiling, {limit.source})"
            )
            config.max_tokens = max_tokens = limit.max_output
        if reserved > limit.max_output:
            notes.append(
                f"max_response_token_count {reserved:,} → {limit.max_output:,} "
                f"(model output ceiling, {limit.source})"
            )
            config.max_response_token_count = reserved = limit.max_output

    # A reservation bigger than the window leaves a negative usable budget, and
    # eviction divides by it -- an unknown model reaches this case just as
    # easily as a known one, so the guard must NOT live inside the branch above.
    # Shrink the reservation rather than the window: the window is the model's
    # capacity, the reservation is our own choice.
    if ctx > 0 and ctx - reserved < MIN_USABLE_WINDOW:
        floor = max(MIN_RESERVED, ctx // 4) if ctx >= MIN_RESERVED * 2 else max(1, ctx // 2)
        if reserved > floor:
            notes.append(
                f"max_response_token_count {reserved:,} → {floor:,} "
                f"(leaves a usable window inside {ctx:,} ctx)"
            )
            config.max_response_token_count = floor
            reserved = floor
        if ctx - reserved < MIN_USABLE_WINDOW:
            notes.append(
                f"max_context_token_count {ctx:,} is too small for reliable context "
                "management; expect early eviction"
            )
    return notes


def budget_report(config: Any, limit: ModelLimit | None) -> list[str]:
    """Rows describing where the budget came from."""
    if limit is None:
        return ["  model limit       unknown — using the configured budget"]
    return [f"  model limit       {limit.describe()}"]
