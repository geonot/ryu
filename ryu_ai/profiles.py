"""Backend profiles: the supported upstreams, as data.

A profile is everything that actually differs between the backends that speak
the same dialect — a base URL, a credential source, a default model, and which
optional features the endpoint offers. Behaviour lives in
:mod:`ryu_ai.dialects` and :mod:`ryu_ai.backends`; this module is a table.

Four upstreams speak the OpenAI dialect. ``google`` is one of them because
Google publishes an OpenAI-compatible endpoint, so its old bespoke backend was
reduced to a ``base_url`` — see ``docs/backends.md``.

``LEGACY_ENDPOINTS`` is the second table: OpenAI-compatible vendors that are
not first-class backends but must keep working for configs written before
endpoints *were* backends (``moonshot``, ``groq``, ``ollama``, …). It carries
only what is needed to open a connection. No prices, no marketing copy —
``modelrank.py`` measures what things cost, and a hand-maintained price column
is the drift surface this refactor exists to delete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Optional endpoint features. A backend checks these instead of testing its
#: own name, so adding an aggregator never means editing a conditional.
CATALOG = "catalog"  # live model list/detail/search
ROUTING = "routing"  # per-request upstream routing preferences
TRAITS = "traits"  # server-resolved model aliases
CACHE_MARKERS = "cache_markers"  # forwards explicit cache_control breakpoints upstream

#: Accepted keys in a ``routing:`` block, with their required types. The block
#: is OpenRouter's ``provider`` object, passed through verbatim as
#: ``extra_body={"provider": ...}``.
#:
#: Validated rather than free-form, because a mistyped routing key silently
#: changes *which vendor serves and bills a request*. A no-op typo is
#: undebuggable after the fact: the request succeeds, from the wrong upstream.
ROUTING_KEYS: dict[str, type | tuple[type, ...]] = {
    "order": (list, tuple),
    "only": (list, tuple),
    "ignore": (list, tuple),
    "allow_fallbacks": bool,
    "require_parameters": bool,
    "data_collection": str,
    "sort": str,
}

#: Routing fields that must be a list of upstream slugs (not arbitrary values).
ROUTING_LIST_KEYS = frozenset({"order", "only", "ignore"})


@dataclass(frozen=True)
class Profile:
    """One upstream endpoint."""

    name: str
    base_url: str
    env_var: str
    default_model: str
    dialect: str = "openai"
    label: str = ""
    features: tuple[str, ...] = ()
    #: Anthropic only: which credential strategy this backend is configured for.
    auth: str = ""
    aliases: dict[str, str] = field(default_factory=dict)
    #: False for local servers that accept any (or no) credential. Derived
    #: defaults would be wrong for vLLM, which *can* take a key but must not
    #: require one.
    needs_key: bool = True
    notes: str = ""

    def has(self, feature: str) -> bool:
        return feature in self.features

    def resolve(self, model: str) -> str:
        """Expand a profile-local alias; empty input means the default model.

        Unknown IDs pass through untouched, because Venice's *traits*
        (``default``, ``most_uncensored``) are resolved server-side and must
        not be treated as typos.
        """
        if not model:
            return self.default_model
        return self.aliases.get(str(model).strip().lower(), model)


PROFILES: dict[str, Profile] = {
    "openai": Profile(
        name="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        env_var="OPENAI_API_KEY",
        default_model="gpt-4o",
    ),
    "codex": Profile(
        name="codex",
        label="Codex (ChatGPT login)",
        base_url="",
        env_var="",
        default_model="",
        dialect="codex",
        needs_key=False,
    ),
    "google": Profile(
        name="google",
        label="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        env_var="GOOGLE_API_KEY",
        default_model="gemini-2.5-pro",
        notes="Google publishes an OpenAI-compatible endpoint; no bespoke backend needed.",
    ),
    "openrouter": Profile(
        name="openrouter",
        label="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        env_var="OPENROUTER_API_KEY",
        default_model="openrouter/elephant-alpha",
        features=(CATALOG, ROUTING, CACHE_MARKERS),
    ),
    "venice": Profile(
        name="venice",
        label="Venice AI",
        base_url="https://api.venice.ai/api/v1",
        env_var="VENICE_API_KEY",
        default_model="deepseek-v4-1-flash-1017",
        features=(TRAITS, CACHE_MARKERS),
        aliases={
            "v4.1-flash": "deepseek-v4-1-flash-1017",
            "v4-flash": "deepseek-v4-flash-0731",
            "glm-4.7": "zai-org-glm-4.7",
            "glm-flash": "zai-org-glm-4.7-flash",
            "oss": "openai-gpt-oss-120b",
            "coder": "qwen3-coder-480b-a35b-instruct-turbo",
            "uncensored": "venice-uncensored-1-2",
            "reasoning": "kimi-k3",
        },
        notes=(
            "One key, ~124 tool-calling models, no content filter, zero retention. "
            "Traits (`default`, `default_code`, `most_uncensored`) are model IDs resolved "
            "server-side, not a routing policy. Keys must be sent in full, "
            "VENICE_ADMIN_KEY_ prefix included."
        ),
    ),
    "anthropic": Profile(
        name="anthropic",
        label="Anthropic",
        base_url="https://api.anthropic.com",
        env_var="ANTHROPIC_API_KEY",
        default_model="claude-sonnet-4-6",
        dialect="anthropic",
        auth="api_key",
    ),
    "anthropic-subscription": Profile(
        name="anthropic-subscription",
        label="Anthropic (Claude Pro/Max)",
        base_url="https://api.anthropic.com",
        env_var="CLAUDE_CODE_OAUTH_TOKEN",
        default_model="claude-sonnet-4-6",
        dialect="anthropic",
        auth="subscription",
        notes="Billed against the plan's usage window, not per token.",
    ),
}

#: Backend names a user may select. ``anthropic`` resolves to the credential
#: mode implied by the configured credentials.
BACKEND_NAMES = ["openai", "google", "openrouter", "venice", "anthropic", "codex"]


def get_profile(name: str) -> Profile | None:
    key = (name or "").strip().lower()
    return PROFILES.get(key)


# ---------------------------------------------------------------------------
# Legacy endpoints
# ---------------------------------------------------------------------------
#
# Vendors that speak the OpenAI dialect but are not one of the supported
# backends. They are not deleted because configs written against the old
# 16-row ``provider:`` table must keep opening a working client on upgrade.
#
# These rows carry a base URL, a credential env var and a default model, and
# nothing else. Deliberately absent: prices, tool-support flags and access
# prose. Prices drift, the old table's own docstring told readers to verify
# them before trusting them for anything financial, and ``modelrank.py``
# measures the same numbers from real API responses. A curated price column
# that nobody can verify is worse than no column.

LEGACY_ENDPOINTS: dict[str, Profile] = {
    "moonshot": Profile(
        name="moonshot",
        label="Moonshot AI (Kimi)",
        base_url="https://api.moonshot.ai/v1",
        env_var="MOONSHOT_API_KEY",
        default_model="kimi-k2-thinking",
        aliases={
            "k2": "kimi-k2-0905-preview",
            "k2-thinking": "kimi-k2-thinking",
            "k2-turbo": "kimi-k2-turbo-preview",
            "kimi": "kimi-k2-thinking",
            "latest": "kimi-latest",
        },
    ),
    "moonshot-cn": Profile(
        name="moonshot-cn",
        label="Moonshot AI (China endpoint)",
        base_url="https://api.moonshot.cn/v1",
        env_var="MOONSHOT_API_KEY",
        default_model="kimi-k2-thinking",
    ),
    "deepseek": Profile(
        name="deepseek",
        label="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        env_var="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
        aliases={"chat": "deepseek-chat", "reasoner": "deepseek-reasoner"},
    ),
    "zai": Profile(
        name="zai",
        label="Z.ai (GLM)",
        base_url="https://api.z.ai/api/paas/v4",
        env_var="ZAI_API_KEY",
        default_model="glm-4.6",
        aliases={"glm": "glm-4.6", "air": "glm-4.5-air", "flash": "glm-4-flash"},
    ),
    "groq": Profile(
        name="groq",
        label="Groq",
        base_url="https://api.groq.com/openai/v1",
        env_var="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
    ),
    "cerebras": Profile(
        name="cerebras",
        label="Cerebras",
        base_url="https://api.cerebras.ai/v1",
        env_var="CEREBRAS_API_KEY",
        default_model="llama-3.3-70b",
    ),
    "nvidia": Profile(
        name="nvidia",
        label="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        env_var="NVIDIA_API_KEY",
        default_model="nvidia/llama-3.3-nemotron-super-49b-v1",
    ),
    "chutes": Profile(
        name="chutes",
        label="Chutes (decentralised)",
        base_url="https://llm.chutes.ai/v1",
        env_var="CHUTES_API_KEY",
        default_model="deepseek-ai/DeepSeek-V3",
    ),
    "together": Profile(
        name="together",
        label="Together AI",
        base_url="https://api.together.xyz/v1",
        env_var="TOGETHER_API_KEY",
        default_model="deepseek-ai/DeepSeek-V3",
    ),
    "xai": Profile(
        name="xai",
        label="xAI (Grok)",
        base_url="https://api.x.ai/v1",
        env_var="XAI_API_KEY",
        default_model="grok-4",
    ),
    "mistral": Profile(
        name="mistral",
        label="Mistral",
        base_url="https://api.mistral.ai/v1",
        env_var="MISTRAL_API_KEY",
        default_model="mistral-large-latest",
    ),
    "ollama": Profile(
        name="ollama",
        label="Ollama (local)",
        base_url="http://127.0.0.1:11434/v1",
        env_var="",
        default_model="qwen2.5-coder:14b",
        needs_key=False,
    ),
    "lmstudio": Profile(
        name="lmstudio",
        label="LM Studio (local)",
        base_url="http://127.0.0.1:1234/v1",
        env_var="",
        default_model="local-model",
        needs_key=False,
    ),
    "vllm": Profile(
        name="vllm",
        label="vLLM (self-hosted)",
        base_url="http://127.0.0.1:8000/v1",
        env_var="VLLM_API_KEY",
        default_model="local-model",
        needs_key=False,
    ),
}

#: Spellings that resolve to an endpoint. Kept short on purpose: every entry
#: is a second name for one thing, which is the cost this refactor is paying
#: down, not adding to.
LEGACY_ALIASES: dict[str, str] = {
    "kimi": "moonshot",
    "moonshotai": "moonshot",
    "glm": "zai",
    "z-ai": "zai",
    "z.ai": "zai",
    "zhipu": "zai",
    "ds": "deepseek",
    "nim": "nvidia",
    "grok": "xai",
    "local": "ollama",
    "lm-studio": "lmstudio",
    "venice-ai": "venice",
    "veniceai": "venice",
}


def get_endpoint(name: str) -> Profile | None:
    """Resolve a profile OR a legacy endpoint name (aliases included).

    Aliases are resolved before lookup and may point at either table, so
    ``veniceai`` reaches the ``venice`` profile and ``kimi`` reaches the
    ``moonshot`` legacy row. The five supported profiles win ties, so a legacy
    row can never shadow a backend.
    """
    key = (name or "").strip().lower()
    target = LEGACY_ALIASES.get(key, key)
    return PROFILES.get(target) or LEGACY_ENDPOINTS.get(target)


# ---------------------------------------------------------------------------
# Custom endpoints
# ---------------------------------------------------------------------------


def with_base_url(profile: Profile, base_url: str) -> Profile:
    """Re-point ``profile`` at a user-supplied OpenAI-compatible endpoint.

    This is the generic escape hatch the design doc asked for, and it
    deliberately adds no sixth profile. ``backend:`` already selects the
    *dialect and credential shape*; ``base_url:`` selects the *endpoint*. A
    synthetic ``openai-compat`` profile would have to carry empty strings for
    every field it does not know (env var, default model, aliases) and would
    be the only profile whose identity is a shape rather than a vendor —
    i.e. a sixth special case, not a generalisation.

    ``needs_key`` is set False because the endpoint is unknown to us. A
    corporate gateway that wants no key must not be rejected at startup with
    "No API key for backend 'venice'", which names the wrong thing entirely;
    a key is still sent when one is configured. The cost is that a missing key
    on a gateway that *does* want one surfaces as a 401 at request time.
    """
    import dataclasses

    url = (base_url or "").strip()
    if not url:
        return profile
    if not url.startswith(("http://", "https://")):
        raise ValueError(
            f"base_url must start with http:// or https://, got '{url}'. "
            "A bare host defaults to https in a browser but not in an HTTP client."
        )
    if "#" in url or " " in url:
        raise ValueError(f"base_url '{url}' contains a space or fragment — check for a stray quote.")
    return dataclasses.replace(profile, base_url=url, needs_key=False)


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def normalise_routing(value: Any) -> dict[str, Any] | None:
    """Validate a ``routing:`` config block. Returns ``None`` for empty.

    Raises ``ValueError`` on an unknown key or wrong type instead of dropping
    it. A routing typo does not fail loudly on its own: the request still
    succeeds, served by whichever upstream the (unapplied) preference did not
    exclude, and the only symptom is an unexpectedly different bill. Silent
    no-ops in this particular field are not survivable.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            f"routing: must be a mapping, got {type(value).__name__}. "
            f"Valid keys: {', '.join(sorted(ROUTING_KEYS))}."
        )
    if not value:
        return None
    out: dict[str, Any] = {}
    for raw_key, raw_val in value.items():
        key = str(raw_key).strip().lower()
        if key not in ROUTING_KEYS:
            raise ValueError(
                f"routing: unknown key '{raw_key}'. Valid keys: {', '.join(sorted(ROUTING_KEYS))}."
            )
        expected = ROUTING_KEYS[key]
        if not isinstance(raw_val, expected):
            names = (
                expected.__name__
                if isinstance(expected, type)
                else "/".join(t.__name__ for t in expected)
            )
            raise ValueError(f"routing.{key}: expected {names}, got {type(raw_val).__name__}.")
        if key in ROUTING_LIST_KEYS:
            assert isinstance(raw_val, (list, tuple))  # ROUTING_KEYS types every list key
            items = [str(x).strip() for x in raw_val if str(x).strip()]
            if not items:
                raise ValueError(f"routing.{key}: needs at least one upstream slug.")
            out[key] = items
        elif key == "sort" and raw_val not in ("price", "throughput", "latency"):
            raise ValueError(
                f"routing.sort: expected price|throughput|latency, got '{raw_val}'."
            )
        elif key == "data_collection" and raw_val not in ("allow", "deny"):
            raise ValueError(f"routing.data_collection: expected allow|deny, got '{raw_val}'.")
        else:
            out[key] = raw_val
    return out or None
