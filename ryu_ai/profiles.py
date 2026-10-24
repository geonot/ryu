"""Backend profiles: the five supported upstreams, as data.

A profile is everything that actually differs between the backends that speak
the same dialect — a base URL, a credential source, a default model, and which
optional features the endpoint offers. Behaviour lives in
:mod:`ryu_ai.dialects` and :mod:`ryu_ai.backends`; this module is a table.

Four of the five speak the OpenAI dialect. ``google`` is one of them because
Google publishes an OpenAI-compatible endpoint, so its old bespoke backend was
reduced to a ``base_url`` — see ``docs/backends.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Optional endpoint features. A backend checks these instead of testing its
#: own name, so adding an aggregator never means editing a conditional.
CATALOG = "catalog"  # live model list/detail/search
ROUTING = "routing"  # per-request upstream routing preferences
TRAITS = "traits"  # server-resolved model aliases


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
    notes: str = ""

    @property
    def backend_name(self) -> str:
        """``anthropic`` is one backend with two credential modes."""
        return "anthropic" if self.dialect == "anthropic" else "openai"

    def has(self, feature: str) -> bool:
        return feature in self.features


PROFILES: dict[str, Profile] = {
    "openai": Profile(
        name="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        env_var="OPENAI_API_KEY",
        default_model="gpt-4o",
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
        features=(CATALOG, ROUTING),
    ),
    "venice": Profile(
        name="venice",
        label="Venice AI",
        base_url="https://api.venice.ai/api/v1",
        env_var="VENICE_API_KEY",
        default_model="deepseek-v4-1-flash",
        features=(TRAITS,),
        aliases={
            "v4.1-flash": "deepseek-v4-1-flash",
            "glm-flash": "zai-org-glm-4.7-flash",
            "oss": "openai-gpt-oss-120b",
            "coder": "qwen3-coder-480b-a35b-instruct-turbo",
            "uncensored": "venice-uncensored-1-2",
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
BACKEND_NAMES = ["openai", "google", "openrouter", "venice", "anthropic"]


def get_profile(name: str) -> Profile | None:
    key = (name or "").strip().lower()
    return PROFILES.get(key)
