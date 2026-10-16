"""OpenAI-compatible provider table for the ``compat`` backend.

Almost every frontier lab that is not Anthropic/Google now ships an
OpenAI-compatible ``/chat/completions`` endpoint. Writing a bespoke backend
class per vendor is waste: the only things that actually differ are the base
URL, the env var holding the key, the default model, and a couple of quirks
(whether tools are supported, whether an anonymous/local mode needs no key).

This module encodes exactly those differences so `/provider <name>` can point
one client at any of them.

Cost figures are USD per 1M tokens, input/output, recorded for routing
decisions rather than billing; verify against the vendor before trusting
them for anything financial.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible upstream."""

    name: str
    base_url: str
    env_var: str
    default_model: str
    label: str = ""
    aliases: dict[str, str] = field(default_factory=dict)
    price_in: float = 0.0
    price_out: float = 0.0
    tools: bool = True
    needs_key: bool = True
    access: str = ""
    notes: str = ""


PROVIDERS: dict[str, Provider] = {
    "moonshot": Provider(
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
        price_in=0.60,
        price_out=2.50,
        access=(
            "Direct Moonshot key (platform.moonshot.ai) is the cheapest path; "
            "context-caching cuts repeat-prefix cost ~10x, which matters a lot "
            "for an agent that resends a large system prompt every turn. "
            "Also reachable via OpenRouter as moonshotai/kimi-k2-thinking."
        ),
        notes="256K context, strong interleaved tool-use; cn endpoint api.moonshot.cn.",
    ),
    "moonshot-cn": Provider(
        name="moonshot-cn",
        label="Moonshot AI (China endpoint)",
        base_url="https://api.moonshot.cn/v1",
        env_var="MOONSHOT_API_KEY",
        default_model="kimi-k2-thinking",
        price_in=0.60,
        price_out=2.50,
        access="Same keys as `moonshot`, mainland-China routing.",
    ),
    "deepseek": Provider(
        name="deepseek",
        label="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        env_var="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
        aliases={"chat": "deepseek-chat", "reasoner": "deepseek-reasoner"},
        price_in=0.27,
        price_out=0.41,
        access=(
            "Off-peak discount window (UTC 16:30–00:30) cuts prices ~50-75%; "
            "for unattended overnight drives this is the single cheapest "
            "competent tool-caller available."
        ),
    ),
    "zai": Provider(
        name="zai",
        label="Z.ai (GLM)",
        base_url="https://api.z.ai/api/paas/v4",
        env_var="ZAI_API_KEY",
        default_model="glm-4.6",
        aliases={"glm": "glm-4.6", "air": "glm-4.5-air", "flash": "glm-4-flash"},
        price_in=0.40,
        price_out=1.75,
        access=(
            "GLM Coding Plan is a flat monthly subscription with a very high "
            "call quota aimed squarely at coding agents — effectively "
            "unmetered for a single-developer harness. `glm-4-flash` tiers "
            "have historically been free."
        ),
    ),
    "groq": Provider(
        name="groq",
        label="Groq",
        base_url="https://api.groq.com/openai/v1",
        env_var="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
        price_in=0.59,
        price_out=0.79,
        access=(
            "Free tier with generous rate limits and no card. Latency is the "
            "product: sub-second first token makes it the right choice for "
            "ryu's cheap inner calls (task_expand, memory consolidation, "
            "commit messages) even when quality is mid."
        ),
    ),
    "cerebras": Provider(
        name="cerebras",
        label="Cerebras",
        base_url="https://api.cerebras.ai/v1",
        env_var="CEREBRAS_API_KEY",
        default_model="llama-3.3-70b",
        price_in=0.60,
        price_out=0.80,
        access="Free tier with a daily token allowance; ~2000 tok/s output.",
    ),
    "nvidia": Provider(
        name="nvidia",
        label="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        env_var="NVIDIA_API_KEY",
        default_model="nvidia/llama-3.3-nemotron-super-49b-v1",
        price_in=0.0,
        price_out=0.0,
        access=(
            "build.nvidia.com grants free API credits on signup and hosts "
            "most open-weight frontier models. Nemotron variants also appear "
            "on OpenRouter's free tier at up to 1M context."
        ),
    ),
    "chutes": Provider(
        name="chutes",
        label="Chutes (decentralised)",
        base_url="https://llm.chutes.ai/v1",
        env_var="CHUTES_API_KEY",
        default_model="deepseek-ai/DeepSeek-V3",
        price_in=0.0,
        price_out=0.0,
        access="Low/no-cost open-weight serving; availability is variable.",
    ),
    "together": Provider(
        name="together",
        label="Together AI",
        base_url="https://api.together.xyz/v1",
        env_var="TOGETHER_API_KEY",
        default_model="deepseek-ai/DeepSeek-V3",
        price_in=0.60,
        price_out=1.70,
        access="Signup credit; broad open-weight catalogue.",
    ),
    "xai": Provider(
        name="xai",
        label="xAI (Grok)",
        base_url="https://api.x.ai/v1",
        env_var="XAI_API_KEY",
        default_model="grok-4",
        price_in=3.0,
        price_out=15.0,
        access="Periodic free-credit programmes; long context.",
    ),
    "mistral": Provider(
        name="mistral",
        label="Mistral",
        base_url="https://api.mistral.ai/v1",
        env_var="MISTRAL_API_KEY",
        default_model="mistral-large-latest",
        price_in=2.0,
        price_out=6.0,
        access="Free experimental tier on la Plateforme with rate limits.",
    ),
    "openai": Provider(
        name="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        env_var="OPENAI_API_KEY",
        default_model="gpt-4o",
        price_in=2.5,
        price_out=10.0,
    ),
    # Venice is aggregator-SHAPED (one key, ~124 models, server-resolved
    # "traits"), which invites the question "why isn't this a backend like
    # openrouter?". Answer, so it isn't re-filed as a bug: a bespoke backend
    # earns its class when the harness talks to it BEYOND /chat/completions.
    # OpenRouterBackend uniquely owns a live OpenRouterModelRegistry that powers
    # /models, /model info, /cheap and /free — capital no compat vendor has.
    # Venice differs from Moonshot in exactly base URL, key env var, default
    # model and alias table, which is the definition of a compat provider. A
    # VeniceBackend would be CompatBackend with a different string. If Venice's
    # catalogue is ever wanted live (its own /models endpoint), the seam is an
    # optional registry hook on Provider/CompatBackend — not a new class.
    "venice": Provider(
        name="venice",
        label="Venice AI",
        base_url="https://api.venice.ai/api/v1",
        env_var="VENICE_API_KEY",
        default_model="deepseek-v4-1-flash",
        aliases={
            "v4.1-flash": "deepseek-v4-1-flash",
            "glm-4.7": "zai-org-glm-4.7",
            "glm-flash": "zai-org-glm-4.7-flash",
            "oss": "openai-gpt-oss-120b",
            "coder": "qwen3-coder-480b-a35b-instruct-turbo",
            "v4-flash": "deepseek-v4-flash-0731",
            "uncensored": "venice-uncensored-1-2",
            "reasoning": "kimi-k3",
        },
        price_in=0.30,
        price_out=1.20,
        access=(
            "Privacy-first, uncensored gateway: one OpenAI-compatible key "
            "reaches ~124 tool-calling models spanning anonymized, private, "
            "TEE, and E2EE tiers with zero data retention. Any model ID works, "
            "and so do Venice *traits* — `default`, `default_code`, "
            "`most_uncensored` — which track the current best model for that "
            "role. No content filter, so it is the right home for prompts a "
            "frontier lab would refuse; the tradeoff is that the uncensored "
            "small models are weaker tool-callers than the GLM/Qwen flagships."
        ),
        notes=(
            "Default `deepseek-v4-1-flash` = 1M context, verified tool calling "
            "and reasoning, cheap enough for unattended drives. Keys must be "
            "sent in FULL, `VENICE_ADMIN_KEY_…` prefix included — the bare "
            "suffix is rejected. Image/TTS/embeddings endpoints also exist but "
            "are outside the chat backend's scope."
        ),
    ),
    "ollama": Provider(
        name="ollama",
        label="Ollama (local)",
        base_url="http://127.0.0.1:11434/v1",
        env_var="",
        default_model="qwen2.5-coder:14b",
        price_in=0.0,
        price_out=0.0,
        needs_key=False,
        access=(
            "Zero marginal cost and zero data egress. Realistic ceiling for "
            "ryu's full tool loop on a 24GB card is a 14–32B coder model; "
            "below ~14B, multi-tool turns degrade into malformed tool JSON."
        ),
    ),
    "lmstudio": Provider(
        name="lmstudio",
        label="LM Studio (local)",
        base_url="http://127.0.0.1:1234/v1",
        env_var="",
        default_model="local-model",
        price_in=0.0,
        price_out=0.0,
        needs_key=False,
        access="Local GUI server, OpenAI-compatible.",
    ),
    "vllm": Provider(
        name="vllm",
        label="vLLM (self-hosted)",
        base_url="http://127.0.0.1:8000/v1",
        env_var="VLLM_API_KEY",
        default_model="local-model",
        price_in=0.0,
        price_out=0.0,
        needs_key=False,
        access="Self-hosted batch server; best throughput for local fleets.",
    ),
}

PROVIDER_ALIASES: dict[str, str] = {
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


def get_provider(name: str) -> Provider | None:
    key = (name or "").strip().lower()
    key = PROVIDER_ALIASES.get(key, key)
    return PROVIDERS.get(key)


def provider_names() -> list[str]:
    return sorted(PROVIDERS)


def resolve_model(provider: Provider, model: str) -> str:
    """Expand a provider-local alias (``k2`` → ``kimi-k2-0905-preview``)."""
    if not model:
        return provider.default_model
    return provider.aliases.get(model.strip().lower(), model)


def format_provider_table(active: str = "", key_lookup=None) -> str:
    """Render the provider table with per-provider key availability.

    ``key_lookup`` is a callable ``(env_var) -> bool`` so the caller can
    decide whether "configured" means an env var, a config field, or both.
    """
    import os

    if key_lookup is None:

        def key_lookup(env: str) -> bool:
            return bool(os.environ.get(env, ""))

    rows: list[str] = ["OpenAI-compatible providers (use with `/backend compat`):", ""]
    rows.append(f"  {'name':<12} {'$/Mtok in/out':<15} {'key':<14} endpoint")
    for name in provider_names():
        p = PROVIDERS[name]
        mark = "→" if name == active else " "
        if not p.needs_key:
            key_state = "not needed"
        elif key_lookup(p.env_var):
            key_state = "configured"
        else:
            key_state = f"${p.env_var}"
        price = "free/local" if (p.price_in == 0 and p.price_out == 0) else f"{p.price_in:g}/{p.price_out:g}"
        rows.append(f"{mark} {name:<12} {price:<15} {key_state:<14} {p.base_url}")
    rows.append("")
    rows.append("Access notes (`/provider <name>` for the full entry):")
    for name in ("moonshot", "deepseek", "zai", "groq", "nvidia", "venice", "ollama"):
        p = PROVIDERS[name]
        if p.access:
            first = p.access.split(".")[0].strip()
            rows.append(f"  {name:<10} {first}.")
    return "\n".join(rows)


def format_provider_detail(p: Provider, has_key: bool) -> str:
    lines = [
        f"{p.name}  —  {p.label or p.name}",
        f"  endpoint      {p.base_url}",
        f"  default model {p.default_model}",
        f"  api key       {'(none needed)' if not p.needs_key else p.env_var + (' ✓ configured' if has_key else ' ✗ missing')}",
        f"  price $/Mtok  in {p.price_in:g} / out {p.price_out:g}",
        f"  tool calling  {'yes' if p.tools else 'no'}",
    ]
    if p.aliases:
        lines.append("  aliases       " + ", ".join(f"{k}→{v}" for k, v in p.aliases.items()))
    if p.access:
        lines.append("")
        lines.append("  access: " + p.access)
    if p.notes:
        lines.append("  notes:  " + p.notes)
    return "\n".join(lines)
