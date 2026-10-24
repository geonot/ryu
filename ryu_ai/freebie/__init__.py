"""freebie — Free OpenRouter model manager with quality ranking and smart fallback.

Quick start
-----------
    from ryu_ai.freebie import FreebieClient, refresh_free_models

    # One-time (or periodic) ranking refresh:
    refresh_free_models(api_key="sk-or-...")

    # Use the waterfall client in production:
    client = FreebieClient(api_key="sk-or-...")
    result = client.complete(
        messages=[{"role": "user", "content": "Explain quantum entanglement in one sentence."}]
    )
    print(result["content"])

Public API
----------
FreebieClient          – Waterfall LLM client (uses best free model, falls back on failure)
FreebieExhaustedError  – Raised when all models fail
FreeModelStore         – Load/save/query the ranked model list
RankedFreeModel        – Data class for a single ranked model
refresh_free_models    – Fetch + probe + persist ranked list
get_ranked_free_models – Read the current persisted ranking (no network)
"""

from .client import FreebieClient, FreebieExhaustedError, to_ryu_response
from .models import ProbeDetail, RankedFreeModel
from .ranker import refresh_free_models
from .store import FreeModelStore


def get_ranked_free_models(
    tools_required: bool = False,
    store: FreeModelStore | None = None,
) -> list[RankedFreeModel]:
    """Return the current persisted ranking without hitting the network.

    Args:
        tools_required: If True, only return models that support tool calling.
        store: Custom store instance (uses default ~/.ryu/freebie_models.json if None).
    """
    s = store or FreeModelStore()
    s.load()
    return s.get_ranked(tools_required=tools_required)


__all__ = [
    "FreebieClient",
    "FreebieExhaustedError",
    "to_ryu_response",
    "FreeModelStore",
    "RankedFreeModel",
    "ProbeDetail",
    "refresh_free_models",
    "get_ranked_free_models",
]
