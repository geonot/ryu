"""Wire-format codecs.

A *dialect* is a stateless codec: it turns the neutral request into a
provider payload and turns the provider's reply back into a ryu response. It
performs no I/O, holds no credentials and never retries — that is the
backend's job (see ``ryu_ai.backends``).

Why pure functions rather than an ABC: this repo already tried the object
shape. ``_to_openai_messages`` / ``_to_openai_tools`` / ``_to_gemini_messages``
/ ``_to_gemini_tools`` were written as dialect methods and then called from
*nowhere* — zero call sites each — while the free functions did the work.
With two dialects, an ABC adds a layer and buys nothing.
"""

from .anthropic import AnthropicDialect
from .openai import OpenAIDialect

__all__ = ["AnthropicDialect", "OpenAIDialect", "get_dialect"]


def get_dialect(name: str):
    """Look up a dialect by its profile name (``openai`` / ``anthropic``)."""
    key = (name or "").strip().lower()
    if key == "anthropic":
        return AnthropicDialect
    if key == "openai":
        return OpenAIDialect
    raise ValueError(f"Unknown dialect '{name}'. Available: openai, anthropic")
