"""Vendor-neutral request/response IR shared by every backend.

Why this module exists
----------------------
:meth:`ryu_ai.backends.Backend.send_message` takes a ``system`` argument that
was documented as ``str | None``. The only real producer,
``Ryu._build_system_blocks``, actually sent a *list of Anthropic content
blocks* with ``cache_control`` already baked in. Three consequences:

* every non-Anthropic backend had to call ``Backend._system_to_text`` to undo
  the Anthropic shaping, silently dropping the cache markers (three call
  sites);
* the IR therefore committed to one vendor's wire format before any backend
  had been selected;
* the split between the cacheable prefix and the per-turn tail was implicit.
  It lived in a synthetic message tagged ``_ryu_status``, then was hidden
  again by ``strip_internal_keys`` / ``_is_status_message``, and
  ``_with_message_cache_breakpoint`` did ``idx = -2`` arithmetic to
  compensate.

``SystemPrompt`` makes that split explicit and vendor-free. ``stable`` is the
cacheable prefix (identity, project metadata, commands) -- byte-identical
turn to turn within a session. ``volatile`` is everything that legitimately
changes every turn (live token count, cross-agent advisories). Each backend's
codec decides where the two halves land on the wire:

===========  ==========================================  =========================
dialect      ``stable`` goes to                             ``volatile`` goes to
===========  ==========================================  =========================
openai       ``messages[0] = {role: system, content: …}``    folded into stable
anthropic    ``system=[{type: text, cache_control: …}]``     trailing message
===========  ==========================================  =========================

The Anthropic placement is not cosmetic. It was measured (v294): across 1,219
recorded ``api_calls`` ``cache_read`` was 0 every time, because a ~1,692-token
volatile tail sitting *inside* ``system`` invalidated the prefix on every
request -- including the ~7,593-token tools block, the single largest cacheable
asset. Moving the tail into the message stream is what made caching work.
``SystemPrompt`` preserves that fix declaratively instead of by convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Anthropic ignores an ephemeral breakpoint on a prefix shorter than this.
#: The stable body alone is ~817 tokens, which is *under* the threshold -- it
#: only clears once ``tools`` are inside the cached prefix. Kept here as
#: documentation of why the breakpoint is placed on the stable block and not
#: on something smaller.
ANTHROPIC_MIN_CACHEABLE_TOKENS = 1024


@dataclass(frozen=True)
class SystemPrompt:
    """A system prompt split by cache lifetime, not by vendor.

    ``stable`` must be byte-identical across turns within a session or the
    cache prefix is invalidated. Do not put timestamps, token counts, or
    anything derived from the message list in it.

    ``volatile`` is the opposite: it is expected to change every turn.

    Invariant: ``stable + volatile`` is the full prompt a model should see.
    Neither half is optional in spirit -- a dialect that cannot express a
    breakpoint simply concatenates them.
    """

    stable: str = ""
    volatile: str = ""

    def __bool__(self) -> bool:
        return bool(self.stable or self.volatile)

    # -- adapters ---------------------------------------------------------

    def as_tuple(self) -> tuple[str, str]:
        """``(stable, volatile)`` -- the legacy ``_build_system_parts`` shape."""
        return self.stable, self.volatile

    def to_text(self) -> str:
        """Flat text for dialects with no structured system slot.

        Used by the OpenAI family, where the system turn is a single string
        and prompt caching (when present) is automatic prefix matching with
        no marker to place.
        """
        if not self.volatile:
            return self.stable
        if not self.stable:
            return self.volatile
        return f"{self.stable}\n\n{self.volatile}"

    def to_openai_messages(self) -> list[dict[str, Any]]:
        """``[{"role": "system", "content": …}]``, or ``[]`` when empty."""
        text = self.to_text()
        return [{"role": "system", "content": text}] if text else []

    def to_anthropic_blocks(self) -> list[dict[str, Any]]:
        """Anthropic ``system`` blocks: stable only, with the cache breakpoint.

        The volatile tail is deliberately absent -- the caller injects it into
        the message stream (``Ryu.messages_with_status``) so it lands *after*
        the moving message-tail breakpoint. See the module docstring.
        """
        if not self.stable:
            return []
        return [
            {
                "type": "text",
                "text": self.stable,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    @classmethod
    def coerce(cls, value: Any) -> SystemPrompt:
        """Accept every historical shape and normalise to the IR.

        Tolerated inputs, because a migration has to be incremental:

        * ``SystemPrompt`` -- returned unchanged
        * ``tuple``/``list`` of two strings -- ``(stable, volatile)``
        * ``str`` -- treated as fully stable (nothing to cache-split)
        * ``None`` / ``""`` -- empty prompt
        * ``list[dict]`` Anthropic content blocks -- text concatenated into
          ``stable``; any ``cache_control`` is assumed to mark the cacheable
          part and is honoured by treating the block as stable
        """
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, str):
            return cls(stable=value)
        if isinstance(value, tuple) and len(value) == 2:
            stable, volatile = value
            return cls(stable=str(stable or ""), volatile=str(volatile or ""))
        if isinstance(value, list):
            # Anthropic-shaped blocks, or a legacy (stable, volatile) pair.
            if len(value) == 2 and all(isinstance(v, str) for v in value):
                return cls(stable=value[0], volatile=value[1])
            pairs: list[tuple[str, bool]] = []
            for block in value:
                if isinstance(block, dict) and block.get("type") == "text":
                    pairs.append((block.get("text", ""), bool(block.get("cache_control"))))
                elif isinstance(block, str):
                    pairs.append((block, False))
            if not any(marked for _text, marked in pairs):
                # No breakpoint anywhere: nothing distinguishes the halves.
                return cls(stable="\n\n".join(t for t, _ in pairs if t))
            stable = "\n\n".join(t for t, marked in pairs if marked and t)
            volatile = "\n\n".join(t for t, marked in pairs if not marked and t)
            return cls(stable=stable, volatile=volatile)
        return cls(stable=str(value))


@dataclass(frozen=True)
class Block:
    """Placeholder for the neutral content-block vocabulary.

    Step 1 of the dialect migration only needs ``SystemPrompt``; blocks stay
    dicts on the wire until ``dialects/openai.py`` exists. Declared here so
    the target shape is visible: a dialect either encodes a block type or
    raises -- it must never silently drop one.

    [Not yet used]
    """

    type: str
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Message sanitizers
#
# These live in the IR rather than in ``backends`` because both dialects need
# them, and a dialect importing from ``backends`` would be a cycle. They are
# vendor-neutral: every wire format rejects the same poisoned shapes.
# ---------------------------------------------------------------------------

STATUS_MESSAGE_KEY = "_ryu_status"


def is_status_message(msg: Any) -> bool:
    """True for the ephemeral status tail (see :data:`STATUS_MESSAGE_KEY`)."""
    return bool(isinstance(msg, dict) and msg.get(STATUS_MESSAGE_KEY))


def strip_internal_keys(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop ryu-internal bookkeeping keys before a message list goes on the wire.

    Providers reject unknown top-level message keys, so this must run on every
    send path. Copies only the messages that actually carry one.
    """
    if not any(isinstance(m, dict) and STATUS_MESSAGE_KEY in m for m in messages):
        return messages
    return [{k: v for k, v in m.items() if k != STATUS_MESSAGE_KEY} if isinstance(m, dict) else m for m in messages]


def drop_empty_text_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove empty/whitespace-only text blocks before a send.

    Anthropic rejects the whole request with ``400 invalid_request_error:
    messages: text content blocks must be non-empty`` if ANY message carries a
    ``{"type": "text", "text": ""}`` block, and ryu used to mint exactly that
    as a placeholder in several paths. A single such turn poisons the
    conversation permanently, because the empty block is saved into session
    history and replayed on every subsequent send. Hence a boundary sanitizer
    rather than only a fix at the mint sites: it also repairs history loaded
    from disk.

    Safety: a message is dropped only when it becomes empty, which can happen
    only if it held nothing but empty text blocks. Messages carrying tool_use
    or tool_result blocks are never dropped, so pairing stays intact.
    """

    def _is_empty_text(b: Any) -> bool:
        return isinstance(b, dict) and b.get("type") == "text" and not str(b.get("text") or "").strip()

    def _needs_work(m: Any) -> bool:
        if not isinstance(m, dict):
            return False
        c = m.get("content")
        if isinstance(c, list):
            return any(_is_empty_text(b) for b in c)
        return isinstance(c, str) and not c.strip()

    if not any(_needs_work(m) for m in messages):
        return messages

    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        content = m.get("content")
        if isinstance(content, str):
            if content.strip():
                out.append(m)
            continue
        if not isinstance(content, list):
            out.append(m)
            continue
        kept = [b for b in content if not _is_empty_text(b)]
        if not kept:
            continue
        out.append({**m, "content": kept} if len(kept) != len(content) else m)
    return out
