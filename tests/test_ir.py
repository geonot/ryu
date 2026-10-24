"""Tests for the vendor-neutral SystemPrompt IR.

The point of this module is that the two halves of the system prompt have
*different cache lifetimes*, so the split must survive every legacy input
shape and must be placed by the dialect rather than pre-committed by core.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from ryu_ai.ir import ANTHROPIC_MIN_CACHEABLE_TOKENS, SystemPrompt


def test_to_text_joins_stable_and_volatile():
    p = SystemPrompt(stable="STABLE", volatile="VOL")
    assert p.to_text() == "STABLE\n\nVOL"


@pytest.mark.parametrize(
    ("stable", "volatile", "expected"),
    [
        ("S", "", "S"),
        ("", "V", "V"),
        ("", "", ""),
        ("S", "V", "S\n\nV"),
    ],
)
def test_to_text_handles_empty_halves(stable, volatile, expected):
    assert SystemPrompt(stable=stable, volatile=volatile).to_text() == expected


def test_openai_placement_folds_volatile_into_the_system_turn():
    """OpenAI has one string slot and automatic prefix caching, so both halves
    land in ``messages[0]`` and no marker is emitted."""
    msgs = SystemPrompt(stable="STABLE", volatile="VOL").to_openai_messages()
    assert msgs == [{"role": "system", "content": "STABLE\n\nVOL"}]
    assert "cache_control" not in str(msgs)


def test_openai_emits_no_message_when_prompt_is_empty():
    assert SystemPrompt().to_openai_messages() == []


def test_anthropic_placement_carries_only_the_stable_half():
    """The v294 regression: a volatile tail inside ``system`` invalidated the
    cache prefix on every request. It must never appear here."""
    blocks = SystemPrompt(stable="STABLE", volatile="VOL").to_anthropic_blocks()
    assert len(blocks) == 1
    assert blocks[0]["text"] == "STABLE"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "VOL" not in str(blocks)


def test_anthropic_placement_is_empty_without_a_stable_half():
    assert SystemPrompt(volatile="VOL").to_anthropic_blocks() == []


# -- coerce: every historical shape must normalise -----------------------


def test_coerce_passthrough():
    p = SystemPrompt(stable="A", volatile="B")
    assert SystemPrompt.coerce(p) is p


@pytest.mark.parametrize(
    ("value", "stable", "volatile"),
    [
        (None, "", ""),
        ("", "", ""),
        ("X", "X", ""),
        (("A", "B"), "A", "B"),
        (["A", "B"], "A", "B"),
        (("A", None), "A", ""),
    ],
)
def test_coerce_legacy_shapes(value, stable, volatile):
    p = SystemPrompt.coerce(value)
    assert (p.stable, p.volatile) == (stable, volatile)


def test_coerce_splits_blocks_at_the_cache_marker():
    """A breakpoint marks the end of the cacheable prefix, so marked blocks are
    stable and everything after them is volatile."""
    blocks = [
        {"type": "text", "text": "ONE", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "TWO"},
    ]
    p = SystemPrompt.coerce(blocks)
    assert (p.stable, p.volatile) == ("ONE", "TWO")


def test_coerce_without_a_marker_treats_everything_as_stable():
    blocks = [{"type": "text", "text": "ONE"}, {"type": "text", "text": "TWO"}]
    assert SystemPrompt.coerce(blocks).stable == "ONE\n\nTWO"


def test_coerce_ignores_non_text_blocks():
    blocks = [{"type": "text", "text": "KEEP"}, {"type": "image", "source": {}}]
    assert SystemPrompt.coerce(blocks).stable == "KEEP"


# -- invariants ----------------------------------------------------------


def test_as_tuple_roundtrips_the_legacy_builder_shape():
    assert SystemPrompt(stable="A", volatile="B").as_tuple() == ("A", "B")


def test_roundtrip_through_coerce_preserves_the_split():
    original = SystemPrompt(stable="STABLE", volatile="VOL")
    assert SystemPrompt.coerce(original.as_tuple()) == original


def test_frozen():
    """Callers pass this around; mutation would silently bust a cache."""
    p = SystemPrompt(stable="A")
    with pytest.raises(FrozenInstanceError):
        p.stable = "B"  # type: ignore[misc]


def test_truthiness_reflects_content():
    assert not SystemPrompt()
    assert SystemPrompt(stable="A")
    assert SystemPrompt(volatile="B")


def test_min_cacheable_threshold_is_documented_and_sane():
    """The constant explains why the breakpoint sits on the stable block; a
    silently wrong value would make the comment in ir.py misleading."""
    assert ANTHROPIC_MIN_CACHEABLE_TOKENS == 1024


# -- core integration ----------------------------------------------------


def test_core_ir_entry_point_respects_the_split(base_config):
    """``_system_prompt_ir`` must be the single seam core sends through, and it
    must round-trip ``_build_system_parts`` without collapsing the halves."""
    from ryu_ai.core import Ryu

    ryu = Ryu.__new__(Ryu)
    ryu.config = base_config
    ryu._build_system_parts = lambda: ("STABLE BODY", "VOLATILE ~123")  # type: ignore[method-assign]

    ir = Ryu._system_prompt_ir(ryu)
    assert ir.stable == "STABLE BODY"
    assert ir.volatile == "VOLATILE ~123"


def test_system_blocks_are_a_view_of_the_ir(base_config):
    """``_build_system_blocks`` is now an Anthropic-dialect *view* of the IR
    rather than the only way to express the split."""
    from ryu_ai.core import Ryu

    ryu = Ryu.__new__(Ryu)
    ryu.config = base_config
    ryu._build_system_parts = lambda: ("STABLE BODY", "VOLATILE ~123")  # type: ignore[method-assign]

    blocks = Ryu._build_system_blocks(ryu)
    assert blocks == SystemPrompt(stable="STABLE BODY", volatile="VOLATILE ~123").to_anthropic_blocks()
