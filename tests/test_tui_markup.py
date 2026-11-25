"""Regression: tool output containing markup-shaped tokens must not crash render.

ToolBlock feeds the tool-call preview / result summary into a Textual
``Collapsible`` title, which is run through ``Content.from_text()`` — a console
*markup* parser. Tool output (notably memory values) can contain markup-shaped
tokens like ``[link=``, ``[/]``, ``[/bold]`` that previously raised
``MarkupError`` ("Expected markup value (found ...)") mid-render. The fix wraps
titles in a literal ``Content`` so they are never markup-parsed.
"""

from __future__ import annotations

import pytest

tui = pytest.importorskip("tui")
from textual.content import Content  # noqa: E402

NASTY = [
    "memory get: [link='la beled value' with brackets " + "x" * 120,
    "result with a closing tag [/] and more text " + "y" * 120,
    "x[/bold] mismatched " + "z" * 120,
    "[on red]styled[/on red] " + "w" * 120,
    "balanced [decision] short",
    "list[0]='la'",
]


def _renderable(content) -> None:
    """Assert a Collapsible would accept this title without a MarkupError."""
    Content.from_text(content)


@pytest.mark.parametrize("text", NASTY)
def test_result_summary_never_markup_parses(text):
    block = tui.ToolBlock("memory", output=text)
    summary = block._get_summary()
    assert isinstance(summary, Content)
    _renderable(summary)


@pytest.mark.parametrize("text", NASTY)
def test_command_preview_never_markup_parses(text):
    block = tui.ToolBlock("memory", output="ok", full_command=text)
    preview = block._command_preview()
    assert isinstance(preview, Content)
    _renderable(preview)


def test_border_title_is_safe_bare_name():
    block = tui.ToolBlock("memory(action='get', key='[link=foo')")
    assert "[" not in str(block.border_title)
    assert str(block.border_title) == "memory"


def test_short_output_summary_is_content():
    block = tui.ToolBlock("bash", output="done")
    assert isinstance(block._get_summary(), Content)
    block_running = tui.ToolBlock("bash", output=None)
    assert isinstance(block_running._get_summary(), Content)


def test_update_output_before_collapsible_composes():
    """Regression: NoMatches('ToolOutput') on a mounted-but-uncomposed block.

    ``ToolBlock.update_output`` used to fetch the text widget with
    ``Collapsible.query_one(ToolOutput)``.  A block can be mounted while its
    inner ``Collapsible`` has not composed its children yet, which raised
    ``NoMatches: No nodes match 'ToolOutput' on Collapsible(classes='-collapsed')``
    mid-turn.  ``compose()`` is consumed here without mounting anything.
    """
    block = tui.ToolBlock("bash", output=None)
    list(block.compose())
    block.update_output("tail of the streamed output")
    assert str(block._out_widget.text) == "tail of the streamed output"
    assert "tail of the streamed output" in str(block._out_collapsible.title)

    # A never-composed block stays a no-op beyond updating its stored state.
    fresh = tui.ToolBlock("bash", output=None)
    fresh.update_output("still fine")
    assert fresh.output == "still fine"
