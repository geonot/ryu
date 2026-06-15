"""Lock in the TUI panel-resize / file-paging hotkey resolution.

The history here is painful: ctrl+[ is literally ESC at the terminal layer
(so it was triggering "escape = close file"), and ctrl+arrow / ctrl+punct are
mangled by VTE. The scheme is now alt+<letter> (h/l resize, j/k page) with
function-key aliases (f5-f8), resolved robustly across terminal encodings.
"""

from __future__ import annotations

import pytest

# tui.py lives at the repo root, not inside ryu_ai.
tui = pytest.importorskip("tui")
RyuTUI = tui.RyuTUI


class _Event:
    def __init__(self, key, character=None, meta=False, alt=False):
        self.key = key
        self.character = character
        self.meta = meta
        self.alt = alt


@pytest.mark.parametrize("key,expected", [
    ("alt+h", "narrow_right"),
    ("alt+l", "widen_right"),
    ("alt+j", "page_editor_prev"),
    ("alt+k", "page_editor_next"),
    ("f5", "narrow_right"),
    ("f6", "widen_right"),
    ("f7", "page_editor_prev"),
    ("f8", "page_editor_next"),
])
def test_named_keys_resolve(key, expected):
    assert RyuTUI.resolve_hotkey(_Event(key)) == expected


@pytest.mark.parametrize("key", [
    "escape",       # must NOT resolve — it closes a file
    "ctrl+left",    # deliberately dropped (VTE-mangled)
    "ctrl+right",
    "ctrl+comma",
    "alt+left_square_bracket",  # old scheme, retired
    "enter",
    "a",
])
def test_unbound_keys_do_not_resolve(key):
    assert RyuTUI.resolve_hotkey(_Event(key)) is None


def test_meta_char_fallback():
    """Terminals that surface alt+x as raw char 'x' + meta flag still work."""
    assert RyuTUI.resolve_hotkey(_Event("h", character="h", meta=True)) == "narrow_right"
    assert RyuTUI.resolve_hotkey(_Event("k", character="k", alt=True)) == "page_editor_next"


def test_ctrl_bracket_is_not_bound():
    """ctrl+[ == ESC; binding it would close files. Ensure it never resolves."""
    assert RyuTUI.resolve_hotkey(_Event("ctrl+left_square_bracket")) is None
    assert RyuTUI.resolve_hotkey(_Event("escape")) is None
