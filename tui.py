from __future__ import annotations

import asyncio
import collections
import json as _json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, HorizontalScroll, ScrollableContainer, Vertical
from textual.content import Content
from textual.events import Click
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    ContentSwitcher,
    DirectoryTree,
    Input,
    Label,
    ListItem,
    ListView,
    RadioButton,
    RadioSet,
    Static,
    TextArea,
)

from ryu_ai import Ryu
from ryu_ai.core import ToolAction, interpret_tool_result

# ── TUI settings persistence ──────────────────────────────────────────────────
_SETTINGS_PATH = Path.home() / ".ryu" / "tui_settings.json"

_FONT_SIZE_PRESETS: dict[str, dict] = {
    "xs": {"label": "XS  (compact)",   "padding": 0, "msg_padding": "0 0", "input_min": 2, "input_max": 6},
    "s":  {"label": "S   (small)",      "padding": 0, "msg_padding": "0 1", "input_min": 2, "input_max": 8},
    "m":  {"label": "M   (normal)",     "padding": 1, "msg_padding": "0 1", "input_min": 3, "input_max": 10},
    "l":  {"label": "L   (spacious)",   "padding": 1, "msg_padding": "1 1", "input_min": 4, "input_max": 12},
    "xl": {"label": "XL  (very large)", "padding": 2, "msg_padding": "1 2", "input_min": 5, "input_max": 14},
}
_FONT_SIZE_ORDER = ["xs", "s", "m", "l", "xl"]

from ryu_ai import toolsets as _toolsets  # noqa: E402

#: Model choices offered in Settings. These are tier *aliases*, resolved
#: per-backend by MODEL_ALIASES at startup, so the same entry means the right
#: concrete model whether the user is on claude-code, bedrock or openrouter.
#: "" = inherit whatever config.yml says (the TUI then applies its own default).
_MODEL_CHOICES: list[tuple[str, str]] = [
    ("opus", "Opus — deepest reasoning (TUI default)"),
    ("fable", "Fable — Mythos-class, 1M context"),
    ("sonnet", "Sonnet — faster, cheaper"),
    ("haiku", "Haiku — cheapest, quick edits"),
    ("", "Inherit from config.yml"),
]

#: Built-in tool sets, plus "" for inherit. Order matches ascending capability
#: along the min ⊂ coding ⊂ standard ⊂ meta ⊂ complete ⊂ max ladder, with the
#: two off-ladder sets (readonly, orchestrator) placed by size.
_TOOLSET_CHOICES: list[str] = [
    "", "readonly", "min", "coding", "standard", "orchestrator",
    "meta", "complete", "max",
]


def _load_tui_settings() -> dict:
    try:
        return _json.loads(_SETTINGS_PATH.read_text())
    except Exception:
        return {}


def _save_tui_settings(data: dict) -> None:
    try:
        _SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SETTINGS_PATH.write_text(_json.dumps(data, indent=2))
    except Exception:
        pass


_KEY_HELP = """\
global
  ctrl+q      quit (prompts to save open edits)
  ctrl+p      go to file (fuzzy finder)
  ctrl+b      file tree
  ctrl+e      toggle editor / conversation
  ctrl+n      new session      ctrl+tab  next session
  alt+c       conversations: browse / restore saved history (alias f2)
  ctrl+,      settings (toggles in the main pane)   f1  this help
  esc         back to the conversation from any main-pane view
  tab         cycle panes: chat input -> open file -> files -> tasks
              -> agents  (chat content is never a tab stop)
  alt+h/alt+l narrower / wider right panel   (aliases f5 / f6)
  alt+j/alt+k previous / next open file      (aliases f7 / f8)
  alt+r       minimise / restore right column (alias f9)
              (collapsing the last pane minimises it automatically;
               click a vertical rail label to pop that pane back out)

editor
  ctrl+s      save             ctrl+w    close tab (prompts if unsaved)
  ctrl+f      find             f3        find next    shift+f3  find previous
  ctrl+g      go to line       ctrl+r    reload from disk
  ctrl+z      undo             ctrl+y    redo         ctrl+shift+z  redo
  ctrl+x/c/v  cut / copy / paste
  esc         back to the conversation (the file stays open)

tasks / agents
  select a task in the right column to open it in the main pane;
  select it again (or press esc) to go back to the conversation

conversation
  enter       send             shift+enter  newline
  ctrl+c      copy selection (click a block first)"""


def _copy_to_system_clipboard(text: str) -> None:
    """Write *text* to the system clipboard via pyperclip (xclip/xsel/pbcopy)."""
    try:
        import pyperclip  # type: ignore[import]
        pyperclip.copy(text)
    except Exception:
        pass


def _ellipsize(text: str, width: int) -> str:
    """Trim *text* to *width* cells, appending '…' only when it actually cut.

    Right-column list rows used to truncate at hard-coded constants ([:26],
    [:16]), so widening the pane never revealed more of the label.  Callers now
    pass the pane's live content width instead.
    """
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return "…"
    return text[: width - 1] + "…"


def _pane_content_width(widget, fallback: int = 34) -> int:
    """Usable text width inside a right-column pane, in cells.

    Prefers the widget's live size (accurate after first layout); falls back to
    the app's tracked right-column width before layout has run.  Subtracts the
    ListItem padding (0 1 → 2 cells) and the scrollbar gutter (1).
    """
    width = 0
    try:
        width = int(widget.size.width)
    except Exception:
        width = 0
    if width <= 1:
        try:
            width = int(getattr(widget.app, "_right_width", fallback))
        except Exception:
            width = fallback
    return max(8, width - 3)


def _force_wrap(area: TextArea, width: int) -> None:
    """Force the TextArea's wrapped document to re-wrap at *width*.

    height:auto TextAreas can otherwise wrap against a stale or unwrapped
    document width, which makes long assistant responses clip or overflow
    instead of soft-wrapping.  We subtract the horizontal chrome (border +
    padding ≈ 4 cols, and TextArea reserves 1 col for the cursor) so the
    wrap width matches the actual visible text area.
    """
    if width and width > 1:
        usable = max(1, width - 5)
        try:
            area.wrapped_document.wrap(usable)
        except Exception:
            pass


def _wrapped_height(area: TextArea, width: int) -> int:
    """Robust wrapped line count for height:auto layouts.

    Always re-wraps to the current width first so the height reflects the
    *actual* soft-wrapped line count rather than a stale measurement taken
    before layout (which would clip long, unbroken paragraphs).
    """
    _force_wrap(area, width)
    wh = area.wrapped_document.height
    if wh and wh > 0:
        # Trust the wrapped document only when we had a real width to wrap to;
        # otherwise fall through to the conservative estimate below.
        if width and width > 1:
            return wh
        if wh > 1:
            return wh
    raw_lines = area.document.line_count
    if width and width > 1:
        usable = max(1, width - 5)
        estimated = 0
        for i in range(raw_lines):
            line_len = len(area.document.get_line(i))
            estimated += max(1, -(-line_len // usable))  # ceiling division
        return max(estimated, raw_lines)
    return max(raw_lines, 1)


class _CopyableMixin(TextArea):
    """Mixin that gives read-only TextArea subclasses reliable Ctrl+C copy.

    Problems solved:
      1. priority=True on the binding ensures it beats the app-level
         'ctrl+c → help_quit' system binding.
      2. action_copy writes to the *system* clipboard via pyperclip so it
         works in terminals that don't support the OSC 52 escape sequence
         (the only mechanism Textual uses by default).
      3. _on_mouse_down calls self.focus() so a single click is enough to
         make the block receive keyboard events — no extra click needed.
    """

    BINDINGS = [
        Binding("ctrl+c", "copy", "Copy", priority=True, show=False),
    ]

    async def _on_mouse_down(self, event) -> None:  # type: ignore[override]
        """Focus self on click so Ctrl+C works immediately."""
        self.focus()
        await super()._on_mouse_down(event)

    def action_copy(self) -> None:
        """Copy selected text to system clipboard (pyperclip) + Textual internal."""
        selected = self.selected_text
        if not selected:
            # Nothing selected → copy all text as a convenience fallback
            selected = self.text
        if selected:
            _copy_to_system_clipboard(selected)
            self.app.copy_to_clipboard(selected)  # OSC 52 for supported terminals
            self.notify("Copied", timeout=1.0)


class MessageBlock(_CopyableMixin):
    """Selectable, read-only message block — supports cursor + copy.

    TextArea.get_content_height() returns virtual_size.height, which is only
    populated *after* the first layout pass — so on initial render the widget
    collapses to ~1 line and clips its content.  We override it to compute the
    wrapped line count directly from the document so that height: auto layouts
    always get the right size on the first pass.
    """

    def __init__(self, content: str, role: str = "user", **kwargs) -> None:
        super().__init__(content, read_only=True, show_line_numbers=False, soft_wrap=True, language=None, **kwargs)
        self.role = role

    def get_content_height(self, container, viewport, width: int) -> int:
        """Return wrapped line count so height:auto expands correctly."""
        return _wrapped_height(self, width)

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-wrap on resize so the height stays accurate as the terminal resizes."""
        _force_wrap(self, event.size.width)
        self._rewrap_and_refresh_virtual_size()
        self.refresh(layout=True)


class ToolOutput(_CopyableMixin):
    """Selectable, read-only tool output — supports cursor + copy."""

    def __init__(self, output: str) -> None:
        super().__init__(output, read_only=True, show_line_numbers=False, soft_wrap=True, language=None)
        self.styles.max_height = 15
        self.styles.overflow_y = "auto"
        self.styles.padding = (0, 1)

    def update(self, content: str) -> None:  # type: ignore[override]
        """Replace text content (mirrors Static.update API used by ToolBlock)."""
        self.load_text(content)


class ToolBlock(Static):
    """A tool invocation block.

    Renders two independently-expandable sections so that nothing is ever lost
    to truncation:

    * the **command** header — the border title shows the tool name; a
      collapsible row shows a one-line preview of the full invocation and
      expands (▶/▼) to reveal the complete command text.
    * the **result** — a collapsible whose title previews the first line and
      expands to the full output in a scrollable, copyable area.

    A section's collapsible is only mounted when the underlying text is
    actually long enough to be truncated, keeping short tool calls compact.
    """

    # Width budget for one-line previews before we append the expand affordance.
    _PREVIEW_WIDTH = 80

    def __init__(
        self,
        tool_name: str,
        output: str | None = None,
        full_command: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        # The complete, untruncated invocation (falls back to the preview).
        self.full_command = full_command or tool_name
        self.output = output
        self._cmd_collapsible: Collapsible | None = None
        self._out_collapsible: Collapsible | None = None
        super().__init__()
        # Literal Content so tool names containing markup-shaped tokens
        # (e.g. "[", "[/]") are never parsed as console markup.
        self.border_title = Content(tool_name.split("(")[0])

    # ── command (the invocation shown in the header) ──────────────────
    def _command_text(self) -> str:
        """Full command/invocation string (everything after the bare name)."""
        return self.full_command

    def _command_preview(self) -> Content:
        cmd = self._command_text()
        if len(cmd) <= self._PREVIEW_WIDTH:
            return Content(cmd)
        # Literal Content — never markup-parsed (see _get_summary).
        return Content(cmd[: self._PREVIEW_WIDTH] + " …▼")

    def _command_is_truncated(self) -> bool:
        return len(self._command_text()) > self._PREVIEW_WIDTH

    # ── result summary ────────────────────────────────────────────────
    def _get_summary(self) -> Content:
        if self.output is None:
            return Content("running...")
        if not self.output:
            return Content("completed (no output)")
        lines = self.output.split("\n")
        first_line = lines[0][: self._PREVIEW_WIDTH]
        if len(lines[0]) > self._PREVIEW_WIDTH or len(lines) > 1:
            first_line += " …▼"
        # Return a LITERAL Content rather than a markup string. Collapsible
        # titles are run through Content.from_text(), which parses console
        # markup; tool output containing markup-shaped tokens (e.g. "[link=",
        # "[/]") would otherwise raise MarkupError mid-render.
        return Content(first_line)

    def compose(self) -> ComposeResult:
        # Command header: only worth a collapsible when it would be truncated.
        if self._command_is_truncated():
            self._cmd_collapsible = Collapsible(
                ToolOutput(self._command_text()),
                title=self._command_preview(),
                collapsed=True,
                classes="cmd-collapsible",
            )
            yield self._cmd_collapsible

        content = self.output or "..."
        self._out_collapsible = Collapsible(
            ToolOutput(content),
            title=self._get_summary(),
            collapsed=True,
        )
        yield self._out_collapsible

    def update_output(self, output: str) -> None:
        self.output = output
        if self._out_collapsible:
            self._out_collapsible.title = self._get_summary()
            output_widget = self._out_collapsible.query_one(ToolOutput)
            output_widget.update(output)  # calls ToolOutput.update → load_text


class ConversationPane(ScrollableContainer):
    pass


class SummaryCard(_CopyableMixin):
    """Selectable summary card — shown after task_complete / finish.

    Shares the same get_content_height / on_resize fix as MessageBlock.
    """

    def __init__(self, content: str) -> None:
        super().__init__(content, read_only=True, show_line_numbers=False, soft_wrap=True, language=None)

    def get_content_height(self, container, viewport, width: int) -> int:
        return _wrapped_height(self, width)

    def on_resize(self, event) -> None:  # type: ignore[override]
        _force_wrap(self, event.size.width)
        self._rewrap_and_refresh_virtual_size()
        self.refresh(layout=True)


class NavTree(DirectoryTree):
    """File-tree explorer — selecting a file opens it in the editor."""

    _IGNORE = {
        ".git", "__pycache__", "node_modules", ".venv", "venv",
        ".mypy_cache", ".pytest_cache", ".ruff_cache",
    }

    def filter_paths(self, paths):
        return [
            p for p in paths
            if p.name not in self._IGNORE and not p.name.endswith(".egg-info")
        ]

    def reload_preserving_state(self) -> None:
        """Reload the tree from disk while keeping expanded folders + cursor.

        Plain ``DirectoryTree.reload()`` collapses everything back to the root,
        which is why the tree appeared "not to reload properly" — a refresh
        nuked the user's place in the tree. Here we snapshot the set of
        expanded directory paths and the cursor path, reload, then re-expand
        and restore the cursor once the new nodes have materialised.
        """
        try:
            expanded = self._snapshot_expanded()
            cursor_path = None
            if self.cursor_node is not None and self.cursor_node.data is not None:
                cursor_path = self.cursor_node.data.path
        except Exception:
            expanded, cursor_path = set(), None
        self._restore_after_reload(expanded, cursor_path)

    def _snapshot_expanded(self) -> set[str]:
        paths: set[str] = set()

        def walk(node) -> None:
            for child in node.children:
                data = getattr(child, "data", None)
                if data is not None and child.allow_expand and child.is_expanded:
                    paths.add(str(data.path))
                    walk(child)

        walk(self.root)
        return paths

    @work(exclusive=True, group="navtree-reload")
    async def _restore_after_reload(self, expanded: set[str], cursor_path) -> None:
        await self.reload()
        # Re-expand previously-open folders, descending breadth-first so a
        # parent is populated before we try to open its children.
        pending = [self.root]
        while pending:
            node = pending.pop(0)
            for child in node.children:
                data = getattr(child, "data", None)
                if data is None:
                    continue
                if str(data.path) in expanded and child.allow_expand:
                    if not child.is_expanded:
                        child.expand()
                    try:
                        await self.reload_node(child)
                    except Exception:
                        pass
                    pending.append(child)
        # Restore the cursor to its former line if that path still exists.
        if cursor_path is not None:
            for line, node in enumerate(self._tree_lines):
                data = getattr(node.node, "data", None)
                if data is not None and data.path == cursor_path:
                    self.move_cursor_to_line(line)
                    break


class CollapseToggle(Static):
    """Right-aligned ▾/▸ affordance in a right-pane header.

    Clicking it (or the surrounding header) collapses the pane to a single
    title row so it tucks down toward the bottom of the right column, giving
    the remaining expanded panes the freed vertical space.
    """

    def __init__(self, pane_id: str, **kwargs) -> None:
        super().__init__("▾", markup=False, **kwargs)
        self._pane_id = pane_id

    def on_click(self, event) -> None:  # type: ignore[override]
        event.stop()
        self.app.toggle_right_pane(self._pane_id)


class SafeListView(ListView):
    """ListView that tolerates clicks on rows removed mid-flight.

    The task/agent panes rebuild their rows on a poll tick via lv.clear();
    a click that lands just before a rebuild delivers _ChildClicked for a
    ListItem that is no longer in the list, and stock Textual crashes with
    ``ValueError: list.index(x): x not in list``. Drop those stale clicks —
    the next click hits the fresh rows and works normally.

    DOUBLE-DISPATCH PITFALL (this bit us badly — a click on a task "flashed"
    the view open and shut again). Textual's ``_get_dispatch_methods`` walks
    the *whole* MRO and invokes **every** class that defines the handler, so
    overriding ``_on_list_item__child_clicked`` and calling ``super()`` runs
    the base implementation TWICE: once via our super() call, once via the
    MRO walk. Two ``Selected`` messages were posted per click, so any
    toggle-style handler (open task → re-select closes it) instantly undid
    itself and focus snapped back to the chat input.

    The fix is ``event.prevent_default()``, which sets ``_no_default_action``
    and makes the MRO walk stop before reaching ``ListView``. We therefore
    must NOT call super() — we reimplement the (three-line) base behaviour
    here instead. Regression test: test_tui_listview_dispatch.py.
    """

    def _on_list_item__child_clicked(self, event: ListItem._ChildClicked) -> None:
        # Stop Textual invoking ListView's handler as well as ours.
        event.prevent_default()
        event.stop()
        if event.item not in self._nodes:
            return
        self.focus()
        self.index = self._nodes.index(event.item)
        self.post_message(self.Selected(self, event.item, self.index))


class PaneHeader(Horizontal):
    """A right-pane header.

    Three visual modes, one widget:

      * **expanded**  ``▍ files            ⟨badge⟩ ▾``
      * **collapsed** same row, arrow flipped to ``▸``
      * **rail**      the whole column is minimised to a few cells wide and the
        header becomes the *only* thing left, so the title is re-rendered
        vertically (one glyph per row, centred) — the classic IDE activity-bar
        treatment. The badge and arrow are hidden; the strip stays clickable.
    """

    def __init__(self, title: str, pane_id: str, glyph: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._pane_id = pane_id
        self._glyph = glyph
        self._badge = ""
        self._rail = False
        # Height (rows) of the rail segment; 0 = not yet laid out.
        self._rail_rows = 0

    # ── label rendering ────────────────────────────────────────────────
    def _label_text(self) -> str:
        if self._rail:
            # Vertical: glyph on top, then the name one cell per row. Upper
            # case reads far better in a 1-cell-wide column. If the rail
            # segment is too short for the whole word we degrade gracefully:
            # glyph + as many letters as fit, then glyph alone.
            rows = [self._glyph] if self._glyph else []
            rows += list(self._title.upper())
            rows = [r for r in rows if r]
            budget = self._rail_rows
            if budget and len(rows) > budget:
                # A half-written word ("FIL") is worse than no word: fall back
                # to the icon alone, which is unambiguous at any height.
                rows = rows[:1]
            return "\n".join(rows)
        return f"{self._glyph} {self._title}".strip()

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-cut the vertical label when the rail segment changes height."""
        if not self._rail:
            return
        try:
            rows = int(event.size.height)
        except Exception:
            return
        if rows == self._rail_rows:
            return
        self._rail_rows = rows
        try:
            self.query_one(".pane-header-title", Static).update(self._label_text())
        except Exception:
            pass

    def compose(self) -> ComposeResult:
        yield Static(self._label_text(), classes="pane-header-title", markup=False)
        yield Static("", classes="pane-header-badge", markup=False)
        yield CollapseToggle(self._pane_id, classes="pane-header-toggle")

    def on_mount(self) -> None:
        # A rail is only two cells wide; the tooltip is what makes it legible.
        self.tooltip = f"{self._title} — click to collapse / expand  (alt+r: whole column)"

    def on_click(self, event) -> None:  # type: ignore[override]
        # Clicking anywhere on the header row also toggles the pane.
        event.stop()
        self.app.toggle_right_pane(self._pane_id)

    def set_arrow(self, collapsed: bool) -> None:
        try:
            self.query_one(CollapseToggle).update("▸" if collapsed else "▾")
        except Exception:
            pass

    def set_badge(self, text: str) -> None:
        """Right-aligned count/status hint (e.g. ``3/7``). Empty hides it."""
        if text == self._badge:
            return
        self._badge = text
        try:
            self.query_one(".pane-header-badge", Static).update(text)
        except Exception:
            pass
        # The badge is hidden in rail mode, so signal "something is happening"
        # by accenting the vertical label instead of dropping the signal.
        self.set_class(text.endswith("▸"), "busy")

    def set_rail(self, rail: bool) -> None:
        """Switch between the horizontal header and the vertical rail label."""
        if rail == self._rail:
            return
        self._rail = rail
        if rail:
            try:
                self._rail_rows = int(self.size.height)
            except Exception:
                self._rail_rows = 0
        self.set_class(rail, "rail")
        try:
            self.query_one(".pane-header-title", Static).update(self._label_text())
        except Exception:
            pass


# ── syntax highlighting ───────────────────────────────────────────────────────
# Textual ships tree-sitter grammars for a fixed set of languages (see
# `TextArea.available_languages`). Anything not in that set must fall back to
# plain text *without* raising — hence the guarded assignment in `_make_area`.
_EDITOR_LANG_MAP: dict[str, str] = {
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".md": "markdown", ".markdown": "markdown",
    ".json": "json", ".jsonc": "json", ".ipynb": "json",
    ".yml": "yaml", ".yaml": "yaml",
    ".toml": "toml",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ksh": "bash",
    ".rs": "rust",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "javascript", ".tsx": "javascript",  # no ts grammar; js is close
    ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "css", ".less": "css",
    ".sql": "sql",
    ".go": "go",
    ".java": "java",
    ".xml": "xml", ".svg": "xml", ".xsd": "xml", ".plist": "xml",
    ".regex": "regex",
}

# Filenames (no useful suffix) that still have a known grammar.
_EDITOR_NAME_MAP: dict[str, str] = {
    "Dockerfile": "bash", "Makefile": "bash", ".bashrc": "bash",
    ".bash_profile": "bash", ".zshrc": "bash", ".profile": "bash",
    ".gitignore": "bash", "CMakeLists.txt": "bash",
}


def _detect_language(path: Path) -> str | None:
    """Best-effort tree-sitter language name for *path* (None → plain text)."""
    name = path.name
    if name in _EDITOR_NAME_MAP:
        return _EDITOR_NAME_MAP[name]
    return _EDITOR_LANG_MAP.get(path.suffix.lower())


def _ryu_editor_theme():
    """A TextAreaTheme matching the app's palette.

    Built lazily and defensively: rich/textual theme internals move between
    versions, and a broken theme must never stop a file from opening.
    """
    try:
        from rich.style import Style
        from textual.widgets.text_area import TextAreaTheme
    except Exception:
        return None
    try:
        return TextAreaTheme(
            name="ryu",
            base_style=Style(color="#c8c8d4", bgcolor="#0e0e18"),
            gutter_style=Style(color="#3a3a55", bgcolor="#0e0e18"),
            cursor_style=Style(color="#0a0a12", bgcolor="#00ff88"),
            cursor_line_style=Style(bgcolor="#141422"),
            cursor_line_gutter_style=Style(color="#66aa88", bgcolor="#141422"),
            bracket_matching_style=Style(bgcolor="#254840", bold=True),
            selection_style=Style(bgcolor="#1a3328"),
            syntax_styles={
                "comment": Style(color="#55556a", italic=True),
                "string": Style(color="#00cc88"),
                "string.documentation": Style(color="#448866", italic=True),
                "number": Style(color="#dd8866"),
                "float": Style(color="#dd8866"),
                "boolean": Style(color="#dd8866"),
                "constant.builtin": Style(color="#dd8866"),
                "keyword": Style(color="#66aaff"),
                "keyword.function": Style(color="#66aaff"),
                "keyword.return": Style(color="#66aaff"),
                "keyword.operator": Style(color="#66aaff"),
                "conditional": Style(color="#66aaff"),
                "repeat": Style(color="#66aaff"),
                "include": Style(color="#66aaff"),
                "exception": Style(color="#ff6688"),
                "operator": Style(color="#8899bb"),
                "function": Style(color="#00ff88"),
                "function.call": Style(color="#00ddaa"),
                "method": Style(color="#00ff88"),
                "method.call": Style(color="#00ddaa"),
                "constructor": Style(color="#00ffcc"),
                "class": Style(color="#ffcc66", bold=True),
                "type": Style(color="#ffcc66"),
                "type.builtin": Style(color="#ffcc66"),
                "type.class": Style(color="#ffcc66", bold=True),
                "tag": Style(color="#66aaff"),
                "yaml.field": Style(color="#00ff88"),
                "json.label": Style(color="#00ff88"),
                "toml.type": Style(color="#ffcc66"),
                "heading": Style(color="#00ff88", bold=True),
                "heading.marker": Style(color="#448866"),
                "bold": Style(bold=True),
                "italic": Style(italic=True),
                "strikethrough": Style(strike=True),
                "link.uri": Style(color="#5599bb", underline=True),
                "link.label": Style(color="#00ddaa"),
                "list.marker": Style(color="#448866"),
                "inline_code": Style(color="#00cc88"),
                "punctuation.bracket": Style(color="#8899bb"),
                "punctuation.delimiter": Style(color="#8899bb"),
                "punctuation.special": Style(color="#dd8866"),
            },
        )
    except Exception:
        return None


# Files above this size open read-only; the TextArea re-wraps the whole
# document on every edit, so multi-MB buffers make typing unusable.
_EDITOR_MAX_EDITABLE_BYTES = 2 * 1024 * 1024
_EDITOR_MAX_OPEN_BYTES = 16 * 1024 * 1024


class ConfirmScreen(ModalScreen):
    """Generic modal question with 2-3 answers.

    ``dismiss`` returns the id of the chosen action (e.g. "save", "discard",
    "cancel"), or "cancel" when the user presses escape. Used for the
    unsaved-changes prompts, which must never be dismissible into an
    ambiguous state — escape always means "do nothing".
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, title: str, message: str, choices: list[tuple[str, str]], **kwargs) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._message = message
        self._choices = choices  # [(action_id, label), ...] — first is default

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Static(self._title, id="confirm-title", markup=False)
            yield Static(self._message, id="confirm-message", markup=False)
            with Horizontal(id="confirm-btn-row"):
                for action_id, label in self._choices:
                    yield Button(label, id=f"confirm-{action_id}")

    def on_mount(self) -> None:
        if self._choices:
            try:
                self.query_one(f"#confirm-{self._choices[0][0]}", Button).focus()
            except Exception:
                pass

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if btn_id.startswith("confirm-"):
            self.dismiss(btn_id[len("confirm-"):])

    def action_cancel(self) -> None:
        self.dismiss("cancel")


class EditorTab(Static):
    """One clickable tab in the editor tab strip.

    Clicking the label activates the document; clicking the trailing ``✕``
    closes it (with the usual unsaved-changes prompt).
    """

    def __init__(self, doc_id: str, label: str, **kwargs) -> None:
        super().__init__(label, markup=False, **kwargs)
        self.doc_id = doc_id

    def on_click(self, event) -> None:  # type: ignore[override]
        event.stop()
        panel = self.app.query_one("#editor", FileEditorPanel)
        # The last two cells are the ✕ hit-box.
        try:
            close_zone = event.x >= self.size.width - 2
        except Exception:
            close_zone = False
        if close_zone:
            panel.request_close(self.doc_id)
        else:
            panel.activate(self.doc_id)


class EditorPrompt(Input):
    """The one-line find / go-to-line prompt docked under the editor."""

    BINDINGS = [
        Binding("escape", "close_prompt", "Close", priority=True),
    ]

    def action_close_prompt(self) -> None:
        self.app.query_one("#editor", FileEditorPanel).close_prompt()


class EditorDoc:
    """Per-document state: identity, on-disk fingerprint, dirty tracking."""

    __slots__ = ("eid", "mtime", "note", "path", "read_only", "saved_hash", "size")

    def __init__(self, eid: str, path: Path, text: str, read_only: bool = False, note: str = "") -> None:
        self.eid = eid
        self.path = path
        self.saved_hash = hash(text)
        self.read_only = read_only
        self.note = note
        self.mtime, self.size = self._stat()

    def _stat(self) -> tuple[float, int]:
        try:
            st = self.path.stat()
            return st.st_mtime, st.st_size
        except Exception:
            return 0.0, 0

    def mark_saved(self, text: str) -> None:
        self.saved_hash = hash(text)
        self.mtime, self.size = self._stat()

    def changed_on_disk(self) -> bool:
        """True when the file was modified behind our back (agent or editor)."""
        mtime, size = self._stat()
        if self.mtime == 0.0:
            return False
        return (mtime, size) != (self.mtime, self.size)


class EditorArea(TextArea):
    """Editable code area for one open document.

    Editor keys (handled in ``_on_key`` so they beat the terminal's habit of
    inserting the literal character before a priority binding can fire):

      ^S           save this document
      ^W           close this document (prompts when unsaved)
      ^R           reload from disk (prompts when unsaved)
      ^F / f3      find in file / repeat last search
      ^G           go to line
      ^Z / ^Y      undo / redo  (also ^⇧Z for redo)
      esc          leave the editor for the conversation (file stays open)
      alt+j/alt+k  page to the previous / next open document
      alt+h/alt+l  narrow / widen the right panel

    esc deliberately does NOT close the document any more: making the most
    reflexive key in the UI destructive was the single worst editing bug here.
    """

    BINDINGS = [
        Binding("ctrl+s", "save_file", "Save", priority=True),
        Binding("ctrl+w", "close_file", "Close", priority=True),
        Binding("ctrl+f", "find", "Find", priority=True),
        Binding("f3", "find_next", "Find next", priority=True),
        Binding("shift+f3", "find_prev", "Find prev", priority=True),
        Binding("ctrl+g", "goto_line", "Go to line", priority=True),
        Binding("ctrl+r", "reload_file", "Reload", priority=True),
        Binding("ctrl+shift+z", "redo", "Redo", priority=True, show=False),
    ]

    # Keys we intercept before TextArea's own handling. Mapped to panel methods.
    _EDITOR_KEYS: ClassVar[dict[str, str]] = {
        "ctrl+s": "save",
        "ctrl+w": "request_close",
        "ctrl+f": "open_find",
        "f3": "find_next",
        "shift+f3": "find_prev",
        "ctrl+g": "open_goto",
        "ctrl+r": "request_reload",
    }

    def __init__(self, *args, doc_path: Path | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.doc_path: Path | None = doc_path
        theme = _ryu_editor_theme()
        if theme is not None:
            try:
                self.register_theme(theme)
                self.theme = "ryu"
            except Exception:
                pass

    # ── action aliases so the BINDINGS above also work ──────────────
    def _panel(self) -> FileEditorPanel | None:
        try:
            return self.app.query_one("#editor", FileEditorPanel)
        except Exception:
            return None

    def action_save_file(self) -> None:
        panel = self._panel()
        if panel:
            panel.save()

    def action_close_file(self) -> None:
        panel = self._panel()
        if panel:
            panel.request_close()

    def action_reload_file(self) -> None:
        panel = self._panel()
        if panel:
            panel.request_reload()

    def action_find(self) -> None:
        panel = self._panel()
        if panel:
            panel.open_find()

    def action_find_next(self) -> None:
        panel = self._panel()
        if panel:
            panel.find_next()

    def action_find_prev(self) -> None:
        panel = self._panel()
        if panel:
            panel.find_prev()

    def action_goto_line(self) -> None:
        panel = self._panel()
        if panel:
            panel.open_goto()

    async def _on_key(self, event) -> None:  # type: ignore[override]
        if event.key == "escape":
            # Non-destructive: hand focus back to the conversation, keep the
            # document open. (Closing lives on ^W, with a save prompt.)
            event.prevent_default()
            event.stop()
            self.app.action_show_conversation()
            return
        if event.key == "ctrl+shift+z":
            event.prevent_default()
            event.stop()
            self.redo()
            return
        method = self._EDITOR_KEYS.get(event.key)
        if method is not None:
            event.prevent_default()
            event.stop()
            panel = self._panel()
            if panel is not None:
                getattr(panel, method)()
            return
        # Panel-resize / document-paging hotkeys must win over the editor, which
        # would otherwise insert the literal punctuation char (VTE behaviour).
        if self.app.dispatch_hotkey(event):
            return
        await super()._on_key(event)


class FileEditorPanel(Vertical):
    """In-TUI multi-document editor.

    Layout (top → bottom):
      #editor-tabs     clickable tab strip, one tab per open document
      #editor-switcher the visible document (a stack of EditorAreas)
      #editor-prompt   find / go-to-line input (hidden unless in use)
      #editor-status   path · language · Ln,Col · newline · state · key hints

    Documents are never closed implicitly. ``request_close`` and the app-level
    quit both route through an unsaved-changes prompt, so edits cannot be lost
    by a stray keypress.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._docs: list[EditorDoc] = []
        self._doc_seq = 0
        # WE own "which document is active", not the ContentSwitcher.
        # ``add_content(set_current=True)`` only applies once the new child has
        # finished mounting, so reading ``switcher.current`` straight after an
        # open returns None — which silently broke focus, the status line and
        # every save/close that resolved "the current document".
        self._active_id: str | None = None
        self._last_query: str = ""
        self._prompt_mode: str = ""   # "" | "find" | "goto"
        self._suppress_prompt_change = False

    def compose(self) -> ComposeResult:
        yield HorizontalScroll(id="editor-tabs")
        yield ContentSwitcher(id="editor-switcher")
        yield EditorPrompt(id="editor-prompt")
        yield Static("(no file open)", id="editor-status", markup=False)

    def on_mount(self) -> None:
        self.query_one("#editor-prompt", EditorPrompt).display = False

    def on_resize(self, event) -> None:  # type: ignore[override]
        # The status line trims itself to the pane width, so it has to be
        # rebuilt whenever the centre column changes size (right-pane
        # collapse/resize, terminal resize).
        self._sync_status()
        self._scroll_active_tab_into_view()

    # ── document model ──────────────────────────────────────────────
    @property
    def path(self) -> Path | None:
        doc = self.current_doc
        return doc.path if doc else None

    @property
    def open_count(self) -> int:
        return len(self._docs)

    @property
    def current_doc(self) -> EditorDoc | None:
        cur = self._current_id()
        for doc in self._docs:
            if doc.eid == cur:
                return doc
        return None

    def _current_id(self) -> str | None:
        return self._active_id

    def _set_active(self, doc_id: str | None) -> None:
        """Make *doc_id* the active document and show it.

        We drive ``display`` ourselves instead of trusting the ``current``
        reactive. Assigning ``current`` for a child that has not finished
        mounting makes ContentSwitcher's watcher raise NoMatches *after* the
        reactive has already been stored — so the watcher never runs again,
        the new document keeps ``display = False``, and the editor renders as
        an empty box with a correct tab strip and status line above it.
        """
        self._active_id = doc_id
        self._apply_visibility()
        # Re-apply once the mount settles, for the freshly-opened case.
        self.call_after_refresh(self._apply_visibility)

    def _apply_visibility(self) -> None:
        try:
            switcher = self.query_one("#editor-switcher", ContentSwitcher)
        except Exception:
            return
        try:
            switcher.set_reactive(ContentSwitcher.current, self._active_id)
        except Exception:
            pass
        for child in switcher.children:
            child.display = child.id == self._active_id

    def _doc_by_id(self, doc_id: str | None) -> EditorDoc | None:
        for doc in self._docs:
            if doc.eid == doc_id:
                return doc
        return None

    def _index_of(self, doc_id: str | None) -> int:
        for i, doc in enumerate(self._docs):
            if doc.eid == doc_id:
                return i
        return -1

    def _area(self, doc: EditorDoc | None) -> EditorArea | None:
        if doc is None:
            return None
        try:
            return self.query_one(f"#{doc.eid}", EditorArea)
        except Exception:
            return None

    def is_dirty(self, doc: EditorDoc) -> bool:
        """True when the buffer differs from what we last read/wrote.

        Hash-compared rather than flag-based, so undoing back to the original
        text correctly clears the modified marker.
        """
        area = self._area(doc)
        if area is None:
            return False
        return hash(area.text) != doc.saved_hash

    def dirty_docs(self) -> list[EditorDoc]:
        return [d for d in self._docs if self.is_dirty(d)]

    # ── opening ─────────────────────────────────────────────────────
    def load(self, path: Path) -> None:
        """Open *path* in a new tab, or focus it if it is already open."""
        try:
            path = Path(path).resolve()
        except Exception:
            path = Path(path)
        for doc in self._docs:
            if doc.path == path:
                self.activate(doc.eid)
                return

        text, read_only, note = self._read_file(path)
        self._doc_seq += 1
        eid = f"editor-doc-{self._doc_seq}"
        area = self._make_area(eid, path, text, read_only)
        # Baseline the dirty-hash off the TEXTAREA's text, not the string we
        # handed it: TextArea normalises stray control characters (\x1e -> \n),
        # so hashing the pre-load text marks such files dirty the instant they
        # open, and the close prompt then fires on a file nobody edited.
        doc = EditorDoc(eid, path, area.text, read_only=read_only, note=note)
        self.query_one("#editor-switcher", ContentSwitcher).add_content(area)
        self._docs.append(doc)
        self._set_active(eid)
        self._rebuild_tabs()
        self._sync_status()
        # Reveal the editor BEFORE focusing: a widget inside a hidden
        # ContentSwitcher slot cannot take focus, and the mount itself only
        # completes on the next refresh — so do the focus after one.
        self.app._show_view("editor")

        def _settle() -> None:
            # TextArea applies the `language` reactive on mount, so the status
            # line would otherwise report "text" for the first frame.
            self._focus_current()
            self._sync_status()

        self.call_after_refresh(_settle)
        if note:
            self.app.notify(note, timeout=3.0)

    def _read_file(self, path: Path) -> tuple[str, bool, str]:
        """Return (text, read_only, note) for *path*, never raising."""
        try:
            size = path.stat().st_size
        except Exception as e:
            return (f"(could not stat {path}: {e})", True, f"Cannot open {path.name}")
        if size > _EDITOR_MAX_OPEN_BYTES:
            return (
                f"({path.name} is {size / 1048576:.1f} MB — too large to open)",
                True,
                f"{path.name} is too large to open ({size / 1048576:.1f} MB)",
            )
        try:
            raw = path.read_bytes()
        except Exception as e:
            return (f"(could not read {path}: {e})", True, f"Cannot read {path.name}: {e}")
        if self._looks_binary(raw):
            return (
                f"({path.name} looks like a binary file — opened read-only)",
                True,
                f"{path.name} is binary — opened read-only",
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return (
                f"({path.name} is not valid UTF-8 — opened read-only)",
                True,
                f"{path.name} is not valid UTF-8 — opened read-only",
            )
        if size > _EDITOR_MAX_EDITABLE_BYTES:
            return (text, True, f"{path.name} is {size / 1048576:.1f} MB — opened read-only")
        return (text, False, "")

    @staticmethod
    def _looks_binary(raw: bytes) -> bool:
        """Heuristic binary sniff over the first block.

        A NUL byte is decisive. Beyond that we count control characters that
        never appear in real source (everything below 0x20 except tab, LF, CR,
        and form feed): more than 1% of the sample means it is not text. A
        pure null-byte test is not enough — random binary often has none, and
        such a file would otherwise open as a wall of replacement characters.
        """
        sample = raw[:8192]
        if not sample:
            return False
        if b"\x00" in sample:
            return True
        allowed = {0x09, 0x0A, 0x0C, 0x0D, 0x1B}
        ctrl = sum(1 for b in sample if b < 0x20 and b not in allowed)
        return ctrl / len(sample) > 0.01

    def _make_area(self, eid: str, path: Path, text: str, read_only: bool) -> EditorArea:
        language = _detect_language(path)
        kwargs: dict[str, Any] = {
            "id": eid,
            "doc_path": path,
            "show_line_numbers": True,
            "soft_wrap": False,
            "tab_behavior": "indent",
            "read_only": read_only,
        }
        try:
            return EditorArea(text, language=language, **kwargs)  # type: ignore[arg-type]
        except Exception:
            # tree-sitter grammar unavailable for this language → plain text.
            return EditorArea(text, **kwargs)  # type: ignore[arg-type]

    # ── navigation ──────────────────────────────────────────────────
    def activate(self, doc_id: str) -> None:
        if self._doc_by_id(doc_id) is None:
            return
        self._set_active(doc_id)
        self.close_prompt()
        self._rebuild_tabs()
        self._sync_status()
        self.app._show_view("editor")
        self.call_after_refresh(self._focus_current)

    def page(self, delta: int) -> None:
        """Flip to the next (+1) / previous (-1) open document, wrapping."""
        if len(self._docs) <= 1:
            return
        idx = max(self._index_of(self._current_id()), 0)
        self.activate(self._docs[(idx + delta) % len(self._docs)].eid)

    def current_area(self):
        """The EditorArea of the active document, or None. Used by the tab ring."""
        try:
            return self._area(self.current_doc)
        except Exception:
            return None

    def _focus_current(self) -> None:
        area = self._area(self.current_doc)
        if area is not None:
            try:
                area.focus()
            except Exception:
                pass

    # ── closing ─────────────────────────────────────────────────────
    def request_close(self, doc_id: str | None = None) -> None:
        """Close a document, prompting first when it has unsaved edits."""
        doc = self._doc_by_id(doc_id) if doc_id else self.current_doc
        if doc is None:
            self.app._show_view("conversation")
            return
        if not self.is_dirty(doc):
            self._close_doc(doc)
            return

        def _answered(choice: str | None) -> None:
            if choice == "save":
                if self.save(doc, prompt_on_conflict=False):
                    self._close_doc(doc)
            elif choice == "discard":
                self._close_doc(doc)
            # "cancel" / None → keep the document open

        self.app.push_screen(
            ConfirmScreen(
                "Unsaved changes",
                f"{doc.path.name} has unsaved changes.\nSave before closing?",
                [("save", "Save"), ("discard", "Discard"), ("cancel", "Cancel")],
            ),
            _answered,
        )

    def close_all(self) -> None:
        for doc in list(self._docs):
            self._close_doc(doc)

    def _close_doc(self, doc: EditorDoc) -> None:
        idx = self._index_of(doc.eid)
        if idx < 0:
            return
        was_current = self._current_id() == doc.eid
        self._docs.pop(idx)
        if was_current:
            # Point the switcher somewhere valid *before* removing the child,
            # otherwise ContentSwitcher renders an empty slot with a stale id.
            self._set_active(self._docs[min(idx, len(self._docs) - 1)].eid if self._docs else None)
        try:
            self.query_one("#editor-switcher", ContentSwitcher).get_child_by_id(doc.eid).remove()
        except Exception:
            pass
        self.close_prompt()
        self._rebuild_tabs()
        self._sync_status()
        if not self._docs:
            self.app._show_view("conversation")
        elif was_current:
            self._focus_current()

    # ── saving ──────────────────────────────────────────────────────
    def save(self, doc: EditorDoc | None = None, *, prompt_on_conflict: bool = True) -> bool:
        """Write the buffer to disk. Returns True on success.

        Writes atomically (temp file + replace) so a crash mid-write cannot
        truncate the user's source, and preserves the file's original line
        endings because TextArea keeps the document newline it detected.
        """
        doc = doc or self.current_doc
        if doc is None:
            self.app.notify("No file open to save.", timeout=1.5)
            return False
        area = self._area(doc)
        if area is None:
            return False
        if doc.read_only:
            self.app.notify(f"{doc.path.name} is read-only.", severity="warning", timeout=2.0)
            return False
        if not self.is_dirty(doc) and not doc.changed_on_disk():
            self.app.notify(f"{doc.path.name} — no changes.", timeout=1.0)
            return True
        if prompt_on_conflict and doc.changed_on_disk():
            def _answered(choice: str | None) -> None:
                if choice == "overwrite":
                    self.save(doc, prompt_on_conflict=False)
                elif choice == "reload":
                    self.reload(doc)

            self.app.push_screen(
                ConfirmScreen(
                    "File changed on disk",
                    f"{doc.path.name} was modified outside the editor\n"
                    f"(most likely by the agent).\nOverwrite it with your version?",
                    [("overwrite", "Overwrite"), ("reload", "Reload"), ("cancel", "Cancel")],
                ),
                _answered,
            )
            return False
        return self._write(doc, area.text)

    def _write(self, doc: EditorDoc, text: str) -> bool:
        tmp = doc.path.with_name(doc.path.name + ".ryu-tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            os.replace(tmp, doc.path)
        except Exception as e:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            self.app.notify(f"Save failed: {e}", severity="error", timeout=4.0)
            return False
        doc.mark_saved(text)
        self._rebuild_tabs()
        self._sync_status()
        self.app.notify(f"Saved {doc.path.name}", timeout=1.5)
        return True

    def save_all(self) -> int:
        saved = 0
        for doc in list(self._docs):
            if self.is_dirty(doc) and not doc.read_only and self.save(doc, prompt_on_conflict=False):
                saved += 1
        self.app.notify(f"Saved {saved} file(s)." if saved else "Nothing to save.", timeout=1.5)
        return saved

    # ── reloading ───────────────────────────────────────────────────
    def request_reload(self, doc: EditorDoc | None = None) -> None:
        doc = doc or self.current_doc
        if doc is None:
            return
        if not self.is_dirty(doc):
            self.reload(doc)
            return

        def _answered(choice: str | None) -> None:
            if choice == "discard":
                self.reload(doc)

        self.app.push_screen(
            ConfirmScreen(
                "Discard changes?",
                f"Reloading {doc.path.name} from disk will discard your unsaved edits.",
                [("cancel", "Cancel"), ("discard", "Discard & reload")],
            ),
            _answered,
        )

    def reload(self, doc: EditorDoc | None = None, *, quiet: bool = False) -> None:
        doc = doc or self.current_doc
        area = self._area(doc)
        if doc is None or area is None:
            return
        text, read_only, note = self._read_file(doc.path)
        cursor = area.cursor_location
        scroll = area.scroll_y
        area.read_only = read_only
        area.load_text(text)
        doc.read_only = read_only
        doc.note = note
        # Baseline off area.text (post-normalisation) — see load().
        doc.mark_saved(area.text)
        try:
            line = min(cursor[0], max(0, area.document.line_count - 1))
            area.cursor_location = (line, 0)
            area.scroll_y = scroll
        except Exception:
            pass
        self._rebuild_tabs()
        self._sync_status()
        if not quiet:
            self.app.notify(f"Reloaded {doc.path.name}", timeout=1.5)

    def reload_if_unmodified(self, path: Path) -> None:
        """Pick up an out-of-band write (agent edit) when the tab is clean.

        Silent by design: this fires from a background poll, and a toast every
        time the agent touches an open file would be pure noise.
        """
        try:
            path = Path(path).resolve()
        except Exception:
            return
        for doc in self._docs:
            if doc.path == path and doc.changed_on_disk() and not self.is_dirty(doc):
                self.reload(doc, quiet=True)
                return

    # ── find / go-to-line ───────────────────────────────────────────
    def open_find(self) -> None:
        self._open_prompt("find", "Find: ", self._last_query)

    def open_goto(self) -> None:
        self._open_prompt("goto", "Go to line: ", "")

    def _open_prompt(self, mode: str, placeholder: str, value: str) -> None:
        if self.current_doc is None:
            return
        prompt = self.query_one("#editor-prompt", EditorPrompt)
        self._prompt_mode = mode
        self._suppress_prompt_change = True
        prompt.placeholder = placeholder
        prompt.value = value
        self._suppress_prompt_change = False
        prompt.display = True
        prompt.focus()
        if value:
            prompt.action_end()

    def close_prompt(self) -> None:
        self._prompt_mode = ""
        try:
            prompt = self.query_one("#editor-prompt", EditorPrompt)
        except Exception:
            return
        if prompt.display:
            prompt.display = False
            self._focus_current()

    @on(Input.Submitted, "#editor-prompt")
    def _prompt_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        mode = self._prompt_mode
        self.close_prompt()
        if mode == "find" and value:
            self._last_query = value
            self.find_next()
        elif mode == "goto" and value:
            self.goto_line(value)

    def goto_line(self, spec: str) -> None:
        area = self._area(self.current_doc)
        if area is None:
            return
        try:
            line = int(spec)
        except ValueError:
            self.app.notify(f"Not a line number: {spec}", severity="warning", timeout=2.0)
            return
        last = max(0, area.document.line_count - 1)
        target = min(max(0, line - 1), last)
        area.cursor_location = (target, 0)
        try:
            area.scroll_cursor_visible(center=True)
        except Exception:
            pass
        self._sync_status()

    def find_next(self) -> None:
        self._find(1)

    def find_prev(self) -> None:
        self._find(-1)

    def _find(self, direction: int) -> None:
        area = self._area(self.current_doc)
        if area is None:
            return
        query = self._last_query
        if not query:
            self.open_find()
            return
        try:
            from textual.widgets.text_area import Selection
        except Exception:
            return
        lines = area.document.lines
        needle = query.lower()
        n = len(lines)
        if n == 0:
            return
        # Anchor on the START of the current selection in BOTH directions.
        # Anchoring forward-search on the cursor (== selection end) and
        # backward-search on that same cursor made find_prev re-select the
        # match it was already sitting on, so f3/shift+f3 never went back.
        sel = area.selection
        row, col = min(sel.start, sel.end)
        # Walk every line once from the anchor, then wrap onto the anchor line
        # again (step == n) so matches before the cursor are still reachable.
        for step in range(n + 1):
            if direction > 0:
                r = (row + step) % n
                # First match strictly after the current one on the anchor line.
                begin = col + 1 if step == 0 else 0
                idx = lines[r].lower().find(needle, min(begin, len(lines[r])))
            else:
                r = (row - step) % n
                # Last match strictly BEFORE the current one on the anchor line.
                hay = lines[r].lower()
                limit = col if step == 0 else len(hay)
                idx = hay.rfind(needle, 0, max(0, limit + len(needle) - 1))
            if idx >= 0:
                area.selection = Selection((r, idx), (r, idx + len(query)))
                try:
                    area.scroll_cursor_visible(center=True)
                except Exception:
                    pass
                self._sync_status()
                return
        self.app.notify(f"Not found: {query}", severity="warning", timeout=2.0)

    # ── chrome ──────────────────────────────────────────────────────
    def _rebuild_tabs(self) -> None:
        """Re-render the tab strip. Cheap: at most a handful of open docs."""
        try:
            strip = self.query_one("#editor-tabs", HorizontalScroll)
        except Exception:
            return
        try:
            strip.remove_children()
        except Exception:
            return
        cur = self._current_id()
        strip.display = bool(self._docs)
        tabs = []
        for doc in self._docs:
            marker = "●" if self.is_dirty(doc) else ("◈" if doc.read_only else "")
            label = f" {marker}{' ' if marker else ''}{doc.path.name} ✕ "
            tab = EditorTab(doc.eid, label, classes="editor-tab")
            tab.set_class(doc.eid == cur, "active")
            tab.set_class(self.is_dirty(doc), "dirty")
            tabs.append(tab)
        if tabs:
            strip.mount_all(tabs)
            # Keep the active tab on screen when many files are open.
            self.call_after_refresh(self._scroll_active_tab_into_view)

    def _scroll_active_tab_into_view(self) -> None:
        try:
            strip = self.query_one("#editor-tabs", HorizontalScroll)
            for tab in strip.query(EditorTab):
                if tab.doc_id == self._active_id:
                    strip.scroll_to_widget(tab, animate=False)
                    return
        except Exception:
            pass

    def _sync_status(self) -> None:
        try:
            status = self.query_one("#editor-status", Static)
        except Exception:
            return
        doc = self.current_doc
        if doc is None:
            status.update("(no file open)  —  ctrl+p go to file · ctrl+b file tree")
            return
        area = self._area(doc)
        row, col = (area.cursor_location if area else (0, 0))
        lang = (getattr(area, "language", None) or "text") if area else "text"
        newline = "CRLF" if (area and getattr(area.document, "newline", "\n") == "\r\n") else "LF"
        state = []
        if doc.read_only:
            state.append("read-only")
        if self.is_dirty(doc):
            state.append("modified")
        try:
            shown = doc.path.relative_to(Path.cwd())
        except Exception:
            shown = doc.path
        bits = [str(shown), lang, f"Ln {row + 1}, Col {col + 1}", newline]
        if state:
            bits.append(" · ".join(state))
        if len(self._docs) > 1:
            bits.append(f"{self._index_of(doc.eid) + 1}/{len(self._docs)}")
        # Degrade gracefully instead of letting the pane clip mid-word: shed
        # the key hints, then the lower-value fields, until it fits.
        # Trust the live width once layout has run; 80 is only the pre-layout
        # guess. Do NOT floor this at a "reasonable" minimum — the centre
        # column really can be a handful of cells wide when the right panel is
        # dragged out, and flooring it puts the overflow back.
        width = status.size.width or 80
        hints = "^S save · ^W close · ^F find · ^G line · ^Z undo · esc chat"
        full = "  │  ".join(bits) + "   —   " + hints
        if len(full) > width:
            full = "  │  ".join(bits)
        while len(full) > width and len(bits) > 1:
            # Drop from the middle out; the path and the cursor matter most.
            bits.pop(1 if len(bits) > 2 else -1)
            full = "  │  ".join(bits)
        status.update(_ellipsize(full, width))

    @on(TextArea.Changed)
    def _doc_changed(self, event: TextArea.Changed) -> None:
        if isinstance(event.text_area, EditorArea):
            self._rebuild_tabs()
            self._sync_status()

    @on(TextArea.SelectionChanged)
    def _doc_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        if isinstance(event.text_area, EditorArea):
            self._sync_status()


class FileTreePanel(Vertical):
    """Right-column file browser — a collapsible header + the directory tree."""

    def compose(self) -> ComposeResult:
        yield PaneHeader("files", "files-panel", glyph="≡", classes="pane-header")
        yield NavTree(Path.cwd(), id="nav-tree")


class TaskPanel(Vertical):
    """Live task list — selecting a task opens it in the *center* pane.

    The pane used to host an inline ``#task-detail`` block that expanded
    underneath the list. That was cramped (the right column is ~34 cells wide)
    and the open/close toggle was easy to lose track of. Tasks now open in the
    main panel exactly like files do: select a row and the task view takes over
    the center; Esc returns to the conversation.
    """

    _STATUS_GLYPHS = {"complete": "✓", "pending": "○", "in_progress": "▶"}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._signature: tuple | None = None
        self._tasks: dict[str, dict] = {}
        # Which task is currently shown in the center pane, so a poll-tick
        # refresh can push updated content into it and the row can be marked
        # active.
        self._open_task_id: str | None = None
        # Last width the rows were rendered at; a change forces a rebuild so
        # labels re-truncate to the new pane width.
        self._rendered_width: int = 0

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-render rows when the pane is resized."""
        self.relayout_content()

    def relayout_content(self) -> None:
        """Force a width-aware rebuild of the list rows."""
        self._signature = None  # invalidate the change-detection cache
        self.refresh_tasks()

    def compose(self) -> ComposeResult:
        yield PaneHeader("tasks", "task-panel", glyph="✓", classes="pane-header")
        yield SafeListView(id="task-list")

    def refresh_tasks(self) -> None:
        """Rebuild the list only when the on-disk task set actually changed.

        Runs on a 2s poll tick on the UI thread, so the *unchanged* path must
        be nearly free. It previously parsed every ``.task`` file through
        pure-Python YAML before comparing signatures — ~25 ms per tick with 30
        tasks, which is a visible stutter while typing. Now a stat()-only
        fingerprint gates the parse, so the steady state costs ~0.2 ms.
        """
        try:
            from ryu_ai.tasks import TaskManager
            tm = TaskManager()
            fingerprint = tm.tasks_fingerprint()
        except Exception:
            tm, fingerprint = None, ()
        # Width participates in the signature so a resize re-renders the rows
        # at the new truncation width instead of early-returning unchanged.
        avail = _pane_content_width(self)
        # Fast path: nothing on disk changed and the pane is the same width.
        if self._signature is not None and self._signature[0] == (avail, fingerprint):
            return
        try:
            tasks = tm.get_all_tasks() if tm is not None else []
        except Exception:
            tasks = []
        sig = (
            (avail, fingerprint),
            tuple((t["id"], t.get("status"), t.get("title")) for t in tasks),
        )
        if sig == self._signature:
            return
        self._signature = sig
        self._rendered_width = avail
        self._tasks = {t["id"]: t for t in tasks}
        # Header badge: at-a-glance progress without opening the pane.
        try:
            done = sum(1 for t in tasks if t.get("status") == "complete")
            self.query_one(PaneHeader).set_badge(f"{done}/{len(tasks)}" if tasks else "")
        except Exception:
            pass
        lv = self.query_one("#task-list", ListView)
        prev_index = lv.index
        lv.clear()
        for t in tasks:
            depth = t["id"].count("-")
            status = t.get("status", "pending")
            glyph = self._STATUS_GLYPHS.get(status, "○")
            prefix = f"{'  ' * depth}{glyph} {t['id']} "
            title = _ellipsize(t.get("title", ""), max(4, avail - len(prefix)))
            label = Label(f"{prefix}{title}", markup=False)
            # Status drives colour via CSS rather than inline markup, so the
            # label text stays copy-pasteable and markup-safe.
            item = ListItem(label, classes=f"row-{status}")
            if t.get("blocked_by"):
                item.add_class("row-blocked")
            item.task_id = t["id"]
            lv.append(item)
        if not tasks:
            empty = ListItem(Label("no tasks yet", markup=False), classes="row-empty")
            empty.task_id = None
            empty.disabled = True
            lv.append(empty)
        if prev_index is not None and 0 <= prev_index < len(lv):
            lv.index = prev_index

    def toggle_detail(self, task_id: str) -> None:
        """Open ``task_id`` in the center pane.

        Re-selecting the task that is already displayed *and* visible closes it
        (returns to the conversation). If the task view is open but hidden
        behind another center view, re-selecting reveals it again rather than
        closing — otherwise a click that looks like "show me this" would
        silently do nothing visible.
        """
        if self._open_task_id == task_id and self._is_task_view_visible():
            self.close_detail()
        else:
            self.show_detail(task_id)

    def _is_task_view_visible(self) -> bool:
        try:
            return self.app.query_one("#center", ContentSwitcher).current == "task-view"
        except Exception:
            return False

    def close_detail(self) -> None:
        """Forget the open task and return the center pane to the conversation."""
        self._open_task_id = None
        self._mark_active_row()
        if self._is_task_view_visible():
            try:
                self.app._show_view("conversation")
            except Exception:
                pass

    def show_detail(self, task_id: str) -> None:
        """Render ``task_id`` into the center task view and reveal it."""
        t = self._tasks.get(task_id)
        if not t:
            return
        self._open_task_id = task_id
        try:
            view = self.app.query_one("#task-view", TaskView)
        except Exception:
            return
        view.show_task(t)
        self._mark_active_row()
        try:
            self.app._show_view("task-view")
        except Exception:
            pass

    def refresh_open_detail(self) -> None:
        """Push fresh on-disk data into the center view for the open task.

        Called from the poll tick so a task that completes while you are
        looking at it updates in place instead of showing a stale status.
        """
        if self._open_task_id is None:
            return
        t = self._tasks.get(self._open_task_id)
        if not t:
            return
        try:
            self.app.query_one("#task-view", TaskView).show_task(t)
        except Exception:
            pass

    def _mark_active_row(self) -> None:
        """Give the open task's row an `row-active` class for a visual anchor."""
        try:
            lv = self.query_one("#task-list", ListView)
        except Exception:
            return
        for item in lv.children:
            item.set_class(
                getattr(item, "task_id", None) is not None
                and item.task_id == self._open_task_id,
                "row-active",
            )


class AgentPanel(Vertical):
    """Live agent list — interactive sessions + subagents.

    The pane has two tiers:
      * **sessions** — N human-driven top-level conversations. Selecting one
        makes it the *active* session: input routes to it and the conversation
        view swaps to its scrollback.
      * **subagents** — non-interactive dispatched workers. Selecting one shows
        a read-only transcript in the center view.

    List items carry either ``session_id`` (a session row) or ``agent_id`` (a
    subagent row) so the app's selection handler can tell them apart.
    """

    _STATUS_GLYPHS = {"running": "▶", "done": "✓", "error": "✗", "idle": "○"}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._signature: tuple | None = None
        # Cache the last snapshot so a resize can re-render without waiting
        # for the next poll tick.
        self._last_snapshot: list[dict] = []
        self._last_sessions: list[dict] = []

    def compose(self) -> ComposeResult:
        yield PaneHeader("agents", "agent-panel", glyph="◆", classes="pane-header")
        yield SafeListView(id="agent-list")

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-render rows at the new width instead of keeping stale truncation."""
        self.relayout_content()

    def relayout_content(self) -> None:
        """Force a width-aware rebuild from the last known snapshot."""
        self._signature = None
        self.refresh_agents(self._last_snapshot, self._last_sessions)

    def refresh_agents(self, snapshot: list[dict], sessions: list[dict] | None = None) -> None:
        sessions = sessions or []
        self._last_snapshot = snapshot
        self._last_sessions = sessions
        # Width participates in the signature so resizing re-truncates labels.
        avail = _pane_content_width(self)
        sig = (
            avail,
            tuple((s["id"], s["name"], s["active"], s["messages"]) for s in sessions),
            tuple((a["id"], a["status"], a["iterations"], a.get("leader", False)) for a in snapshot),
        )
        if sig == self._signature:
            return
        self._signature = sig
        # Header badge: live workers are the only number worth a glance.
        try:
            running = sum(1 for a in snapshot if a.get("status") == "running")
            total = len(sessions) + len(snapshot)
            badge = f"{running}▸" if running else (str(total) if total else "")
            self.query_one(PaneHeader).set_badge(badge)
        except Exception:
            pass
        lv = self.query_one("#agent-list", ListView)
        # Preserve the highlighted row across rebuilds so the cursor doesn't
        # jump while the user is navigating.
        prev_index = lv.index
        lv.clear()

        # ── sessions tier ──────────────────────────────────────────────
        def _section(title: str) -> None:
            """A full-width, width-aware section rule (‘sessions ────’)."""
            rule = "─" * max(0, avail - len(title) - 1)
            item = ListItem(Label(f"{title} {rule}", markup=False), classes="row-section")
            item.session_id = None
            item.agent_id = None
            item.disabled = True
            lv.append(item)

        if sessions:
            _section("sessions")
            for s in sessions:
                dot = "●" if s["active"] else "○"
                tag = " (main)" if s["main"] else ""
                suffix = f"{tag}  ({s['messages']})"
                prefix = f"{dot} {s['id']}: "
                name = _ellipsize(s["name"], max(4, avail - len(prefix) - len(suffix)))
                label = Label(
                    f"{prefix}{name}{suffix}",
                    markup=False,
                )
                item = ListItem(label, classes="row-active" if s["active"] else "")
                item.session_id = s["id"]
                item.agent_id = None
                lv.append(item)

        # ── subagents tier ─────────────────────────────────────────────
        if snapshot:
            _section("subagents")
        for a in snapshot:
            indent = "  " * max(0, a["depth"] - 1)
            glyph = self._STATUS_GLYPHS.get(a["status"], "○")
            # Leader-tier coordinators get a crown so they're distinguishable
            # from ordinary depth-N workers at a glance.
            tier = "♦ " if a.get("leader") else ""
            prefix = f"{indent}{glyph} {tier}{a['id']} "
            # The glyph and the row colour already encode status, so spending
            # ~10 cells on the word "[running]" was pure waste in a 34-cell
            # column. Show the iteration count instead — that's the number
            # that actually changes while you watch.
            iters = a.get("iterations") or 0
            suffix = f"  ·{iters}" if iters else ""
            name = _ellipsize(a["name"], max(4, avail - len(prefix) - len(suffix)))
            label = Label(
                f"{prefix}{name}{suffix}",
                markup=False,
            )
            item = ListItem(label, classes=f"row-{a['status']}")
            item.agent_id = a["id"]
            item.session_id = None
            lv.append(item)

        # Never leave the pane blank — a totally empty list reads as "broken".
        if not sessions and not snapshot:
            hint = ListItem(Label("no sessions or agents", markup=False), classes="row-empty")
            hint.session_id = None
            hint.agent_id = None
            hint.disabled = True
            lv.append(hint)

        if prev_index is not None and 0 <= prev_index < len(lv):
            lv.index = prev_index


class TaskView(_CopyableMixin):
    """Read-only center-pane view of a single task.

    The right-column pane is ~34 cells wide, which is far too cramped for a
    task description — they routinely run to several paragraphs and were being
    truncated at 400 characters to fit. Rendering into the center pane means
    full text, no truncation, soft wrap, and Ctrl+C copy via _CopyableMixin.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("", read_only=True, show_line_numbers=False, soft_wrap=True, language=None, **kwargs)
        self._task_id: str | None = None

    @property
    def task_id(self) -> str | None:
        return self._task_id

    def show_task(self, t: dict) -> None:
        """Render task dict *t*. Preserves scroll position on in-place updates."""
        text = self._format(t)
        if text == self.text:
            return  # nothing changed — don't disturb the cursor/scroll
        same_task = self._task_id == t.get("id")
        scroll_y = self.scroll_y if same_task else 0
        self._task_id = t.get("id")
        self.load_text(text)
        if same_task:
            self.scroll_to(y=scroll_y, animate=False)

    @staticmethod
    def _format(t: dict) -> str:
        # NB: deliberately NOT named _render — Textual's Widget._render() is
        # part of the rendering protocol and shadowing it breaks the widget.
        status = t.get("status", "?")
        glyph = TaskPanel._STATUS_GLYPHS.get(status, "○")
        lines = [
            f"{glyph}  task {t.get('id', '?')}  ·  {status}",
            "",
            t.get("title", "") or "(untitled)",
            "─" * 60,
            "",
        ]

        meta: list[str] = []
        if t.get("priority"):
            meta.append(f"priority   {t['priority']}")
        meta.append(f"atomic     {'yes' if t.get('atomic') else 'no'}")
        if t.get("blocked_by"):
            meta.append(f"blocked by {', '.join(t['blocked_by'])}")
        for key, label in (("created_at", "created"), ("updated_at", "updated"),
                           ("completed_at", "completed")):
            if t.get(key):
                meta.append(f"{label:<10} {t[key]}")
        if meta:
            lines += meta + [""]

        # Full description — no truncation. This is the whole point of moving
        # the task detail into the center pane.
        desc = (t.get("description") or "").strip()
        lines += ["description", "─" * 60, desc or "(none)", ""]

        result = (t.get("result") or "").strip()
        if result:
            lines += ["result", "─" * 60, result, ""]

        notes = t.get("notes") or []
        if notes:
            lines += ["notes", "─" * 60]
            for n in notes:
                if isinstance(n, dict):
                    stamp = n.get("timestamp", "")
                    lines.append(f"· [{stamp}] {n.get('note', '')}" if stamp else f"· {n.get('note', '')}")
                else:
                    lines.append(f"· {n}")
            lines.append("")

        lines.append("(esc — back to conversation)")
        return "\n".join(lines)


class AgentTranscript(_CopyableMixin):
    """Read-only view of a subagent's execution context (transcript)."""

    def __init__(self, **kwargs) -> None:
        super().__init__("", read_only=True, show_line_numbers=False, soft_wrap=True, language=None, **kwargs)

    def show(self, text: str) -> None:
        at_bottom = self.scroll_y >= self.max_scroll_y - 1
        self.load_text(text)
        if at_bottom:
            self.scroll_end(animate=False)


class ChatInput(TextArea):
    class Submitted(Message):
        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    def __init__(self, **kwargs) -> None:
        super().__init__(show_line_numbers=False, soft_wrap=True, language=None, **kwargs)
        self._completion_cycle: list[str] = []
        self._completion_index: int = 0
        self._completion_stem: str = ""

    # ── slash completion ──────────────────────────────────────────────
    def _try_complete(self) -> bool:
        """Tab-complete a slash command or subcommand.

        Single match completes in place. Multiple matches complete to the
        longest common prefix first (the shell contract people already have
        muscle memory for); pressing tab again cycles through candidates.
        """
        from ryu_ai import commands as _cmdreg

        text = self.text
        if not text.startswith("/") or "\n" in text:
            return False

        # Already cycling through a settled candidate list.
        if self._completion_cycle and text == self._completion_cycle[self._completion_index]:
            self._completion_index = (self._completion_index + 1) % len(self._completion_cycle)
            self._replace_line(self._completion_cycle[self._completion_index])
            return True

        cands = _cmdreg.completions(text)
        if not cands:
            self._completion_cycle = []
            return False

        insertions = [c for c, _ in cands]
        if len(insertions) == 1:
            self._completion_cycle = []
            self._replace_line(insertions[0])
            return True

        common = os.path.commonprefix(insertions)
        if len(common) > len(text):
            self._replace_line(common)
            self._completion_cycle = []
            return True

        # No further common prefix — offer the list, then cycle.
        self._completion_cycle = insertions
        self._completion_index = 0
        self._replace_line(insertions[0])
        try:
            self.app.notify(
                "  ".join(c.strip() for c in insertions[:8]),
                title="completions",
                timeout=3.0,
            )
        except Exception:
            pass
        return True

    def _replace_line(self, new_text: str) -> None:
        self.text = new_text
        self.move_cursor(self.document.end)

    def complete_slash(self) -> bool:
        """Run slash-command completion. Called by the app's Tab binding.

        Tab is an app-level priority binding (it drives the pane focus ring),
        so it never reaches this widget's key handler — the app delegates here
        instead when the input holds a slash command.
        """
        return self._try_complete()

    async def _on_key(self, event) -> None:
        # NOTE: Tab does not arrive here — the app's priority binding claims it
        # and calls complete_slash() when appropriate. See _tab_consumed_by_widget.
        if event.key not in ("tab", "shift+tab"):
            self._completion_cycle = []
        # shift+enter → insert a literal newline (multi-line input)
        if event.key == "enter" and event.character == "\n" and getattr(event, "is_printable", False):
            await super()._on_key(event)
            return
        # shift+enter in Textual surfaces as "shift+enter" on some terminals
        if event.key in ("shift+enter",):
            # Insert a newline at the cursor position manually
            self.insert("\n")
            event.prevent_default()
            event.stop()
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            self.post_message(self.Submitted(self.text))
            return
        # Panel-resize / document-paging hotkeys must win over the input box,
        # which would otherwise insert the literal punctuation char.
        if self.app.dispatch_hotkey(event):
            return
        await super()._on_key(event)


def _fuzzy_score(query: str, text: str) -> int | None:
    """Subsequence fuzzy match scorer.

    Returns ``None`` when ``query`` is not a (case-insensitive) subsequence of
    ``text``; otherwise a score where higher is better. Rewards contiguous
    runs, matches right after a path separator / word boundary, and matches
    near the start; lightly penalises long gaps.
    """
    if not query:
        return 0
    q = query.lower()
    t = text.lower()
    score = 0
    qi = 0
    prev_match = -2
    run = 0
    for ti, ch in enumerate(t):
        if qi < len(q) and ch == q[qi]:
            # Boundary bonus: start of string, or after a separator.
            if ti == 0 or t[ti - 1] in "/._-":
                score += 10
            if ti == prev_match + 1:
                run += 1
                score += 5 + run * 2  # contiguous run, accelerating
            else:
                run = 0
            score += max(0, 6 - (ti - prev_match - 1))  # gap penalty
            prev_match = ti
            qi += 1
    if qi != len(q):
        return None
    # Prefer shorter paths and matches in the basename.
    score -= len(t) // 40
    base = t.rsplit("/", 1)[-1]
    if q in base:
        score += 15
    if t.endswith(q):
        score += 5
    return score


class FileFinderScreen(ModalScreen):
    """Ctrl+P quick-open: a text field with a live fuzzy-filtered file list.

    Typing filters the project's files on every change; the dropdown beneath
    shows ranked results. Enter (or selecting a row) opens the file; up/down
    move the selection; esc dismisses.
    """

    BINDINGS = [
        Binding("escape", "dismiss_finder", "Close", priority=True),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("enter", "open_selected", "Open", show=False, priority=True),
    ]

    _IGNORE_DIRS = {
        ".git", "__pycache__", "node_modules", ".venv", "venv",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".ryu",
    }
    _MAX_RESULTS = 200

    def __init__(self, root: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self._root = root
        self._files: list[str] = []  # repo-relative paths

    def compose(self) -> ComposeResult:
        with Vertical(id="finder-box"):
            yield Input(placeholder="Go to file…", id="finder-input")
            yield ListView(id="finder-results")

    def on_mount(self) -> None:
        self._files = self._index_files()
        self._populate("")
        self.query_one("#finder-input", Input).focus()

    def _index_files(self) -> list[str]:
        out: list[str] = []
        root = self._root
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in self._IGNORE_DIRS and not d.endswith(".egg-info")
            ]
            for fn in filenames:
                full = Path(dirpath) / fn
                try:
                    rel = full.relative_to(root)
                except ValueError:
                    rel = full
                out.append(str(rel))
        out.sort()
        return out

    def _populate(self, query: str) -> None:
        lv = self.query_one("#finder-results", ListView)
        lv.clear()
        query = query.strip()
        if not query:
            matches = self._files[: self._MAX_RESULTS]
        else:
            scored = []
            for rel in self._files:
                s = _fuzzy_score(query, rel)
                if s is not None:
                    scored.append((s, rel))
            scored.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
            matches = [rel for _s, rel in scored[: self._MAX_RESULTS]]
        for rel in matches:
            item = ListItem(Label(rel, markup=False))
            item.rel_path = rel
            lv.append(item)
        if matches:
            lv.index = 0

    @on(Input.Changed, "#finder-input")
    def _on_query_changed(self, event: Input.Changed) -> None:
        self._populate(event.value)

    @on(Input.Submitted, "#finder-input")
    def _on_input_submitted(self, event: Input.Submitted) -> None:
        self.action_open_selected()

    @on(ListView.Selected, "#finder-results")
    def _on_row_selected(self, event: ListView.Selected) -> None:
        rel = getattr(event.item, "rel_path", None)
        if rel:
            self._open(rel)

    def action_cursor_down(self) -> None:
        self.query_one("#finder-results", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#finder-results", ListView).action_cursor_up()

    def action_open_selected(self) -> None:
        lv = self.query_one("#finder-results", ListView)
        item = lv.highlighted_child
        rel = getattr(item, "rel_path", None) if item else None
        if rel:
            self._open(rel)

    def action_dismiss_finder(self) -> None:
        self.dismiss(None)

    def _open(self, rel: str) -> None:
        path = (self._root / rel).resolve()
        self.dismiss(path)


class ConversationPickerScreen(ModalScreen):
    """Alt+C / F2 — browse saved conversations and restore one.

    Ryu starts fresh every run, so this is the way back to prior work. Each row
    shows id, when it was last touched, size, and a derived one-line summary,
    all read from the archive *index* — the heavy per-conversation payload is
    only touched when you actually pick one.

    Enter restores the highlighted conversation; ``d`` deletes it (with the
    list rebuilt in place); esc dismisses.
    """

    BINDINGS = [
        Binding("escape", "dismiss_picker", "Close", priority=True),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("enter", "restore_selected", "Restore", priority=True),
        Binding("d", "delete_selected", "Delete", show=False),
    ]

    def __init__(self, store, active_id: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._store = store
        self._active_id = active_id

    def compose(self) -> ComposeResult:
        with Vertical(id="conv-box"):
            yield Static("Conversations — enter to restore, d to delete, esc to close",
                         id="conv-title", markup=False)
            yield ListView(id="conv-results")

    def on_mount(self) -> None:
        self._populate()
        self.query_one("#conv-results", ListView).focus()

    def _populate(self) -> None:
        lv = self.query_one("#conv-results", ListView)
        lv.clear()
        try:
            entries = self._store.list()
        except Exception:
            entries = []
        if not entries:
            item = ListItem(Label("No saved conversations yet.", markup=False))
            lv.append(item)
            return
        for meta in entries:
            mark = "●" if meta.id == self._active_id else " "
            header = (
                f"{mark} {meta.id:>3}  {meta.when()}  ({meta.age()} ago)  "
                f"{meta.message_count} msgs  ~{meta.tokens:,} tok"
            )
            row = Vertical(
                Static(header, markup=False, classes="conv-head"),
                Static(f"     {meta.label()}", markup=False, classes="conv-summary"),
                classes="conv-row",
            )
            item = ListItem(row)
            item.conv_id = meta.id
            lv.append(item)
        lv.index = 0

    def _selected_id(self) -> str | None:
        lv = self.query_one("#conv-results", ListView)
        item = lv.highlighted_child
        return getattr(item, "conv_id", None) if item else None

    @on(ListView.Selected, "#conv-results")
    def _on_row_selected(self, event: ListView.Selected) -> None:
        conv_id = getattr(event.item, "conv_id", None)
        if conv_id:
            self.dismiss(conv_id)

    def action_cursor_down(self) -> None:
        self.query_one("#conv-results", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#conv-results", ListView).action_cursor_up()

    def action_restore_selected(self) -> None:
        conv_id = self._selected_id()
        if conv_id:
            self.dismiss(conv_id)

    def action_delete_selected(self) -> None:
        conv_id = self._selected_id()
        if not conv_id:
            return
        try:
            self._store.delete(conv_id)
        except Exception:
            pass
        self._populate()

    def action_dismiss_picker(self) -> None:
        self.dismiss(None)


# ── Curated monospace font catalogue ─────────────────────────────────────────
# Each entry: (display_name, fc_name, tag_line)
# fc_name is what fc-list reports and what users paste into their terminal.
# Installed by ryu into ~/.local/share/fonts/ryu-mono/ on first run.
_MONO_FONTS: list[tuple[str, str, str]] = [
    ("JetBrains Mono",   "JetBrains Mono",  "⭑ Ligatures · large x-height · top pick for coding"),
    ("Fira Code",        "Fira Code",        "⭑ Iconic ligatures · excellent symbol coverage"),
    ("Cascadia Code",    "Cascadia Code",    "Microsoft · cursive italics · PowerShell-tuned"),
    ("Cascadia Mono",    "Cascadia Mono",    "Microsoft · no ligatures · clean terminal variant"),
    ("Hack",             "Hack",             "Highly legible · optimised for source code"),
    ("IBM Plex Mono",    "IBM Plex Mono",    "Corporate polish · wide glyph set · humanist touch"),
    ("Source Code Pro",  "Source Code Pro",  "Adobe · timeless clarity · excellent for long sessions"),
    ("Inconsolata",      "Inconsolata",      "Narrow · elegant · low visual noise"),
    ("Roboto Mono",      "Roboto Mono",      "Google · consistent weight · familiar feel"),
    ("Space Mono",       "Space Mono",       "Quirky retro vibe · high contrast · distinctive"),
]

_FONT_INSTALL_DIR = Path.home() / ".local" / "share" / "fonts" / "ryu-mono"


def _check_font_installed(fc_name: str) -> bool:
    """Return True if *fc_name* is visible to fontconfig."""
    import subprocess
    try:
        result = subprocess.run(
            ["fc-list", f":family={fc_name}"],
            capture_output=True, text=True, timeout=2,
        )
        return bool(result.stdout.strip())
    except Exception:
        return False


class SettingsView(Vertical):
    """Ctrl+, — UI settings, rendered in the *center* pane.

    This used to be a ModalScreen. A modal was the wrong shape for it: the font
    catalogue alone is 10 rows, and stacking scale + layout settings on top
    meant the box overflowed its 90%-height cap on short terminals, so the Save
    button could be scrolled off-screen with no affordance. As a center view it
    gets the full pane height and behaves like every other view (Esc returns to
    the conversation).

    Settings surfaced here — *all* of the persisted keys in
    ~/.ryu/tui_settings.json:
      font_family  monospace font preference (advisory: apply in your terminal)
      font_size    UI scale / density preset
      right_width  right-column width in cells
      right_rail   right column minimised to an activity-bar rail

    Font family is stored as a preference string (the user must apply it in
    their terminal emulator; we can't change terminal fonts from inside a TUI).
    Ryu ships curated monospace fonts in ~/.local/share/fonts/ryu-mono/ and
    displays a picker so you can see what's available and copy the name.
    """

    BINDINGS = [
        Binding("escape", "dismiss_settings", "Close", priority=True),
        Binding("ctrl+s", "save_settings", "Save", priority=True),
    ]

    def __init__(self, current_settings: dict | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        current_settings = current_settings or {}
        self._initial = current_settings.copy()
        self._font_family = current_settings.get("font_family", "")
        self._font_size = current_settings.get("font_size", "m")
        # Layout settings (previously only reachable via hotkeys, never shown).
        try:
            self._right_width = int(current_settings.get("right_width", 34))
        except (TypeError, ValueError):
            self._right_width = 34
        self._right_rail = bool(current_settings.get("right_rail", False))
        # Model + tool set. "" means "inherit from config.yml / the TUI
        # default" and is distinct from any concrete choice, so a user who
        # never touches these keeps whatever their config says.
        self._model = str(current_settings.get("model", "") or "")
        self._tool_set = str(current_settings.get("tool_set", "") or "")
        # Track which catalogue entry is highlighted (index into _MONO_FONTS)
        self._font_pick: int | None = None
        for i, (_, fc_name, _) in enumerate(_MONO_FONTS):
            if fc_name == self._font_family:
                self._font_pick = i
                break

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-box"):
            yield Static("⚙  Settings", id="settings-title")

            # ── Font picker ───────────────────────────────────────────────
            yield Static("Monospace Font", classes="settings-section-label")
            yield Static(
                "Fonts are installed to ~/.local/share/fonts/ryu-mono/  ·  "
                "Apply the chosen name in your terminal emulator settings.",
                classes="settings-hint",
            )
            with Vertical(id="font-catalogue"):
                for i, (display, fc_name, tagline) in enumerate(_MONO_FONTS):
                    installed = _check_font_installed(fc_name)
                    dot = "●" if installed else "○"
                    dot_cls = "font-dot-on" if installed else "font-dot-off"
                    selected = (i == self._font_pick)
                    row_cls = "font-row font-row-selected" if selected else "font-row"
                    with Horizontal(classes=row_cls, id=f"frow-{i}"):
                        yield Static(dot, classes=dot_cls, id=f"fdot-{i}")
                        with Vertical(classes="font-row-text"):
                            yield Static(display, classes="font-name", id=f"fname-{i}")
                            yield Static(tagline, classes="font-tag")

            # Custom / override input
            yield Static("Custom font name", classes="settings-section-label")
            yield Static(
                "Type any font name to override the selection above.",
                classes="settings-hint",
            )
            with Horizontal(classes="font-custom-row"):
                yield Input(
                    value=self._font_family if self._font_pick is None else "",
                    placeholder="e.g. Iosevka, Monaspace Neon, Berkeley Mono …",
                    id="font-family-input",
                )
                yield Button("⎘ Copy", id="font-copy-btn")

            # ── Model ─────────────────────────────────────────────────────
            yield Static("Model", classes="settings-section-label")
            yield Static(
                f"Default for the TUI is '{RyuTUI.TUI_DEFAULT_MODEL}'.  An explicit "
                "model in ~/.ryu/config.yml always wins over this picker.  "
                "Takes effect on restart.",
                classes="settings-hint",
            )
            with RadioSet(id="model-radio"):
                for key, label in _MODEL_CHOICES:
                    yield RadioButton(
                        label,
                        value=(key == self._model),
                        id=f"model-{key or 'inherit'}",
                    )

            # ── Tool set ──────────────────────────────────────────────────
            yield Static("Tool Set", classes="settings-section-label")
            yield Static(
                "Which slice of the tool space the model sees.  Smaller sets "
                "cut schema tokens and reduce tool-choice errors on small "
                "models.  Not a security boundary — use /permissions for that.",
                classes="settings-hint",
            )
            with RadioSet(id="toolset-radio"):
                for key in _TOOLSET_CHOICES:
                    label = (
                        "Inherit from config" if not key
                        else f"{key} — {_toolsets.DESCRIPTIONS.get(key, '')}"
                    )
                    yield RadioButton(
                        label,
                        value=(key == self._tool_set),
                        id=f"toolset-{key or 'inherit'}",
                    )

            # ── UI scale ──────────────────────────────────────────────────
            yield Static("UI Scale / Density", classes="settings-section-label")
            yield Static(
                "Adjusts padding and spacing across the interface.",
                classes="settings-hint",
            )
            with RadioSet(id="font-size-radio"):
                for key in _FONT_SIZE_ORDER:
                    preset = _FONT_SIZE_PRESETS[key]
                    yield RadioButton(
                        preset["label"],
                        value=(key == self._font_size),
                        id=f"size-{key}",
                    )

            # ── Layout ────────────────────────────────────────────────────
            # These two are persisted settings that previously had no UI at
            # all — they were only reachable via alt+h / alt+l / alt+r, so a
            # user who never found the hotkeys could not discover them.
            yield Static("Right Column Width", classes="settings-section-label")
            yield Static(
                f"Width of the files / tasks / agents column, in cells "
                f"({RyuTUI._RIGHT_MIN_WIDTH}–{RyuTUI._RIGHT_MAX_WIDTH}).  "
                "Also adjustable live with alt+h / alt+l.",
                classes="settings-hint",
            )
            with Horizontal(classes="width-row"):
                yield Button("−", id="width-dec-btn")
                yield Static(str(self._right_width), id="width-value")
                yield Button("+", id="width-inc-btn")

            yield Static("Rail Mode", classes="settings-section-label")
            yield Static(
                "Minimise the right column to a narrow activity-bar strip "
                "(alt+r).  Panes stay one click away.",
                classes="settings-hint",
            )
            with Horizontal(classes="rail-row"):
                yield Checkbox(
                    "Collapse right column to a rail",
                    value=self._right_rail,
                    id="rail-checkbox",
                )

            yield Static("", id="settings-status")

            with Horizontal(classes="settings-btn-row"):
                yield Button("Cancel", id="settings-cancel-btn")
                yield Button("Save", id="settings-save-btn")

    def on_mount(self) -> None:
        # Scroll selected font into view if any
        if self._font_pick is not None:
            try:
                self.query_one(f"#frow-{self._font_pick}").scroll_visible()
            except Exception:
                pass
        else:
            self.query_one("#font-family-input", Input).focus()

    # ── Font row click ────────────────────────────────────────────────────────

    @on(Click)
    def _row_click(self, event: Click) -> None:
        """Select a font catalogue row when the user clicks anywhere on it."""
        node = event.widget
        # Walk up to find a #frow-N ancestor
        for _ in range(4):
            if node is None:
                break
            widget_id: str = getattr(node, "id", "") or ""
            if widget_id.startswith(("frow-", "fname-", "fdot-")):
                # Extract index
                idx_str = widget_id.split("-", 1)[1] if "-" in widget_id else ""
                if idx_str.isdigit():
                    self._select_font_row(int(idx_str))
                    return
            node = getattr(node, "parent", None)  # type: ignore[assignment]

    def _select_font_row(self, idx: int) -> None:
        """Highlight row *idx* and populate the custom input."""
        # De-select old
        if self._font_pick is not None:
            try:
                old = self.query_one(f"#frow-{self._font_pick}")
                old.remove_class("font-row-selected")
            except Exception:
                pass
        self._font_pick = idx
        try:
            new = self.query_one(f"#frow-{idx}")
            new.add_class("font-row-selected")
        except Exception:
            pass
        fc_name = _MONO_FONTS[idx][1]
        self.query_one("#font-family-input", Input).value = ""
        status = self.query_one("#settings-status", Static)
        status.update(f"Selected: {fc_name}")

    # ── Copy button ───────────────────────────────────────────────────────────

    @on(Button.Pressed, "#font-copy-btn")
    def _copy_font(self) -> None:
        name = self._resolved_font_name()
        if name:
            _copy_to_system_clipboard(name)
            self.query_one("#settings-status", Static).update(f"✓ Copied  '{name}'  — paste into your terminal emulator")

    # ── Custom input change ───────────────────────────────────────────────────

    @on(Input.Changed, "#font-family-input")
    def _custom_changed(self, event: Input.Changed) -> None:
        if event.value.strip():
            # Typing a custom name deselects catalogue
            if self._font_pick is not None:
                try:
                    self.query_one(f"#frow-{self._font_pick}").remove_class("font-row-selected")
                except Exception:
                    pass
                self._font_pick = None

    # ── Scale picker ──────────────────────────────────────────────────────────

    @on(RadioSet.Changed, "#font-size-radio")
    def _size_changed(self, event: RadioSet.Changed) -> None:
        btn_id = event.pressed.id or ""
        if btn_id.startswith("size-"):
            self._font_size = btn_id[5:]

    # ── Model / tool set pickers ──────────────────────────────────────

    @on(RadioSet.Changed, "#model-radio")
    def _model_changed(self, event: RadioSet.Changed) -> None:
        btn_id = event.pressed.id or ""
        if btn_id.startswith("model-"):
            key = btn_id[6:]
            self._model = "" if key == "inherit" else key
            self._note_restart("Model")

    @on(RadioSet.Changed, "#toolset-radio")
    def _toolset_changed(self, event: RadioSet.Changed) -> None:
        """Apply a tool-set change LIVE, then persist on Save.

        Unlike the model (which is bound into the backend client at startup),
        the tool set is just a filter over config.tools and can be swapped
        mid-session — so it is applied immediately and the row reports the
        resulting tool count.
        """
        btn_id = event.pressed.id or ""
        if not btn_id.startswith("toolset-"):
            return
        key = btn_id[8:]
        self._tool_set = "" if key == "inherit" else key
        app = self.app
        if not isinstance(app, RyuTUI) or not app.ryu or not self._tool_set:
            return
        try:
            app.ryu.config.apply_tool_set(self._tool_set)
            app.ryu.tool_executor._rebuild_tool_def_index()
            n = len(app.ryu.config.tools)
            total = len(app.ryu.config.all_tools or app.ryu.config.tools)
            self.query_one("#settings-status", Static).update(
                f"Tool set '{self._tool_set}' applied — {n}/{total} tools active"
            )
        except Exception as e:
            self.query_one("#settings-status", Static).update(f"Tool set failed: {e}")

    def _note_restart(self, what: str) -> None:
        try:
            self.query_one("#settings-status", Static).update(
                f"{what} saved — takes effect on restart"
            )
        except Exception:
            pass

    # ── Layout controls ─────────────────────────────────────────────

    @on(Button.Pressed, "#width-inc-btn")
    def _width_inc(self) -> None:
        self._nudge_width(RyuTUI._RIGHT_STEP)

    @on(Button.Pressed, "#width-dec-btn")
    def _width_dec(self) -> None:
        self._nudge_width(-RyuTUI._RIGHT_STEP)

    def _nudge_width(self, delta: int) -> None:
        """Change the width and apply it LIVE so the effect is visible.

        Applying immediately (rather than only on Save) matters here: the whole
        point of a width control is seeing the column resize as you tune it.
        Cancel restores the original value.
        """
        self._right_width = max(
            RyuTUI._RIGHT_MIN_WIDTH,
            min(RyuTUI._RIGHT_MAX_WIDTH, self._right_width + delta),
        )
        try:
            self.query_one("#width-value", Static).update(str(self._right_width))
        except Exception:
            pass
        self._apply_layout_live()

    @on(Checkbox.Changed, "#rail-checkbox")
    def _rail_changed(self, event: Checkbox.Changed) -> None:
        self._right_rail = bool(event.value)
        self._apply_layout_live()

    def _apply_layout_live(self) -> None:
        """Push width/rail onto the running app without persisting them."""
        app = self.app
        if not isinstance(app, RyuTUI):
            return
        try:
            app._right_width = self._right_width
            app._rail = self._right_rail
            # _apply_rail also calls _apply_right_width, so this covers both.
            app._apply_rail()
        except Exception:
            pass

    # ── Save / cancel ─────────────────────────────────────────────────────────

    def _resolved_font_name(self) -> str:
        """Return the effective font name from catalogue pick or custom field."""
        custom = self.query_one("#font-family-input", Input).value.strip()
        if custom:
            return custom
        if self._font_pick is not None:
            return _MONO_FONTS[self._font_pick][1]
        return ""

    def sync_from(self, settings: dict, app: RyuTUI) -> None:
        """Re-seed the controls from persisted settings + live app state.

        Width and rail can be changed by hotkeys (alt+h/l/r) while this view is
        mounted but hidden. Without this re-sync, opening settings afterwards
        would show stale values and Save would silently revert the user's
        hotkey adjustments.
        """
        self._initial = dict(settings)
        self._right_width = getattr(app, "_right_width", self._right_width)
        self._right_rail = bool(getattr(app, "_rail", self._right_rail))
        self._initial["right_width"] = self._right_width
        self._initial["right_rail"] = self._right_rail
        self._font_size = settings.get("font_size", self._font_size)
        # Model/tool-set can be changed by /model and /toolset while this view
        # is mounted but hidden; re-seed from live config so Save does not
        # silently revert a slash-command change.
        self._model = str(settings.get("model", self._model) or "")
        ryu = getattr(app, "ryu", None)
        if ryu is not None:
            live_set = _toolsets.canonical(ryu.config.tool_set)
            if self._tool_set and _toolsets.canonical(self._tool_set) != live_set:
                self._tool_set = live_set
        self._initial["model"] = self._model
        self._initial["tool_set"] = self._tool_set
        for radio_id, prefix, value in (
            ("#model-radio", "model-", self._model),
            ("#toolset-radio", "toolset-", self._tool_set),
        ):
            try:
                rs = self.query_one(radio_id, RadioSet)
                target = f"{prefix}{value or 'inherit'}"
                with rs.prevent(RadioSet.Changed):
                    for btn in rs.query(RadioButton):
                        btn.value = (btn.id == target)
            except Exception:
                pass
        try:
            self.query_one("#width-value", Static).update(str(self._right_width))
        except Exception:
            pass
        try:
            cb = self.query_one("#rail-checkbox", Checkbox)
            with cb.prevent(Checkbox.Changed):
                cb.value = self._right_rail
        except Exception:
            pass
        try:
            self.query_one("#settings-status", Static).update("")
        except Exception:
            pass

    def collect(self) -> dict:
        """Return every setting this view owns, as persisted-key -> value."""
        return {
            "font_family": self._resolved_font_name(),
            "font_size": self._font_size,
            "right_width": self._right_width,
            "right_rail": self._right_rail,
            "model": self._model,
            "tool_set": self._tool_set,
        }

    @on(Button.Pressed, "#settings-save-btn")
    def action_save_settings(self) -> None:
        app = self.app
        if isinstance(app, RyuTUI):
            app._commit_settings(self.collect())
        try:
            self.query_one("#settings-status", Static).update("✓ Saved")
        except Exception:
            pass

    @on(Button.Pressed, "#settings-cancel-btn")
    def action_dismiss_settings(self) -> None:
        """Revert any live-applied layout changes, then leave the view."""
        app = self.app
        if isinstance(app, RyuTUI):
            self._right_width = self._initial.get("right_width", app._right_width)
            self._right_rail = bool(self._initial.get("right_rail", False))
            self._apply_layout_live()
            app.action_show_conversation()


# ── header bar ────────────────────────────────────────────────────────────────
# Palette. Kept next to the widget (rather than in the CSS block) because the
# header paints per-segment styles into a Content, not via CSS classes.
_HDR_ACCENT = "#00ff88"   # brand
_HDR_DIM    = "#4e4e68"   # separators / de-emphasised text
_HDR_LABEL  = "#6f6f90"   # "ctx", "system:" etc.
_HDR_VALUE  = "#c9c9d6"   # the actual values
_HDR_INFO   = "#5fb3ff"   # neutral highlight (paths, sessions)
_HDR_WARN   = "#ffaa00"
_HDR_ALERT  = "#ff5555"
_HDR_PLAN   = "#c58aff"   # subscription plan badge
_HDR_FREE   = "#57d98a"   # free-tier badge

_HDR_SEP = "  "
_HDR_SPINNER = ("◐", "◓", "◑", "◒")
_HDR_GAUGE_CELLS = 8
_HDR_MIN_GAP = 2

# Backends whose usage is billed against a subscription, not per token.
_SUBSCRIPTION_BACKENDS = {"claude-code", "claude_code", "claude", "cc"}


@dataclass
class _HdrSeg:
    """One header segment.

    row:       0 = primary (identity/engine), 1 = secondary (live state).
    side:      "l" hugs the left edge, "r" the right.
    prio:      higher survives longer when the row must shed content.
    min_width: if non-zero the segment is *truncated* down to this floor
               before it becomes eligible for removal.
    """

    row: int
    side: str
    prio: int
    content: Content
    min_width: int = 0
    # Optional re-render hook: given a target cell width, return a Content that
    # fits it. Flexible segments re-elide (keeping the meaningful part) instead
    # of being blunt-truncated into nonsense like ``system:system_prom…``.
    shrink: Callable[[int], Content] | None = None


def _short_model(model: str) -> str:
    """``anthropic/claude-sonnet-4-5-20250929`` → ``claude-sonnet-4-5``.

    Drops the vendor prefix, the OpenRouter ``:free``/``:beta`` suffix and a
    trailing ``YYYYMMDD`` snapshot stamp, which carries no decision-relevant
    information in a header and costs 9 cells.
    """
    if not model:
        return ""
    name = model.rsplit("/", 1)[-1].split(":")[0]
    parts = name.split("-")
    if len(parts) > 1 and len(parts[-1]) == 8 and parts[-1].isdigit():
        parts = parts[:-1]
    return "-".join(parts) or name


def _fmt_tokens(n: int) -> str:
    """Compact token count: 812, 4.2k, 128k, 1.2M."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return "?"
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}k"
    if n < 1_000_000:
        return f"{n // 1000}k"
    return f"{n / 1_000_000:.1f}M"


def _short_path(path: str, budget: int) -> str:
    """Fit a filesystem path into *budget* cells, preserving the basename.

    Collapses ``$HOME`` to ``~`` first, then elides interior path segments
    (``~/proj/…/system_prompt.txt``) rather than blunt-truncating the tail,
    because the filename is the part that identifies the prompt.
    """
    if not path:
        return ""
    text = str(path)
    try:
        home = str(Path.home())
        if text == home:
            text = "~"
        elif text.startswith(home + os.sep):
            text = "~" + text[len(home):]
    except Exception:
        pass
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    parts = [p for p in text.split(os.sep) if p != ""]
    if not parts:
        return _ellipsize(text, budget)
    name = parts[-1]
    if len(name) + 2 >= budget:
        # Only the basename fits (or not even). Elide its MIDDLE so the
        # extension survives — "system_…prompt.txt" identifies the file,
        # "system_prom…" does not.
        return _elide_middle(name, budget)
    head = "~" if text.startswith("~") else (os.sep if text.startswith(os.sep) else parts[0])
    tail_start = len(parts) - 1
    best = f"{head}{os.sep}…{os.sep}{name}"
    if len(best) > budget:
        best = f"…{os.sep}{name}"
        return best if len(best) <= budget else _ellipsize(name, budget)
    # Re-admit as many trailing segments as still fit.
    while tail_start > 0:
        cand = head + os.sep + "…" + os.sep + os.sep.join(parts[tail_start - 1:])
        if len(cand) > budget:
            break
        best = cand
        tail_start -= 1
    return best


def _elide_middle(text: str, width: int) -> str:
    """Trim the middle of *text* so both ends stay legible."""
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width <= 3:
        return "…" * width
    keep = width - 1
    head = (keep + 1) // 2
    tail = keep - head
    return text[:head] + "…" + (text[len(text) - tail:] if tail else "")


def _is_free_model(model: str) -> bool:
    m = (model or "").lower()
    return m.endswith((":free", "/free")) or ":free:" in m


def _cost_is_relevant(backend: str, model: str) -> bool:
    """True when a dollar figure is meaningful for this backend/model pair.

    Subscription auth (Claude Pro/Max via ``claude-code``) and OpenRouter
    ``:free`` models cost nothing per token, so a ``$0.0000`` readout is pure
    noise — the header shows a billing badge instead.
    """
    if (backend or "").lower().strip() in _SUBSCRIPTION_BACKENDS:
        return False
    return not _is_free_model(model)


def _billing_badge(backend: str, model: str, plan: str = "") -> tuple[str, str] | None:
    """``(text, style)`` for the non-monetary billing badge, or ``None``."""
    b = (backend or "").lower().strip()
    if b in _SUBSCRIPTION_BACKENDS:
        label = (plan or "").strip().lower() or "sub"
        return (label, f"{_HDR_PLAN} bold")
    if _is_free_model(model):
        return ("free", f"{_HDR_FREE} bold")
    return None


class StatusBar(Static):
    """Docked header: identity, engine, system prompt, context gauge, billing.

    The bar is *responsive*: segments carry a priority and are dropped
    lowest-first until the line fits the live width, so a narrow terminal
    degrades to ``◆ ryu · model · ctx`` instead of clipping mid-word.  Left
    and right clusters are justified against the two edges.
    """

    def __init__(
        self,
        version: str = "?",
        cwd: str = ".",
        tokens: int = 0,
        sys_mode: str = "code",
        backend: str = "",
        model: str = "",
        cost: float = 0.0,
        active_package: str = "",
        system_path: str = "",
        max_context: int = 0,
        plan: str = "",
        session: str = "",
        state: str = "idle",
    ) -> None:
        self._version = version
        self._cwd = cwd
        self._tokens = tokens
        self._sys_mode = sys_mode
        self._backend = backend
        self._model = model
        self._cost = cost
        self._active_package = active_package
        self._system_path = system_path
        self._max_context = max_context
        self._plan = plan
        self._session = session
        self._state = state
        self._spin = 0
        super().__init__(self._render_bar())

    # ── derived bits ──────────────────────────────────────────────────
    @property
    def _cost_shown(self) -> bool:
        return _cost_is_relevant(self._backend, self._model)

    def _ctx_ratio(self) -> float | None:
        if not self._max_context or self._max_context <= 0:
            return None
        return max(0.0, min(1.0, self._tokens / self._max_context))

    def _state_bits(self) -> tuple[str, str, str]:
        """``(glyph, style, label)`` for the activity indicator."""
        if self._state == "working":
            return (_HDR_SPINNER[self._spin % len(_HDR_SPINNER)], _HDR_WARN, "working")
        if self._state == "input":
            return ("◆", _HDR_INFO, "awaiting input")
        if self._state == "error":
            return ("■", _HDR_ALERT, "error")
        return ("", _HDR_DIM, "")

    # ── segment construction ──────────────────────────────────────────
    def _segments(self, width: int) -> list[_HdrSeg]:
        """Build every header segment for the current state.

        Each segment declares the row it belongs to (0 = primary,
        1 = secondary), the edge it hugs, and a drop priority. Lower priority
        is shed first when the terminal is too narrow.
        """
        segs: list[_HdrSeg] = []

        def add(row: int, side: str, prio: int, content: Content,
                min_width: int = 0, shrink: Callable[[int], Content] | None = None) -> None:
            if content.cell_length:
                segs.append(_HdrSeg(row, side, prio, content, min_width, shrink))

        wide = width >= 100
        roomy = width >= 76

        # ── row 0 · WHERE I AM (left) / WHAT I RUN ON (right) ─────────
        add(0, "l", 100, Content.assemble(
            ("◆ ", _HDR_ACCENT),
            ("ryu", f"{_HDR_ACCENT} bold"),
            (f" {self._version}", _HDR_DIM),
        ))

        if self._cwd:
            add(0, "l", 84, Content.assemble(
                (_short_path(self._cwd, 34 if roomy else 20), _HDR_VALUE),
            ))

        if self._session:
            add(0, "l", 66, Content.assemble(
                ("§ ", _HDR_DIM), (_ellipsize(self._session, 18), _HDR_INFO),
            ))

        if self._active_package:
            add(0, "l", 58, Content.assemble(
                ("pkg ", _HDR_LABEL), (self._active_package, _HDR_VALUE),
            ))

        if self._backend or self._model:
            model_short = _short_model(self._model)
            add(0, "r", 90, Content.assemble(
                (self._backend or "", _HDR_LABEL),
                (":" if self._backend and model_short else "", _HDR_DIM),
                (model_short, f"{_HDR_VALUE} bold"),
            ))

        # Billing: a dollar figure only when tokens actually cost money;
        # otherwise a plan/free badge, so the slot is never a noisy "$0.0000".
        if self._cost_shown:
            amount = f"${self._cost:.4f}" if self._cost < 1.0 else f"${self._cost:.2f}"
            tone = _HDR_ALERT if self._cost >= 20.0 else _HDR_WARN if self._cost >= 5.0 else _HDR_VALUE
            add(0, "r", 78, Content.assemble((amount, tone)))
        else:
            badge = _billing_badge(self._backend, self._model, self._plan)
            if badge is not None:
                add(0, "r", 78, Content.assemble((badge[0], badge[1])))

        # ── row 1 · LIVE STATE (left) / ACTIVE PROMPT (right) ─────────
        # Idle is the default and needs no glyph — a permanent grey dot is
        # noise. Only non-idle states earn a slot.
        glyph, tone, label = self._state_bits()
        if glyph:
            if label and roomy:
                add(1, "l", 86, Content.assemble((glyph, tone), (f" {label}", _HDR_LABEL)))
            else:
                add(1, "l", 86, Content.assemble((glyph, tone)))

        add(1, "l", 92, self._ctx_content(wide))

        if self._sys_mode and self._sys_mode not in ("code", ""):
            add(1, "l", 62, Content.assemble(
                ("mode ", _HDR_LABEL), (_ellipsize(self._sys_mode, 20), _HDR_VALUE),
            ))

        # system:<file_path> — which prompt is actually in force. Flexible: it
        # re-elides interior path segments as the terminal narrows, and only
        # gives up once even ``system:<basename>`` will not fit.
        if self._system_path:
            path = self._system_path

            def _sys(cells: int, _p: str = path) -> Content:
                return Content.assemble(
                    ("system:", _HDR_LABEL),
                    (_short_path(_p, max(3, cells - len("system:"))), _HDR_INFO),
                )

            full_budget = max(12, (width if width > 0 else 120) - 44)
            floor = len("system:") + min(len(Path(path).name), 16)
            add(1, "r", 70, _sys(len("system:") + full_budget),
                min_width=floor, shrink=_sys)

        return segs

    def _ctx_content(self, wide: bool) -> Content:
        """The context gauge — the most decision-relevant number in the app."""
        ratio = self._ctx_ratio()
        if ratio is None:
            return Content.assemble(
                ("ctx ", _HDR_LABEL), (_fmt_tokens(self._tokens), _HDR_VALUE),
            )
        pct = ratio * 100
        tone = _HDR_ALERT if pct >= 85 else _HDR_WARN if pct >= 65 else _HDR_ACCENT
        pieces: list[tuple[str, str]] = [("ctx ", _HDR_LABEL)]
        if wide:
            filled = int(round(ratio * _HDR_GAUGE_CELLS))
            filled = max(0, min(_HDR_GAUGE_CELLS, filled))
            # A partially-consumed gauge should never read as fully empty.
            if filled == 0 and ratio > 0:
                filled = 1
            pieces.append(("▰" * filled, tone))
            pieces.append(("▱" * (_HDR_GAUGE_CELLS - filled), _HDR_DIM))
            pieces.append((" ", _HDR_DIM))
        pieces.append((_fmt_tokens(self._tokens), _HDR_VALUE))
        pieces.append((f"/{_fmt_tokens(self._max_context)}", _HDR_DIM))
        pieces.append((f" {pct:.0f}%", tone))
        return Content.assemble(*pieces)

    # ── layout ────────────────────────────────────────────────────────
    def _render_bar(self) -> Content:
        width = self._width()
        segs = self._segments(width)
        if width <= 0:
            # Pre-layout: emit something sane rather than guessing a geometry.
            return Content("\n").join([
                Content(_HDR_SEP).join([s.content for s in segs if s.row == r])
                for r in (0, 1)
            ])
        rows = [self._render_row([s for s in segs if s.row == r], width) for r in (0, 1)]
        return Content("\n").join(rows)

    def _render_row(self, segs: list[_HdrSeg], width: int) -> Content:
        """Justify one row: left cluster at the left edge, right at the right.

        Segments are dropped lowest-priority-first until the row fits. A
        segment declaring ``min_width`` is truncated down to that floor before
        being considered for removal, so the system-prompt path shrinks
        gracefully instead of disappearing the moment space gets tight.
        """
        segs = list(segs)
        sep = Content(_HDR_SEP)

        def clusters(items: list[_HdrSeg]) -> tuple[Content, Content]:
            left = sep.join([s.content for s in items if s.side == "l"])
            right = sep.join([s.content for s in items if s.side == "r"])
            return left, right

        left, right = clusters(segs)
        while segs and left.cell_length + right.cell_length + _HDR_MIN_GAP > width:
            overflow = left.cell_length + right.cell_length + _HDR_MIN_GAP - width
            flexible = [
                s for s in segs
                if s.shrink is not None and s.content.cell_length > s.min_width
            ]
            if flexible:
                # Shrink the most generous flexible segment first.
                target = max(flexible, key=lambda s: s.content.cell_length - s.min_width)
                slack = target.content.cell_length - target.min_width
                want = target.content.cell_length - min(slack, overflow)
                shrunk = target.shrink(want)  # type: ignore[misc]
                if shrunk.cell_length >= target.content.cell_length:
                    # Re-render could not get any smaller — stop flexing it and
                    # let the drop path handle it, else we spin forever.
                    target.min_width = target.content.cell_length
                else:
                    target.content = shrunk
            else:
                segs.remove(min(segs, key=lambda s: s.prio))
            left, right = clusters(segs)

        if not segs:
            return Content("")
        gap = width - left.cell_length - right.cell_length
        if gap <= 0:
            return left.truncate(width, ellipsis=True)
        return Content("").join([left, Content(" " * gap), right])

    def _width(self) -> int:
        try:
            # content_size excludes padding/border; size does not. Using the
            # wrong one makes the right cluster overhang by the padding.
            w = int(self.content_size.width)
            if w > 0:
                return w
            return int(self.size.width)
        except Exception:
            return 0

    # ── public API ────────────────────────────────────────────────────
    def refresh_bar(self) -> None:
        self.update(self._render_bar())

    def on_resize(self, event) -> None:  # type: ignore[override]
        self.refresh_bar()

    def tick(self) -> bool:
        """Advance the spinner. Returns True if a repaint happened."""
        if self._state != "working":
            return False
        self._spin += 1
        self.refresh_bar()
        return True

    def update_status(
        self,
        version: str | None = None,
        cwd: str | None = None,
        tokens: int | None = None,
        sys_mode: str | None = None,
        backend: str | None = None,
        model: str | None = None,
        cost: float | None = None,
        active_package: str | None = None,
        system_path: str | None = None,
        max_context: int | None = None,
        plan: str | None = None,
        session: str | None = None,
        state: str | None = None,
    ) -> None:
        for attr, value in (
            ("_version", version), ("_cwd", cwd), ("_tokens", tokens),
            ("_sys_mode", sys_mode), ("_backend", backend), ("_model", model),
            ("_cost", cost), ("_active_package", active_package),
            ("_system_path", system_path), ("_max_context", max_context),
            ("_plan", plan), ("_session", session), ("_state", state),
        ):
            if value is not None:
                setattr(self, attr, value)
        self.refresh_bar()


class RyuTUI(App):
    TITLE = ""
    # We provide our own Ctrl+P quick-open (FileFinderScreen); disable
    # Textual's built-in command palette so it doesn't steal the binding.
    ENABLE_COMMAND_PALETTE = False
    
    CSS = """
    Screen {
        background: #0a0a12;
    }
    
    /* Header bar. Segments are justified in Python (left/right clusters),
       so text-align MUST stay left and padding must be symmetric — otherwise
       the computed gap and the painted gap disagree and the right cluster
       drifts off the edge. */
    StatusBar {
        dock: top;
        height: 2;
        width: 100%;
        padding: 0 1;
        background: #16162a;
        color: #c9c9d6;
        text-align: left;
        border-bottom: solid #262640;
    }
    
    ConversationPane {
        height: 1fr;
        border: none;
        padding: 0 1;
        scrollbar-size: 1 1;
        background: #0a0a12;
        scrollbar-color: #333355;
        scrollbar-background: #0a0a12;
    }
    
    MessageBlock {
        width: 100%;
        height: auto;
        margin: 0 0 0 0;
        padding: 0 1;
        border: solid #333355;
        /* suppress TextArea's default gutter / line-number chrome */
        background: #0a0a12;
    }
    
    MessageBlock > .text-area--gutter {
        display: none;
    }

    MessageBlock.user {
        color: #00ff88;
        border: solid #00ff88;
        border-title-color: #00ff88;
    }
    
    MessageBlock.assistant {
        color: #c8c8d4;
        border: solid #448866;
        border-title-color: #448866;
    }
    
    ToolBlock {
        width: 100%;
        margin: 0 0 0 0;
        padding: 0;
        color: #66aa88;
        border: solid #336655;
        border-title-color: #44cc88;
    }
    
    ToolOutput {
        color: #888899;
        background: #0a0a12;
    }

    ToolOutput > .text-area--gutter {
        display: none;
    }

    /* The command-expander row: a subtler tint than the result collapsible
       so the header reads as "the command" and the lower one as "the output". */
    .cmd-collapsible {
        color: #5599bb;
        background: #0a0a12;
    }

    .cmd-collapsible CollapsibleTitle {
        color: #5599bb;
    }
    
    SummaryCard {
        width: 100%;
        height: auto;
        margin: 0 0 0 0;
        padding: 0 1;
        color: #00ff88;
        border: solid #00ff88;
        border-title-color: #00ff88;
        background: #0a0a12;
    }

    SummaryCard > .text-area--gutter {
        display: none;
    }
    
    Collapsible {
        padding: 0 0;
    }
    
    #input-container {
        height: auto;
        max-height: 12;
        dock: bottom;
        padding: 0 1 0 1;
        background: #0a0a12;
    }
    
    ChatInput {
        height: auto;
        min-height: 3;
        max-height: 10;
        border: solid #252535;
        background: #0e0e18;
        padding: 0 1;
    }
    
    ChatInput:focus {
        border: solid #00ff88;
    }
    
    /* Agent is running — input accepts steering messages (amber border) */
    ChatInput.processing {
        border: solid #cc8800;
    }
    
    ChatInput.processing:focus {
        border: solid #ffaa00;
    }

    /* Waiting for explicit get_user_input tool response */
    ChatInput.awaiting-input {
        border: solid #00aaff;
    }

    ChatInput.awaiting-input:focus {
        border: solid #44ccff;
    }
    
    ChatInput > .text-area--cursor {
        color: #00ff88;
        background: #00ff88;
    }

    /* ── three-column workspace ────────────────────────────── */
    #main-area {
        height: 1fr;
    }

    NavTree {
        height: 1fr;
        background: #0a0a12;
        color: #888899;
        scrollbar-size: 1 1;
    }

    NavTree > .tree--cursor {
        background: #1a3328;
        color: #00ff88;
    }

    #center {
        width: 1fr;
        height: 1fr;
    }

    FileEditorPanel {
        height: 1fr;
    }

    /* ── editor: tab strip / document / prompt / status ─────── */
    #editor-tabs {
        height: 1;
        background: #12121e;
        scrollbar-size: 0 0;
        overflow-x: auto;
        overflow-y: hidden;
    }

    .editor-tab {
        width: auto;
        height: 1;
        background: #12121e;
        color: #666688;
        border-right: vkey #252535;
    }

    .editor-tab:hover {
        background: #1a1a2e;
        color: #c8c8d4;
    }

    .editor-tab.dirty {
        color: #cc8800;
    }

    .editor-tab.active {
        background: #1a3328;
        color: #00ff88;
        text-style: bold;
    }

    .editor-tab.active.dirty {
        color: #ffaa00;
    }

    #editor-status {
        height: 1;
        color: #66aa88;
        background: #12121e;
        padding: 0 1;
    }

    #editor-prompt {
        height: 3;
        border: solid #00ff88;
        background: #12121e;
        color: #c8c8d4;
    }

    #editor-switcher {
        height: 1fr;
    }

    EditorArea {
        height: 1fr;
        border: none;
        background: #0e0e18;
        scrollbar-size: 1 1;
    }

    EditorArea:focus {
        border: none;
    }

    /* ── confirm modal (unsaved changes, disk conflicts) ────── */
    ConfirmScreen {
        align: center middle;
        background: #0a0a12cc;
    }

    #confirm-box {
        width: 62;
        height: auto;
        border: solid #00ff88;
        background: #0e0e18;
        padding: 1 2;
    }

    #confirm-title {
        width: 100%;
        height: 1;
        color: #00ff88;
        text-style: bold;
        margin-bottom: 1;
    }

    #confirm-message {
        width: 100%;
        height: auto;
        color: #c8c8d4;
        margin-bottom: 1;
    }

    #confirm-btn-row {
        height: 3;
        align-horizontal: right;
    }

    #confirm-btn-row Button {
        min-width: 12;
        margin-left: 1;
        background: #1a1a2e;
        color: #888899;
        border: solid #333355;
    }

    #confirm-btn-row Button:focus {
        background: #1a3328;
        color: #00ff88;
        border: solid #00ff88;
    }

    #confirm-btn-row Button:hover {
        background: #252535;
        color: #c8c8d4;
    }

    AgentTranscript {
        height: 1fr;
        border: solid #336655;
        background: #0a0a12;
        color: #c8c8d4;
        padding: 0 1;
    }

    #right-panels {
        width: 34;
        min-width: 24;
        max-width: 80;
        border-left: solid #252535;
        background: #0a0a12;
    }

    /* ── right-pane headers (glyph + title + badge + arrow) ──── */
    .pane-header {
        height: 1;
        background: #12121e;
    }

    PaneHeader:hover {
        background: #181828;
    }

    .pane-header-title {
        width: 1fr;
        height: 1;
        color: #448866;
        text-align: left;
        padding: 0 0 0 1;
    }

    PaneHeader:hover .pane-header-title {
        color: #66ccaa;
    }

    .pane-header-badge {
        width: auto;
        height: 1;
        color: #556677;
        text-align: right;
        padding: 0 1 0 1;
    }

    .pane-header-toggle {
        width: 2;
        height: 1;
        color: #66aa88;
        text-align: right;
        padding: 0 1 0 0;
    }

    PaneHeader:hover .pane-header-toggle {
        color: #00ff88;
    }

    /* ── minimised rail: the whole right column is a 3-cell strip ──
       Each pane keeps only its header, re-rendered as a vertical label.
       Panes split the height evenly so every rail is a click target. */
    #right-panels.rail {
        border-left: solid #252535;
    }

    #right-panels.rail FileTreePanel,
    #right-panels.rail TaskPanel,
    #right-panels.rail AgentPanel {
        height: 1fr;
        min-height: 3;
        max-height: 100%;
        border-top: none;
        border-bottom: solid #252535;
    }

    #right-panels.rail AgentPanel {
        border-bottom: none;
    }

    PaneHeader.rail {
        height: 1fr;
        width: 100%;
        background: #0e0e18;
        align: center middle;
    }

    PaneHeader.rail:hover {
        background: #16162a;
    }

    PaneHeader.rail .pane-header-title {
        width: 1fr;
        height: auto;
        padding: 0;
        text-align: center;
        content-align: center middle;
        color: #55997a;
    }

    PaneHeader.rail:hover .pane-header-title {
        color: #00ff88;
    }

    /* Work in flight: the badge is hidden on the rail, so the label carries
       the signal instead. */
    PaneHeader.busy .pane-header-title,
    PaneHeader.rail.busy .pane-header-title {
        color: #ffaa00;
    }

    PaneHeader.busy .pane-header-badge {
        color: #ffaa00;
    }

    PaneHeader.rail .pane-header-badge,
    PaneHeader.rail .pane-header-toggle {
        display: none;
    }

    #right-panels.rail NavTree,
    #right-panels.rail ListView {
        display: none;
    }

    FileTreePanel {
        height: 2fr;
        border-bottom: solid #252535;
    }

    TaskPanel {
        height: 3fr;
        border-bottom: solid #252535;
    }

    AgentPanel {
        height: 2fr;
    }

    /* Collapsed panes shrink to just their header row and sink to the
       bottom of the column, yielding their flexible space to the rest.
       height: 2 = 1 row for the border-top + 1 row for the PaneHeader;
       without the extra row the border consumes the only cell and the
       title + arrow are clipped to nothing, making re-expand impossible. */
    FileTreePanel.collapsed,
    TaskPanel.collapsed,
    AgentPanel.collapsed {
        height: 2;
        min-height: 2;
        max-height: 2;
        border-bottom: none;
        border-top: solid #252535;
    }

    FileTreePanel.collapsed NavTree,
    TaskPanel.collapsed ListView,
    AgentPanel.collapsed ListView {
        display: none;
    }

    #task-list, #agent-list {
        height: 1fr;
        background: #0a0a12;
        scrollbar-size: 1 1;
    }

    #task-list > ListItem, #agent-list > ListItem {
        background: #0a0a12;
        color: #888899;
        padding: 0 1;
    }

    #task-list > ListItem.--highlight, #agent-list > ListItem.--highlight {
        background: #1a3328;
        color: #00ff88;
    }

    /* ── row semantics: status is carried by colour, not by markup ──
       (labels stay markup=False so titles with [brackets] can't blow up
       and every row remains copy-pasteable verbatim). */
    #task-list > ListItem.row-complete { color: #4d6b5c; }
    #task-list > ListItem.row-in_progress { color: #ffaa00; }
    #task-list > ListItem.row-pending { color: #98a0b0; }
    #task-list > ListItem.row-blocked { color: #7a6a80; }

    #agent-list > ListItem.row-running { color: #ffaa00; }
    #agent-list > ListItem.row-done { color: #4d6b5c; }
    #agent-list > ListItem.row-error { color: #ff6666; }
    #agent-list > ListItem.row-active { color: #00ff88; }

    #task-list > ListItem.row-section, #agent-list > ListItem.row-section {
        color: #3a4a5a;
        background: #0a0a12;
    }

    #task-list > ListItem.row-empty, #agent-list > ListItem.row-empty {
        color: #44506a;
        text-style: italic;
    }



    .context-divider {
        width: 100%;
        height: 1;
        color: #666688;
        margin: 1 0 0 0;
    }

    /* ── Ctrl+P quick-open file finder (modal) ───────────────── */
    FileFinderScreen {
        align: center top;
        background: #0a0a1288;
    }

    #finder-box {
        width: 80%;
        max-width: 120;
        height: auto;
        max-height: 80%;
        margin: 4 0 0 0;
        border: solid #00ff88;
        background: #0e0e18;
    }

    #finder-input {
        height: 3;
        border: none;
        background: #12121e;
        color: #c8c8d4;
    }

    #finder-input:focus {
        border: none;
    }

    #finder-results {
        height: auto;
        max-height: 20;
        background: #0e0e18;
        scrollbar-size: 1 1;
    }

    #finder-results > ListItem {
        background: #0e0e18;
        color: #888899;
        padding: 0 1;
    }

    #finder-results > ListItem.--highlight {
        background: #1a3328;
        color: #00ff88;
    }

    /* ── Ctrl+R conversation picker (modal) ──────────────────── */
    ConversationPickerScreen {
        align: center top;
        background: #0a0a1288;
    }

    #conv-box {
        width: 80%;
        max-width: 120;
        height: auto;
        max-height: 80%;
        margin: 4 0 0 0;
        border: solid #00ff88;
        background: #0e0e18;
    }

    #conv-title {
        height: 1;
        padding: 0 1;
        background: #12121e;
        color: #667;
    }

    #conv-results {
        height: auto;
        max-height: 24;
        background: #0e0e18;
        scrollbar-size: 1 1;
    }

    #conv-results > ListItem {
        background: #0e0e18;
        color: #888899;
        padding: 0 1;
    }

    #conv-results > ListItem.--highlight {
        background: #1a3328;
    }

    .conv-row {
        height: auto;
    }

    .conv-head {
        color: #c8c8d4;
    }

    #conv-results > ListItem.--highlight .conv-head {
        color: #00ff88;
    }

    .conv-summary {
        color: #667;
    }

    /* ── Settings view (center pane) ─────────────────────────────── */
    SettingsView {
        width: 1fr;
        height: 1fr;
        background: #0a0a12;
        align-horizontal: center;
        overflow-y: auto;
    }

    #settings-box {
        width: 80;
        max-width: 100%;
        height: auto;
        border: solid #00ff88;
        background: #0e0e18;
        padding: 1 2;
        margin: 1 0;
    }

    /* ── task view (center pane) ─────────────────────────────────── */
    TaskView {
        width: 1fr;
        height: 1fr;
        background: #0a0a12;
        padding: 1 2;
        scrollbar-size: 1 1;
    }

    /* the row whose task is open in the center pane */
    #task-list > ListItem.row-active {
        background: #1a3328;
    }

    /* ── layout settings controls ────────────────────────────────── */
    .width-row {
        height: 3;
        margin-bottom: 1;
    }

    .width-row Button {
        min-width: 5;
        width: 5;
        background: #1a1a2e;
        color: #c8c8d4;
        border: solid #333355;
    }

    .width-row Button:hover {
        background: #254840;
        color: #00ff88;
    }

    #width-value {
        width: 8;
        height: 3;
        content-align: center middle;
        color: #00ff88;
    }

    .rail-row {
        height: auto;
        margin-bottom: 1;
    }

    #rail-checkbox {
        background: #0e0e18;
        color: #888899;
        border: none;
    }

    #rail-checkbox > .toggle--label {
        color: #888899;
    }

    #settings-title {
        width: 100%;
        height: 1;
        color: #00ff88;
        text-align: center;
        margin-bottom: 1;
    }

    .settings-section-label {
        color: #448866;
        margin-top: 1;
    }

    .settings-hint {
        color: #555566;
        margin-bottom: 1;
    }

    /* ── font catalogue ───────────────────────────────────────────────── */
    #font-catalogue {
        height: auto;
        max-height: 22;
        border: solid #252535;
        background: #0c0c18;
        margin-bottom: 1;
        overflow-y: auto;
        scrollbar-size: 1 1;
        scrollbar-background: #0c0c18;
        scrollbar-color: #2a2a40;
    }

    .font-row {
        height: auto;
        padding: 0 1;
        background: #0c0c18;
        border-bottom: solid #18182a;
    }

    .font-row:hover {
        background: #14142a;
    }

    .font-row-selected {
        background: #0e2218 !important;
        border-left: thick #00ff88;
    }

    .font-dot-on {
        width: 2;
        color: #00ff88;
        margin-top: 0;
    }

    .font-dot-off {
        width: 2;
        color: #333348;
        margin-top: 0;
    }

    .font-row-text {
        height: auto;
        padding: 0;
    }

    .font-name {
        color: #d0d0e0;
        text-style: bold;
    }

    .font-row-selected .font-name {
        color: #00ff88;
    }

    .font-tag {
        color: #50506a;
        text-style: italic;
    }

    /* ── custom font input row ────────────────────────────────────────── */
    .font-custom-row {
        height: 3;
        margin-bottom: 1;
    }

    #font-family-input {
        height: 3;
        border: solid #252535;
        background: #12121e;
        color: #c8c8d4;
        margin-bottom: 0;
    }

    #font-family-input:focus {
        border: solid #00ff88;
    }

    #font-copy-btn {
        width: auto;
        min-width: 10;
        height: 3;
        background: #1a3328;
        color: #00ff88;
        border: none;
        margin-top: 0;
        margin-left: 1;
        margin-bottom: 0;
    }

    #font-copy-btn:hover {
        background: #254840;
    }

    #font-size-radio {
        height: auto;
        background: #0e0e18;
        border: none;
        margin-bottom: 1;
    }

    #font-size-radio > RadioButton {
        background: #0e0e18;
        color: #888899;
    }

    #font-size-radio > RadioButton.-selected {
        color: #00ff88;
    }

    .settings-btn-row {
        height: 3;
        align-horizontal: right;
        margin-top: 1;
    }

    #settings-save-btn {
        background: #1a3328;
        color: #00ff88;
        border: solid #448866;
        margin-left: 1;
        min-width: 10;
    }

    #settings-save-btn:hover {
        background: #254840;
    }

    #settings-cancel-btn {
        background: #1a1a2e;
        color: #888899;
        border: solid #333355;
        min-width: 10;
    }

    #settings-cancel-btn:hover {
        background: #252535;
        color: #c8c8d4;
    }

    #settings-status {
        height: 1;
        color: #448866;
        text-align: center;
        margin-top: 0;
    }
    """

    BINDINGS = [
        # ctrl+d used to quit — but it is also "delete char / EOF" muscle
        # memory and sits one key from ctrl+s, so a slip killed the app (and
        # any unsaved editor buffers) instantly. Quit is ctrl+q only, and it
        # now routes through the unsaved-changes prompt.
        Binding("ctrl+q", "request_quit", "Quit", priority=True),
        Binding("ctrl+b", "toggle_files", "Files"),
        Binding("ctrl+e", "toggle_editor", "Editor"),
        Binding("ctrl+p", "find_file", "Go to file"),
        Binding("f1", "show_help", "Keys"),
        # ── Right-panel resize & file paging — ONE robust scheme ────────────
        # We standardise on **alt+<letter>** as the primary chord and the
        # **function keys** as aliases. Rationale, learned the hard way:
        #   * ctrl+[ is literally ESC at the terminal layer (ctrl+[ == 0x1b),
        #     so it was triggering the editor's "escape = close file" — that's
        #     the "ctrl+[ closes one" bug. Never bind ctrl+bracket.
        #   * ctrl+arrow and ctrl+punctuation are mangled / swallowed by VTE
        #     (xfce4-terminal) and several multiplexers.
        #   * alt+<letter> is delivered as a clean ESC-prefixed sequence by
        #     essentially every terminal (VTE, kitty, alacritty, tmux, ssh),
        #     never collides with text entry, and is easy to remember.
        # Mnemonics (vim-flavoured):
        #   resize:  alt+h = narrower,  alt+l = wider     (h/l = left/right)
        #   paging:  alt+j = prev file, alt+k = next file  (j/k = up/down list)
        # All are priority bindings AND re-dispatched from RyuTUI.on_key and the
        # TextArea subclasses, so they fire regardless of which widget is focused.
        Binding("alt+h", "narrow_right", "Narrower panel", show=False, priority=True),
        Binding("alt+l", "widen_right", "Wider panel", show=False, priority=True),
        Binding("f5", "narrow_right", "Narrower panel", show=False, priority=True),
        Binding("f6", "widen_right", "Wider panel", show=False, priority=True),
        Binding("alt+j", "page_editor_prev", "Prev file", show=False, priority=True),
        Binding("alt+k", "page_editor_next", "Next file", show=False, priority=True),
        Binding("f7", "page_editor_prev", "Prev file", show=False, priority=True),
        Binding("f8", "page_editor_next", "Next file", show=False, priority=True),
        Binding("alt+r", "toggle_right_column", "Right column", show=False, priority=True),
        Binding("f9", "toggle_right_column", "Right column", show=False, priority=True),
        Binding("escape", "show_conversation", "Chat", show=False),
        Binding("ctrl+n", "new_session", "New session"),
        Binding("ctrl+tab", "next_session", "Next session", show=False),
        Binding("ctrl+comma", "open_settings", "Settings", show=False, priority=True),
        # NOT ctrl+r: that is the editor's "reload from disk", and the
        # app-level priority pass runs before the focused widget, so binding it
        # here would silently shadow reload. alt+c / f2 follow the established
        # alt+<letter>-with-function-key-alias scheme.
        Binding("alt+c", "open_conversations", "Conversations", show=False, priority=True),
        Binding("f2", "open_conversations", "Conversations", priority=True),
        # Tab / shift+tab walk an EXPLICIT ring of workspace regions (see
        # _focus_ring) rather than Textual's default DOM-order walk over every
        # focusable widget. Priority so they beat the Screen-level defaults.
        Binding("tab", "focus_ring_next", "Next pane", show=False, priority=True),
        Binding("shift+tab", "focus_ring_prev", "Prev pane", show=False, priority=True),
    ]

    # Right-column width bounds (cells).
    _RIGHT_MIN_WIDTH = 24
    _RIGHT_MAX_WIDTH = 80
    _RIGHT_STEP = 4

    def __init__(self) -> None:
        super().__init__()
        self._startup_error: str | None = None
        # Loaded BEFORE Ryu(): _apply_tui_config_defaults runs as a
        # config_mutator inside Ryu.__init__ and reads these, so they cannot
        # wait for the assignment further down.
        self._tui_settings: dict = _load_tui_settings()
        try:
            self.ryu: Ryu | None = Ryu(config_mutator=self._apply_tui_config_defaults)
            # Route gated-permission approval prompts through a modal.
            # exec_tool runs in a worker thread (asyncio.to_thread), so the
            # approver marshals to the UI thread and blocks the worker on a
            # threading.Event until the user answers.
            self.ryu.tool_executor.permissions.approver = self._permission_approver
        except Exception as e:
            self.ryu = None
            self._startup_error = str(e)
        self._version = self._get_version()
        self._waiting_for_input = False
        self._input_event: asyncio.Event | None = None
        self._input_response: str = ""
        self._processing = False
        # ── Streaming render state ────────────────────────────────────
        # _stream_block is the assistant MessageBlock currently receiving
        # token deltas; _stream_text is its accumulated text (kept separately
        # so we record scrollback exactly once, on completion).
        self._stream_block: MessageBlock | None = None
        self._stream_text: str = ""
        # Whether the last stream actually emitted text — drives duplicate
        # suppression in _handle_response.
        self._last_stream_had_text: bool = False
        # Queue for steering messages typed while the agent is running.
        # Drained and injected as a synthetic user note on each tool-results cycle.
        self._steering_queue: collections.deque[str] = collections.deque()
        # Collapse state of each right-column pane (False = expanded).
        self._collapsed_panes: dict[str, bool] = {
            "files-panel": False,  # file tree starts expanded
            "task-panel": False,
            "agent-panel": False,
        }
        # Rail mode: the whole right column minimised to a vertical strip.
        self._rail: bool = False
        # Collapse state to restore when leaving rail mode.
        self._pre_rail: dict[str, bool] = {}
        # True when *we* railed the column because the terminal got narrow
        # (so we may un-rail it later); False when the user asked for it.
        self._auto_rail: bool = False
        # TUI settings (font family pref + UI scale + right-column width) are
        # loaded at the top of __init__, before Ryu() — see above.
        self._font_size: str = self._tui_settings.get("font_size", "m")
        # Current right-column width in cells (persisted across sessions).
        try:
            saved_width = int(self._tui_settings.get("right_width", 34))
        except (TypeError, ValueError):
            saved_width = 34
        self._right_width = max(self._RIGHT_MIN_WIDTH, min(self._RIGHT_MAX_WIDTH, saved_width))
        self._rail = bool(self._tui_settings.get("right_rail", False))

    # ── Config defaults owned by the TUI ──────────────────────────────────────

    #: The TUI defaults to Opus rather than the library default (Fable). The
    #: TUI is the interactive, human-supervised surface — the session where
    #: reasoning quality dominates and per-token cost is amortised over human
    #: think-time. Headless/library callers keep the cheaper default.
    TUI_DEFAULT_MODEL = "opus"

    def _apply_tui_config_defaults(self, cfg) -> None:
        """Apply TUI-owned defaults to a freshly loaded Config.

        Runs as ``Ryu``'s ``config_mutator``: after ``Config.load()`` but
        before ``create_backend()``, which is the only window where changing
        ``model``/``backend`` still affects which client is constructed.

        Precedence, strongest first:
          1. ``~/.ryu/config.yml`` / project config  (user typed it)
          2. ``~/.ryu/tui_settings.json``            (user picked it in ⚙)
          3. ``TUI_DEFAULT_MODEL`` / library default

        Rule 1 beating rule 3 is what ``is_field_default`` buys us: we only
        substitute Opus when the model is still the untouched dataclass
        default. Overriding an explicit config value from a UI preset would
        be a silent, very confusing lie.
        """
        settings = self._tui_settings or {}

        chosen_model = str(settings.get("model", "") or "").strip()
        if chosen_model:
            cfg.model = chosen_model
        elif cfg.is_field_default("model"):
            cfg.model = self.TUI_DEFAULT_MODEL

        chosen_backend = str(settings.get("backend", "") or "").strip()
        if chosen_backend:
            cfg.backend = chosen_backend

        chosen_set = str(settings.get("tool_set", "") or "").strip()
        if chosen_set and cfg.is_field_default("tool_set"):
            cfg.apply_tool_set(chosen_set)

    def _get_version(self) -> str:
        try:
            version_file = Path(__file__).parent / "VERSION"
            return version_file.read_text().strip()
        except Exception:
            return "?"

    def _get_token_count(self) -> int:
        return self.ryu.api.count_tokens_estimate(self.ryu.messages)

    def _system_prompt_path(self) -> str:
        """Path of the system prompt actually in force (project override wins)."""
        custom = Path.cwd() / ".ryu" / "system_prompt.txt"
        if custom.exists():
            return str(custom)
        return str(Path(__file__).parent / "ryu_ai" / "templates" / "system_prompt.txt")

    def _plan_label(self) -> str:
        """Subscription plan (pro/max) when the backend is subscription-billed."""
        try:
            return str(getattr(self.ryu.api, "subscription_type", "") or "")
        except Exception:
            return ""

    def _session_label(self) -> str:
        """Active session name, or "" when only the main session exists."""
        try:
            if len(self.ryu.sessions) <= 1:
                return ""
            return str(self.ryu.sessions.active.name or "")
        except Exception:
            return ""

    def compose(self) -> ComposeResult:
        sys_mode = self.ryu.get_system_mode() if self.ryu else "error"
        backend = self.ryu.api.backend_name if self.ryu else ""
        model = self.ryu.config.model if self.ryu else ""
        max_ctx = self.ryu.config.max_context_token_count if self.ryu else 0
        yield StatusBar(
            version=self._version,
            cwd=str(Path.cwd()),
            tokens=0,
            sys_mode=sys_mode,
            backend=backend,
            model=model,
            system_path=self._system_prompt_path() if self.ryu else "",
            max_context=max_ctx,
            plan=self._plan_label() if self.ryu else "",
            state="error" if self._startup_error else "idle",
        )
        with Horizontal(id="main-area"):
            with ContentSwitcher(initial="conversation", id="center"):
                yield ConversationPane(id="conversation")
                yield FileEditorPanel(id="editor")
                yield AgentTranscript(id="agent-view")
                yield TaskView(id="task-view")
                yield SettingsView(self._tui_settings, id="settings-view")
            with Vertical(id="right-panels"):
                yield FileTreePanel(id="files-panel")
                yield TaskPanel(id="task-panel")
                yield AgentPanel(id="agent-panel")
        with Vertical(id="input-container"):
            yield ChatInput(id="user-input")

    def on_mount(self) -> None:
        if self._startup_error:
            pane = self.query_one("#conversation", ConversationPane)
            block = Static(
                f"Startup error — could not initialise Ryu:\n\n{self._startup_error}\n\nFix the error above and restart.",
                markup=False,
            )
            block.styles.color = "#ff4444"
            block.styles.margin = (1, 0)
            pane.mount(block)
            self.query_one("#user-input", ChatInput).disabled = True
            return
        # Smart scroll: anchor keeps the pane pinned to the bottom as new
        # content arrives, but RELEASES while the user scrolls back through
        # history and re-engages once they return to the bottom.
        self.query_one("#conversation", ConversationPane).anchor()
        self.query_one("#user-input", ChatInput).focus()
        # Header spinner: only repaints while the agent is actually working.
        self.set_interval(0.4, self._tick_header)
        self._update_status()
        # Live side panels: poll task files + agent registry, and bridge
        # orchestrator worker-thread events onto the UI thread.
        self._viewing_agent: str | None = None
        self.set_interval(2.0, self._refresh_panels)
        # Keep the file tree in sync with the filesystem (the agent writes
        # files out-of-band). Reload on a slower cadence than the panels and
        # skip it while the tree is focused so we never yank the cursor while
        # the user is navigating.
        self.set_interval(4.0, self._reload_file_tree)
        self.ryu.orchestrator.on_event = self._on_agent_event
        self._refresh_panels()
        # Conversation archive. We deliberately do NOT replay history at
        # startup: parsing a large transcript and mounting hundreds of widgets
        # was the dominant cost of `on_mount`, and it silently reattached you
        # to yesterday's context. Start fresh; restore on request with alt+c
        # or /conversations. Legacy scrollback is folded into the archive once,
        # off the startup path, so nothing is lost.
        self.set_interval(30.0, self._persist_scrollback)
        self.call_after_refresh(self._import_legacy_scrollback)
        # Apply initial collapse state for the right-column panes.
        for pane_id in self._collapsed_panes:
            self._apply_pane_collapse(pane_id)
        self._reorder_right_panes()
        # Rail mode last: it owns the column width and the header rendering.
        if self._rail:
            self._pre_rail = dict(self._collapsed_panes)
            self._apply_rail()
        else:
            self._apply_right_width()
        # Apply saved UI scale from settings.
        self._apply_font_size(self._font_size)

    def _tick_header(self) -> None:
        """Drive the header's activity spinner (no-op while idle)."""
        try:
            self.query_one(StatusBar).tick()
        except Exception:
            pass

    # ── side panels: dynamic refresh ────────────────────────────────
    def _refresh_panels(self) -> None:
        try:
            panel = self.query_one("#task-panel", TaskPanel)
            panel.refresh_tasks()
            # Keep an open task view in sync with on-disk state.
            panel.refresh_open_detail()
        except Exception:
            pass
        try:
            snapshot = self.ryu.orchestrator.snapshot() if self.ryu else []
            sessions = (
                self.ryu.sessions.snapshot(self.ryu.api.count_tokens_estimate)
                if self.ryu else []
            )
            # Always surface the sessions tier (including the lone main session)
            # so the panel is never mysteriously empty — the user can always see
            # and select the active session, and subagents appear beneath it.
            self.query_one("#agent-panel", AgentPanel).refresh_agents(snapshot, sessions)
            if self._viewing_agent:
                transcript = self.ryu.orchestrator.get_transcript(self._viewing_agent)
                self.query_one("#agent-view", AgentTranscript).show(transcript)
        except Exception:
            pass

    def _reload_file_tree(self) -> None:
        """Refresh the nav tree from disk, preserving expand state + cursor."""
        try:
            tree = self.query_one("#nav-tree", NavTree)
        except Exception:
            return
        # The agent writes files out-of-band; pick those edits up in any tab
        # the user hasn't touched, so the editor never shows a stale buffer.
        try:
            editor = self.query_one("#editor", FileEditorPanel)
            for doc in list(editor._docs):
                editor.reload_if_unmodified(doc.path)
        except Exception:
            pass
        # Don't disturb the user mid-navigation.
        if tree.has_focus:
            return
        try:
            tree.reload_preserving_state()
        except Exception:
            pass

    def _on_agent_event(self, event: dict[str, Any]) -> None:
        """Orchestrator callback — fires on subagent worker threads."""
        try:
            self.call_from_thread(self._refresh_panels)
        except Exception:
            pass

    # ── center view switching (conversation / editor / agent context) ──
    def _show_view(self, view: str) -> None:
        self.query_one("#center", ContentSwitcher).current = view
        if view != "agent-view":
            self._viewing_agent = None
        if view == "conversation":
            self.query_one("#user-input", ChatInput).focus()
        elif view == "editor":
            self.query_one("#editor", FileEditorPanel)._focus_current()
        elif view == "task-view":
            # Focus so esc / ctrl+c (copy) reach the view rather than the input.
            self.call_after_refresh(lambda: self._safe_focus("#task-view"))
        elif view == "settings-view":
            self.call_after_refresh(lambda: self._safe_focus("#settings-view"))

    # ── tab focus ring ──────────────────────────────────────────────────
    # Textual's default tab handling walks every focusable widget in DOM
    # order. That is wrong here for two reasons:
    #
    #   1. COST. Conversation blocks (MessageBlock / ToolOutput / SummaryCard)
    #      subclass TextArea, which is focusable by default. A long session has
    #      hundreds of them, so Tab crawled through the transcript one block at
    #      a time — the "tabbing lags" symptom. It was not slow code; it was
    #      hundreds of stops nobody wanted.
    #   2. SEMANTICS. Tab should move between *regions of work*, not between
    #      paragraphs of chat output.
    #
    # So we define the ring explicitly, in the order asked for:
    #
    #      chat input → [main pane, only if it holds an open file]
    #                 → file picker → tasks → agent sessions → (wrap)
    #
    # The main pane is skipped whenever it is showing chat content, and
    # right-column panes are skipped while collapsed or railed, so the ring
    # only ever contains places you can actually do something.
    _RING_PANES = (
        ("files-panel", "#nav-tree"),
        ("task-panel", "#task-list"),
        ("agent-panel", "#agent-list"),
    )

    def _focus_ring(self) -> list:
        """The widgets Tab cycles through, in order, given current UI state."""
        ring: list = []

        def _add(selector: str) -> None:
            try:
                widget = self.query_one(selector)
            except Exception:
                return
            if widget.focusable:
                ring.append(widget)

        _add("#user-input")

        # Main pane: only joins the ring when it is showing something you can
        # edit or navigate — an open file, a task detail, settings, or an agent
        # transcript. Plain conversation content is never a tab stop.
        try:
            current = self.query_one("#center", ContentSwitcher).current
        except Exception:
            current = None
        if current == "editor":
            editor = self.query_one("#editor", FileEditorPanel)
            if editor.open_count:
                area = editor.current_area()
                if area is not None and area.focusable:
                    ring.append(area)
        elif current in ("task-view", "agent-view", "settings-view"):
            _add(f"#{current}")

        # Right column: file picker → tasks → agent sessions. A collapsed or
        # railed pane contributes nothing.
        if not self._rail:
            for pane_id, selector in self._RING_PANES:
                if self._collapsed_panes.get(pane_id, False):
                    continue
                _add(selector)
        return ring

    def _cycle_focus(self, step: int) -> None:
        """Move focus by *step* positions around the ring."""
        ring = self._focus_ring()
        if not ring:
            return
        focused = self.focused
        # Match on the focused widget or its nearest ring ancestor, so focus
        # sitting on a child (e.g. a ListItem) still advances predictably.
        index = None
        for i, widget in enumerate(ring):
            node = focused
            while node is not None:
                if node is widget:
                    index = i
                    break
                node = node.parent
            if index is not None:
                break
        target = ring[0] if index is None else ring[(index + step) % len(ring)]
        target.focus()

    def _tab_consumed_by_widget(self) -> bool:
        """True when the focused widget owns Tab and we must not steal it.

        App-level priority bindings are checked BEFORE the focused widget sees
        the key, so without this the ring would swallow slash-command
        tab-completion in the chat input.
        """
        focused = self.focused
        if isinstance(focused, ChatInput):
            # Completion only applies to a single-line slash command.
            text = focused.text
            return text.startswith("/") and "\n" not in text
        return False

    def action_focus_ring_next(self) -> None:
        if self._tab_consumed_by_widget():
            self.query_one("#user-input", ChatInput).complete_slash()
            return
        self._cycle_focus(1)

    def action_focus_ring_prev(self) -> None:
        if self._tab_consumed_by_widget():
            return
        self._cycle_focus(-1)

    def _safe_focus(self, selector: str) -> None:
        """Focus a center view once it has actually been revealed.

        A widget inside a hidden ContentSwitcher slot cannot take focus, so
        this is always deferred behind a refresh.
        """
        try:
            widget = self.query_one(selector)
        except Exception:
            return
        try:
            if widget.focusable:
                widget.focus()
            else:
                nxt = next((c for c in widget.query("*") if c.focusable), None)
                if nxt is not None:
                    nxt.focus()
        except Exception:
            pass

    # ── right-column panes: collapse / expand / resize ──────────────────
    def _apply_pane_collapse(self, pane_id: str) -> None:
        """Reflect ``self._collapsed_panes[pane_id]`` onto the live widget."""
        try:
            pane = self.query_one(f"#{pane_id}", Vertical)
        except Exception:
            return
        collapsed = self._collapsed_panes.get(pane_id, False)
        pane.set_class(collapsed, "collapsed")
        # Update the header arrow glyph.
        try:
            pane.query_one(PaneHeader).set_arrow(collapsed)
        except Exception:
            pass

    def _reorder_right_panes(self) -> None:
        """Sink collapsed panes to the bottom of the right column.

        Expanded panes keep their natural order at the top (sharing the
        flexible 1fr space); collapsed panes stack as single-row headers
        beneath them.
        """
        try:
            container = self.query_one("#right-panels", Vertical)
        except Exception:
            return
        order = ["files-panel", "task-panel", "agent-panel"]
        expanded = [p for p in order if not self._collapsed_panes.get(p, False)]
        collapsed = [p for p in order if self._collapsed_panes.get(p, False)]
        desired = expanded + collapsed
        # Resolve widget references up-front; skip any that can't be found.
        widgets = []
        for pid in desired:
            try:
                widgets.append(self.query_one(f"#{pid}", Vertical))
            except Exception:
                pass
        # Re-insert each widget at the correct position by moving it
        # relative to the previous one in the desired order.
        for i, widget in enumerate(widgets):
            try:
                if i == 0:
                    # Move the first desired widget to position 0 (before
                    # whatever is currently at index 0).
                    current_first = container._nodes[0]
                    if widget is not current_first:
                        container.move_child(widget, before=current_first)
                else:
                    # Move each subsequent widget to sit immediately after
                    # the previous one in our desired sequence.
                    container.move_child(widget, after=widgets[i - 1])
            except Exception:
                pass

    # ── the rail: right column minimised to a vertical strip ───────────
    _RAIL_WIDTH = 4
    _PANE_ORDER: ClassVar[tuple[str, ...]] = ("files-panel", "task-panel", "agent-panel")

    def _all_panes_collapsed(self) -> bool:
        return all(self._collapsed_panes.get(p, False) for p in self._PANE_ORDER)

    def _apply_rail(self) -> None:
        """Reflect ``self._rail`` onto the column, its panes and their headers."""
        try:
            column = self.query_one("#right-panels", Vertical)
        except Exception:
            return
        column.set_class(self._rail, "rail")
        for pane_id in self._PANE_ORDER:
            try:
                self.query_one(f"#{pane_id}", Vertical).query_one(PaneHeader).set_rail(self._rail)
            except Exception:
                pass
        self._apply_right_width()

    def enter_rail(self) -> None:
        """Minimise the right column to a clickable vertical rail."""
        if self._rail:
            return
        # Remember which panes were open so restoring feels like undo.
        self._pre_rail = dict(self._collapsed_panes)
        self._rail = True
        self._apply_rail()
        # An auto-rail is a response to the terminal, not a preference —
        # don't burn it into settings.
        if not self._auto_rail:
            self._persist_right_width()

    def exit_rail(self, only: str | None = None) -> None:
        """Restore the right column.

        ``only`` (a pane id) expands just that pane and leaves the rest
        collapsed — that's what clicking a single rail label should do.
        Otherwise the pre-rail layout is restored, falling back to *all
        expanded* when the pre-rail state was itself fully collapsed.
        """
        if not self._rail:
            return
        self._rail = False
        if only is not None:
            # An explicit "open this one" overrides an automatic rail, so a
            # later resize won't yank the column shut again.
            self._auto_rail = False
            self._collapsed_panes = {p: p != only for p in self._PANE_ORDER}
        else:
            restore = self._pre_rail or {}
            if not restore or all(restore.get(p, False) for p in self._PANE_ORDER):
                restore = dict.fromkeys(self._PANE_ORDER, False)
            self._collapsed_panes = {p: restore.get(p, False) for p in self._PANE_ORDER}
        self._apply_rail()
        for pane_id in self._PANE_ORDER:
            self._apply_pane_collapse(pane_id)
        self._reorder_right_panes()
        self._relayout_right_panes()
        if not self._auto_rail:
            self._persist_right_width()

    def action_toggle_right_column(self) -> None:
        """alt+r / f9 — minimise the right column to a rail, or bring it back."""
        self._auto_rail = False
        if self._rail:
            self.exit_rail()
            self.notify("Right column restored", timeout=1.0)
        else:
            self.enter_rail()
            self.notify("Right column minimised — alt+r to restore", timeout=1.5)

    # ── responsive: don't let the sidebar strangle the conversation ─────
    _MIN_CENTER_WIDTH = 56

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Auto-rail on terminals too narrow to host both columns.

        The center column is where the work happens; below
        ``_MIN_CENTER_WIDTH`` usable cells the sidebar is doing more harm than
        good, so it folds to the rail and unfolds again when there's room.
        ``_auto_rail`` records that *we* folded it, so a user who explicitly
        minimised the column never gets it re-opened behind their back.
        """
        try:
            total = int(event.size.width)
        except Exception:
            return
        cramped = (total - self._right_width) < self._MIN_CENTER_WIDTH
        if cramped and not self._rail:
            self._auto_rail = True
            self.enter_rail()
        elif not cramped and self._rail and self._auto_rail:
            self._auto_rail = False
            self.exit_rail()

    def toggle_right_pane(self, pane_id: str) -> None:
        """Collapse/expand a right-column pane (called from header click).

        Two extra behaviours make the column feel like a real IDE sidebar:
          * clicking a rail label pops the column back out on that pane;
          * collapsing the *last* open pane minimises the whole column
            instead of leaving three dead header rows eating 34 cells.
        """
        if self._rail:
            self.exit_rail(only=pane_id)
            return
        self._collapsed_panes[pane_id] = not self._collapsed_panes.get(pane_id, False)
        self._apply_pane_collapse(pane_id)
        self._reorder_right_panes()
        if self._all_panes_collapsed():
            self.enter_rail()

    def action_toggle_files(self) -> None:
        """Ctrl+B — expand the file tree (if collapsed) and focus it."""
        if self._rail:
            self.exit_rail(only="files-panel")
            try:
                self.query_one("#nav-tree", NavTree).focus()
            except Exception:
                pass
            return
        collapsed = self._collapsed_panes.get("files-panel", False)
        if collapsed:
            self._collapsed_panes["files-panel"] = False
            self._apply_pane_collapse("files-panel")
            self._reorder_right_panes()
            try:
                self.query_one("#nav-tree", NavTree).focus()
            except Exception:
                pass
        else:
            # Already open → collapse it again.
            self.toggle_right_pane("files-panel")
            self._show_view("conversation")

    def action_toggle_editor(self) -> None:
        """Ctrl+E — flip between the editor and the conversation."""
        switcher = self.query_one("#center", ContentSwitcher)
        if switcher.current == "editor":
            self._show_view("conversation")
        elif self.query_one("#editor", FileEditorPanel).open_count:
            self._show_view("editor")
        else:
            self.notify("No file open — ctrl+p to find one, ctrl+b for the tree", timeout=2.0)

    # ── quitting: never lose unsaved editor buffers ────────────────────
    def action_request_quit(self) -> None:
        """Ctrl+Q — quit, prompting if any editor buffer is dirty."""
        try:
            editor = self.query_one("#editor", FileEditorPanel)
            dirty = editor.dirty_docs()
        except Exception:
            dirty = []
        if not dirty:
            self._persist_scrollback()
            self.exit()
            return
        names = ", ".join(d.path.name for d in dirty[:5])
        if len(dirty) > 5:
            names += f", +{len(dirty) - 5} more"

        def _answered(choice: str | None) -> None:
            if choice == "save":
                editor.save_all()
                if not editor.dirty_docs():
                    self._persist_scrollback()
                    self.exit()
                else:
                    self.notify("Some files could not be saved — not quitting.", severity="error")
            elif choice == "discard":
                self._persist_scrollback()
                self.exit()

        self.push_screen(
            ConfirmScreen(
                "Unsaved changes",
                f"{len(dirty)} file(s) have unsaved changes:\n{names}\n\nSave before quitting?",
                [("save", "Save & quit"), ("discard", "Quit anyway"), ("cancel", "Cancel")],
            ),
            _answered,
        )

    def action_save_file(self) -> None:
        """Ctrl+S from anywhere — save the visible document if the editor is up."""
        try:
            editor = self.query_one("#editor", FileEditorPanel)
        except Exception:
            return
        if editor.open_count:
            editor.save()

    def action_show_help(self) -> None:
        """F1 — the keyboard reference, as a conversation card (always current)."""
        self._add_summary_card(_KEY_HELP, title="keys")

    def action_find_file(self) -> None:
        """Ctrl+P — pop the fuzzy file finder; open the chosen file."""
        def _opened(path: Path | None) -> None:
            if path is not None:
                self._open_file_path(path)
        self.push_screen(FileFinderScreen(Path.cwd()), _opened)

    def _open_file_path(self, path: Path) -> None:
        """Open a file in the (multi-document) editor and reveal it.

        ``load`` reveals the editor and takes focus itself (it has to — focus
        can only land once the new EditorArea has actually mounted).
        """
        self.query_one("#editor", FileEditorPanel).load(path)

    def _apply_right_width(self, *, announce: bool = False) -> None:
        """Push ``self._right_width`` onto the right column and force a relayout."""
        try:
            panel = self.query_one("#right-panels", Vertical)
        except Exception:
            return
        # In rail mode the column is pinned to a narrow strip; the user's
        # chosen width is preserved and reapplied on restore.
        width = self._RAIL_WIDTH if self._rail else self._right_width
        # Set both width and min/max so the explicit value wins over the CSS
        # bounds, then refresh layout so the change is visible immediately.
        panel.styles.width = width
        panel.styles.min_width = width
        panel.styles.max_width = width
        self.refresh(layout=True)
        # Textual only fires Resize on widgets whose size actually changed, and
        # the panes cache their rendered rows -- so explicitly invalidate them
        # here.  Without this the labels keep their old truncation width and
        # widening the pane appears to do nothing to the text.
        self.call_after_refresh(self._relayout_right_panes)
        if announce and not self._rail:
            self.notify(f"Right panel width: {self._right_width}", timeout=1.0)

    def _relayout_right_panes(self) -> None:
        """Ask each right-column pane to re-render its content at the new width."""
        for selector, kind in (("#task-panel", TaskPanel), ("#agent-panel", AgentPanel)):
            try:
                self.query_one(selector, kind).relayout_content()
            except Exception:
                pass
        # The file tree re-flows on its own, but nudge a layout pass so the
        # column's children settle at the new width.
        self.refresh(layout=True)

    # ── Definitive key dispatch ────────────────────────────────────────────
    # The binding system loses to focused TextAreas in some Textual/terminal
    # combos (VTE inserts the literal char before the priority binding fires).
    # This table is the single source of truth for the panel/paging hotkeys,
    # consulted both here (App.on_key, fires during bubbling) and inside the
    # TextArea subclasses (ChatInput/EditorArea._on_key, fires *before* the
    # widget consumes the key). Match on event.key first, then fall back to
    # the (modifier, character) pair for terminals that don't name the combo.
    #   resize: alt+h / alt+l   paging: alt+j / alt+k   (aliases: f5-f8)
    _PANEL_PAGE_ACTIONS: dict[str, str] = {
        # right-panel resize
        "alt+h": "narrow_right",
        "alt+l": "widen_right",
        "f5": "narrow_right",
        "f6": "widen_right",
        # document paging
        "alt+j": "page_editor_prev",
        "alt+k": "page_editor_next",
        "f7": "page_editor_prev",
        "f8": "page_editor_next",
        # whole right column: minimise to a rail / restore
        "alt+r": "toggle_right_column",
        "f9": "toggle_right_column",
    }

    # App-global chords that a focused TextArea would otherwise eat.
    # TextArea binds ctrl+e to "end of line" (emacs habit), which meant the
    # advertised "ctrl+e = editor" simply did nothing while the chat input had
    # focus — i.e. almost always. These are dispatched ahead of the widget so
    # the documented key does the documented thing everywhere. Line-end is
    # still reachable with the End key.
    _GLOBAL_ACTIONS: ClassVar[dict[str, str]] = {
        "ctrl+e": "toggle_editor",
        "ctrl+b": "toggle_files",
        "ctrl+p": "find_file",
        "f1": "show_help",
    }

    # alt+<letter> as it may surface on terminals that report the raw char
    # plus the meta flag rather than the canonical "alt+x" key name.
    _ALT_CHAR_ACTIONS: dict[str, str] = {
        "h": "narrow_right", "l": "widen_right",
        "j": "page_editor_prev", "k": "page_editor_next",
        "r": "toggle_right_column",
    }

    @classmethod
    def resolve_hotkey(cls, event) -> str | None:
        """Return the action name for a key event, or None.

        Two-stage match for maximum terminal robustness:
          1. canonical Textual key name ("alt+h", "f5", …);
          2. meta/alt flag + raw character ("h"), for terminals that surface
             alt-chords as ESC-prefixed characters without a named combo.
        """
        action = cls._PANEL_PAGE_ACTIONS.get(event.key)
        if action is not None:
            return action
        action = cls._GLOBAL_ACTIONS.get(event.key)
        if action is not None:
            return action
        key = getattr(event, "key", "") or ""
        if key.startswith("alt+"):
            return cls._ALT_CHAR_ACTIONS.get(key[4:])
        # Some drivers deliver alt+x as character 'x' with a meta flag set.
        if getattr(event, "character", None) and (
            getattr(event, "meta", False) or getattr(event, "alt", False)
        ):
            return cls._ALT_CHAR_ACTIONS.get(event.character)
        return None

    def dispatch_hotkey(self, event) -> bool:
        """If ``event`` is a panel/paging hotkey, run it and return True."""
        action = self.resolve_hotkey(event)
        if action is None:
            return False
        getattr(self, f"action_{action}")()
        event.prevent_default()
        event.stop()
        return True

    def on_key(self, event) -> None:
        # Last-resort catch for when a non-TextArea widget has focus and the
        # priority binding still didn't fire (terminal-specific encodings).
        self.dispatch_hotkey(event)

    def action_widen_right(self) -> None:
        # Widening out of rail mode is the natural "give me the column back".
        if self._rail:
            self.exit_rail()
            return
        self._right_width = min(self._RIGHT_MAX_WIDTH, self._right_width + self._RIGHT_STEP)
        self._apply_right_width(announce=True)
        self._persist_right_width()

    def action_narrow_right(self) -> None:
        # Narrowing past the minimum tips the column into rail mode rather
        # than bottoming out silently.
        if self._rail:
            return
        if self._right_width <= self._RIGHT_MIN_WIDTH:
            self.enter_rail()
            return
        self._right_width = max(self._RIGHT_MIN_WIDTH, self._right_width - self._RIGHT_STEP)
        self._apply_right_width(announce=True)
        self._persist_right_width()

    def _persist_right_width(self) -> None:
        """Remember the pane width + rail state so they survive a restart."""
        self._tui_settings["right_width"] = self._right_width
        self._tui_settings["right_rail"] = self._rail
        _save_tui_settings(self._tui_settings)

    # ── Settings modal ────────────────────────────────────────────────────────

    def action_open_settings(self) -> None:
        """Ctrl+, — toggle the settings view in the center pane.

        Toggle (not just open): pressing the same key that opened a view should
        put it away again, matching ctrl+e for the editor.
        """
        switcher = self.query_one("#center", ContentSwitcher)
        if switcher.current == "settings-view":
            self.action_show_conversation()
            return
        # Re-sync the controls from live state before showing: width/rail can
        # have been changed by hotkeys since the view was last opened, and a
        # stale widget would silently revert them on Save.
        try:
            self.query_one("#settings-view", SettingsView).sync_from(self._tui_settings, self)
        except Exception:
            pass
        self._show_view("settings-view")

    def _commit_settings(self, result: dict) -> None:
        """Persist settings from the settings view and apply them."""
        self._tui_settings.update(result)
        self._font_size = result.get("font_size", self._font_size)
        try:
            self._right_width = int(result.get("right_width", self._right_width))
        except (TypeError, ValueError):
            pass
        self._rail = bool(result.get("right_rail", self._rail))
        _save_tui_settings(self._tui_settings)
        self._apply_font_size(self._font_size)
        self._apply_rail()

    def _apply_font_size(self, size_key: str) -> None:
        """Apply a UI-density preset by patching inline styles on key widgets.

        Textual is a terminal widget toolkit — it cannot change the terminal's
        actual font size.  Instead we adjust padding and min/max heights to
        create a spacious vs. compact feel that mirrors what a font-size zoom
        would do in a graphical editor.
        """
        preset = _FONT_SIZE_PRESETS.get(size_key, _FONT_SIZE_PRESETS["m"])
        pad = preset["padding"]
        input_min = preset["input_min"]
        input_max = preset["input_max"]

        # ConversationPane padding
        try:
            pane = self.query_one("#conversation", ConversationPane)
            pane.styles.padding = (0, pad + 1)
        except Exception:
            pass

        # MessageBlock / SummaryCard: adjust padding via dynamic CSS injection
        # We inject an override block and call refresh_css so it takes effect.
        mp = preset["msg_padding"]  # e.g. "0 1"
        override_css = f"""
MessageBlock {{
    padding: {mp};
}}
SummaryCard {{
    padding: {mp};
}}
"""
        try:
            self.stylesheet.add_source(override_css)
            self.refresh_css()
        except Exception:
            pass

        # ChatInput height
        try:
            chat = self.query_one("#user-input", ChatInput)
            chat.styles.min_height = input_min
            chat.styles.max_height = input_max
        except Exception:
            pass

    def _page_editor(self, delta: int) -> None:
        """Flip open documents; surface the editor first if it's hidden so
        paging works from the conversation/agent views too."""
        try:
            editor = self.query_one("#editor", FileEditorPanel)
        except Exception:
            return
        if editor.open_count == 0:
            self.notify("No open files to page through.", timeout=1.0)
            return
        # If the editor isn't the visible view, just reveal it (don't also flip,
        # so the first press shows the current file rather than skipping one).
        switcher = self.query_one("#center", ContentSwitcher)
        if switcher.current != "editor":
            self._show_view("editor")
            editor._focus_current()
            return
        editor.page(delta)

    def action_page_editor_next(self) -> None:
        """Page to the next open document (works from any focused widget)."""
        self._page_editor(1)

    def action_page_editor_prev(self) -> None:
        """Page to the previous open document (works from any focused widget)."""
        self._page_editor(-1)

    def action_show_conversation(self) -> None:
        # Esc leaving the task view also clears the panel's "open task" marker,
        # so re-selecting that same row opens it again instead of toggling shut.
        switcher = self.query_one("#center", ContentSwitcher)
        if switcher.current == "task-view":
            try:
                panel = self.query_one("#task-panel", TaskPanel)
                panel._open_task_id = None
                panel._mark_active_row()
            except Exception:
                pass
        if switcher.current != "conversation":
            self._show_view("conversation")

    @on(DirectoryTree.FileSelected, "#nav-tree")
    def _on_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self._open_file_path(event.path)

    @on(ListView.Selected, "#task-list")
    def _on_task_selected(self, event: ListView.Selected) -> None:
        task_id = getattr(event.item, "task_id", None)
        if task_id:
            # Toggle: selecting the already-open task closes the detail pane.
            self.query_one("#task-panel", TaskPanel).toggle_detail(task_id)

    @on(ListView.Selected, "#agent-list")
    def _on_agent_selected(self, event: ListView.Selected) -> None:
        # Session row → switch the active interactive session.
        session_id = getattr(event.item, "session_id", None)
        if session_id is not None:
            self._switch_session(session_id)
            return
        agent_id = getattr(event.item, "agent_id", None)
        if agent_id is None:
            # Header row or leader → show the active conversation.
            self._show_view("conversation")
            return
        # Subagent row → read-only transcript.
        self._viewing_agent = agent_id
        transcript = self.ryu.orchestrator.get_transcript(agent_id)
        view = self.query_one("#agent-view", AgentTranscript)
        view.show(transcript)
        self._show_view("agent-view")

    def _header_state(self) -> str:
        if self._startup_error:
            return "error"
        if self._waiting_for_input:
            return "input"
        return "working" if self._processing else "idle"

    def _update_status(self) -> None:
        if not self.ryu:
            return
        try:
            bar = self.query_one(StatusBar)
        except Exception:
            return
        bar.update_status(
            cwd=str(Path.cwd()),
            tokens=self._get_token_count(),
            sys_mode=self.ryu.get_system_mode_display(),
            backend=self.ryu.api.backend_name,
            model=self.ryu.config.model,
            cost=self.ryu.session_cost,
            active_package=self.ryu.active_package or "",
            system_path=self._system_prompt_path(),
            max_context=self.ryu.config.max_context_token_count,
            plan=self._plan_label(),
            session=self._session_label(),
            state=self._header_state(),
        )

    # ── per-session scrollback records ──────────────────────────────────
    # Each interactive session has its own visible conversation. We record a
    # lightweight description of every mounted block so we can tear down and
    # rebuild the conversation pane when the user switches sessions. ToolBlock
    # records keep a mutable dict so live output updates are captured too.
    def _scrollback(self) -> list:
        """Render-record list for the *active* session (lazily created)."""
        sess = self.ryu.sessions.active
        if not isinstance(sess.scrollback, list):
            sess.scrollback = []
        return sess.scrollback

    def _add_message(self, content: str, role: str) -> None:
        # NOTE: no explicit scroll_end — the pane is anchored (see on_mount),
        # so it follows new content only while the user is at the bottom.
        # Scrolling up releases the anchor; returning to bottom re-engages it.
        pane = self.query_one("#conversation", ConversationPane)
        block = MessageBlock(content, role)
        block.add_class(role)
        block.border_title = "user" if role == "user" else "assistant"
        pane.mount(block)
        self._scrollback().append({"kind": "message", "content": content, "role": role})
        # Don't steal focus from the input while the agent is running
        if not self._processing:
            self.query_one("#user-input", ChatInput).focus()

    def _begin_stream(self) -> MessageBlock:
        """Mount an empty assistant block to receive streamed text.

        Deliberately NOT recorded in scrollback here -- ``_end_stream``
        records the final text once. Appending per token would write
        hundreds of partial duplicates into the persisted transcript.
        """
        pane = self.query_one("#conversation", ConversationPane)
        block = MessageBlock("", "assistant")
        block.add_class("assistant")
        block.border_title = "assistant"
        pane.mount(block)
        self._stream_block = block
        self._stream_text = ""
        return block

    def _append_stream(self, chunk: str) -> None:
        """Append a token chunk to the active streaming block.

        Called from the API worker thread via ``call_from_thread``; safe to
        invoke after the block is gone (a context clear can unmount it).
        """
        block = getattr(self, "_stream_block", None)
        if block is None or not block.is_mounted:
            return
        self._stream_text += chunk
        block.load_text(self._stream_text)
        block.refresh(layout=True)

    def _end_stream(self) -> str:
        """Finalise the streaming block and record it in scrollback once."""
        block = getattr(self, "_stream_block", None)
        text = getattr(self, "_stream_text", "")
        self._stream_block = None
        self._stream_text = ""
        if block is None:
            return text
        if not text:
            # Nothing streamed (e.g. a pure tool_use turn) -- drop the
            # placeholder rather than leaving an empty bordered block.
            if block.is_mounted:
                block.remove()
            return text
        self._scrollback().append({"kind": "message", "content": text, "role": "assistant"})
        return text

    def _add_summary_card(self, content: str, title: str = "complete") -> None:
        """Mount a green summary card — used for task_complete and finish."""
        pane = self.query_one("#conversation", ConversationPane)
        card = SummaryCard(content)
        card.border_title = title
        pane.mount(card)
        self._scrollback().append({"kind": "summary", "content": content, "title": title})

    def _add_context_divider(self, label: str) -> None:
        """Mark a context boundary in the scrollback instead of wiping it."""
        pane = self.query_one("#conversation", ConversationPane)
        divider = Static(f"──────── {label} ────────", markup=False)
        divider.add_class("context-divider")
        pane.mount(divider)
        self._scrollback().append({"kind": "divider", "label": label})

    def _tool_desc(self, tool_name: str, tool_input: dict) -> tuple[str, str]:
        """Return (preview, full) descriptions for a tool invocation.

        The preview is the existing truncated one-liner; the full string is the
        untruncated invocation used to back the expand affordance in ToolBlock.
        """
        fmt = self.ryu.tool_executor.format_tool_call
        preview = fmt(tool_name, tool_input)
        full = fmt(tool_name, tool_input, full=True)
        return preview, full

    def _add_tool(
        self,
        tool_name: str,
        output: str | None = None,
        full_command: str | None = None,
    ) -> ToolBlock:
        pane = self.query_one("#conversation", ConversationPane)
        block = ToolBlock(tool_name, output, full_command=full_command)
        pane.mount(block)
        rec = {
            "kind": "tool",
            "tool_name": tool_name,
            "output": output,
            "full_command": full_command,
        }
        self._scrollback().append(rec)
        # Stash the record on the block so live output updates land in it too.
        block._record = rec
        return block

    def _update_tool(self, block: ToolBlock, output: str) -> None:
        block.update_output(output)
        rec = getattr(block, "_record", None)
        if rec is not None:
            rec["output"] = output

    # ── scrollback persistence ──────────────────────────────────────────
    # Render records are plain JSON-able dicts, so the visible conversation
    # survives process restarts: saved per session to .ryu/scrollback/ on a
    # timer and at quit, restored (bounded) for the main session at startup.
    _SCROLLBACK_MAX_RECORDS = 400

    def _scrollback_dir(self) -> Path | None:
        try:
            d = self.ryu.config.data_root / "scrollback"
            d.mkdir(parents=True, exist_ok=True)
            return d
        except Exception:
            return None

    def _persist_scrollback(self) -> None:
        """Archive the active conversation (best-effort, never disturbs the UI).

        Writes through :class:`ConversationStore`, so the periodic autosave and
        an explicit `/conversations save` update the *same* archive entry rather
        than accumulating duplicates.
        """
        if self.ryu is None:
            return
        try:
            self.ryu.save_conversation()
        except Exception:
            pass

    def _import_legacy_scrollback(self) -> None:
        """One-shot migration of pre-archive scrollback into the store.

        Deferred behind a refresh so it never sits on the startup critical
        path — the old blob could be hundreds of KB.
        """
        if self.ryu is None:
            return
        try:
            legacy = self.ryu.config.data_root / "scrollback"
            if not (legacy / "session_0.json").exists():
                return
            conv_id = self.ryu.conversations.import_legacy_scrollback(legacy)
            if conv_id:
                self.notify(
                    f"Previous history archived as conversation {conv_id} "
                    "— alt+c to browse.",
                    timeout=6.0,
                )
        except Exception:
            pass

    # ── conversation archive: restore ───────────────────────────────────
    def _restore_conversation(self, conv_id: str) -> None:
        """Load an archived conversation into the active session and repaint."""
        if self._processing:
            self.notify("Busy — wait for the current turn to finish.", timeout=2.5)
            return
        ok, msg = self.ryu.restore_conversation(conv_id)
        if not ok:
            self.notify(msg, severity="error", timeout=3.0)
            return
        self._show_view("conversation")
        self._rebuild_conversation()
        self._update_status()
        self.notify(msg, timeout=3.0)
        self.query_one("#user-input", ChatInput).focus()

    # ── session switching ───────────────────────────────────────────────
    def _rebuild_conversation(self) -> None:
        """Tear down the conversation pane and replay the active session's records."""
        pane = self.query_one("#conversation", ConversationPane)
        # Remove every existing conversation child (messages, tools, dividers,
        # startup config card, etc.) and replay from the active session.
        for child in list(pane.children):
            child.remove()
        for rec in self._scrollback():
            kind = rec.get("kind")
            if kind == "message":
                block = MessageBlock(rec["content"], rec["role"])
                block.add_class(rec["role"])
                block.border_title = "user" if rec["role"] == "user" else "assistant"
                pane.mount(block)
            elif kind == "summary":
                card = SummaryCard(rec["content"])
                card.border_title = rec.get("title", "complete")
                pane.mount(card)
            elif kind == "divider":
                divider = Static(f"──────── {rec['label']} ────────", markup=False)
                divider.add_class("context-divider")
                pane.mount(divider)
            elif kind == "tool":
                block = ToolBlock(
                    rec["tool_name"], rec.get("output"), full_command=rec.get("full_command")
                )
                block._record = rec
                pane.mount(block)

    def _switch_session(self, session_id: str) -> None:
        """Make ``session_id`` the active session and swap the conversation view.

        The current session's scrollback is already kept up to date as records
        are appended, so switching is just: flip the active pointer, rebuild the
        pane from the new session's records, and refocus input.
        """
        if session_id == self.ryu.sessions.active_id:
            self._show_view("conversation")
            return
        if self._processing:
            # The running worker mutates the active session's messages; switching
            # mid-run would misroute its output. Block until it settles.
            self.notify("Session is busy — wait for the current turn to finish.", timeout=2.5)
            return
        if not self.ryu.sessions.switch(session_id):
            self.notify(f"No such session '{session_id}'", timeout=2.0)
            return
        self._show_view("conversation")
        self._rebuild_conversation()
        sess = self.ryu.sessions.active
        if not self._scrollback():
            # Fresh session — give it a hello banner so the pane isn't blank.
            self._add_message(
                f"[session '{sess.name}' — fresh context. Type to begin.]", "assistant"
            )
        self._update_status()
        self._refresh_panels()
        self.query_one("#user-input", ChatInput).focus()

    def _spawn_session(self, name: str | None = None) -> None:
        """Create a new interactive session and switch focus to it."""
        if self._processing:
            self.notify("Session is busy — wait for the current turn to finish.", timeout=2.5)
            return
        sess = self.ryu.new_session(name=name)
        self._switch_session(sess.id)
        self.notify(f"New session '{sess.name}' (id {sess.id})", timeout=2.0)

    def _do_restart(self) -> None:
        """Re-exec the current process to pick up newly installed code."""
        self.exit()
        os.execv(sys.executable, [sys.executable] + sys.argv)

    def _set_processing(self, active: bool) -> None:
        self._processing = active
        self._update_status()
        input_widget = self.query_one("#user-input", ChatInput)
        if active:
            # Keep input WRITABLE — user can send steering messages mid-run.
            # Visual cue: amber border via .processing class.
            input_widget.add_class("processing")
            input_widget.read_only = False
            input_widget.focus()
        else:
            input_widget.remove_class("processing")
            input_widget.read_only = False
            input_widget.focus()

    @on(ChatInput.Submitted)
    async def handle_submit(self, event: ChatInput.Submitted) -> None:
        text = event.value.strip()
        input_widget = self.query_one("#user-input", ChatInput)

        # ── Case 1: waiting for explicit get_user_input tool response ──
        if self._waiting_for_input:
            self._input_response = text
            input_widget.text = ""
            if self._input_event:
                self._input_event.set()
            return

        if not text:
            return

        input_widget.text = ""

        # ── Case 2: agent is running → queue as steering message ──
        if self._processing:
            self._steering_queue.append(text)
            # Show it in conversation so the user knows it was received
            self._add_message(f"[steering] {text}", "user")
            return

        # ── Case 3: normal idle submission ──
        if text.startswith("/"):
            # /session is front-end owned: switching focus + swapping the
            # conversation scrollback must happen on the UI thread, not in the
            # headless core handler.
            from ryu_ai import commands as _cmdreg
            _res = _cmdreg.resolve(text)
            if _res.ok and _res.command.name == "session":
                self._add_message(text, "user")
                self._handle_session_command("/session " + _res.arg)
                return
            # /conversations is front-end owned for the same reason: restoring
            # swaps the visible transcript, which must happen on the UI thread.
            if _res.ok and _res.command.name == "conversations":
                self._add_message(text, "user")
                self._handle_conversation_command(_res.arg)
                return
            self._add_message(text, "user")
            self._process_slash_command(text)
            return

        self._add_message(text, "user")
        self._update_status()

        self._process_message(text)

    @work(exclusive=True)
    async def _process_slash_command(self, text: str) -> None:
        """Process a slash command asynchronously to keep TUI responsive."""
        self._set_processing(True)
        try:
            # Thread-safe progress callback for long-running commands like /free-refresh
            # call_from_thread ensures UI updates happen on the main thread
            def _progress(msg: str) -> None:
                self.app.call_from_thread(self._add_message, f"[progress] {msg}", "assistant")
                self.app.call_from_thread(self._update_status)
            
            result = await asyncio.to_thread(
                self.ryu.handle_slash_command, text, progress_callback=_progress
            )
            if result is not None:
                if result == "__RELOAD__":
                    self._add_summary_card("Reinstalled ryu — restarting...", title="reload")
                    self._update_status()
                    self.set_timer(0.4, self._do_restart)
                    return
                self._add_message(result, "assistant")
                self._update_status()
        except Exception as e:
            self._add_message(f"Command error: {str(e)}", "assistant")
        finally:
            self._set_processing(False)

    def _handle_conversation_command(self, arg: str) -> None:
        """Front-end `/conversations` handler.

        Bare `/conversations` opens the interactive picker (better than a wall
        of text when you just want to get back somewhere). `restore` drives the
        UI swap directly; everything else delegates to core and echoes.
        """
        parts = arg.split(None, 1)
        sub = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if not sub:
            self.action_open_conversations()
            return
        if sub.isdigit():
            sub, rest = "restore", sub
        if sub in ("restore", "load", "open", "go"):
            if not rest:
                self.action_open_conversations()
                return
            self._restore_conversation(rest)
            return
        self._add_message(self.ryu._cmd_conversation(arg), "assistant")

    def _handle_session_command(self, text: str) -> None:
        """Front-end `/session` handler: list / new / switch / close / rename.

        For mutating ops that change focus (new/switch) we drive the UI swap
        directly. List/close/rename delegate to core and echo the result.
        """
        parts = text.split(None, 2)
        sub = parts[1].lower() if len(parts) > 1 else "list"
        rest = parts[2].strip() if len(parts) > 2 else ""
        mgr = self.ryu.sessions
        if sub in ("list", "ls", ""):
            self._add_message(self.ryu._cmd_session("list"), "assistant")
            return
        if sub in ("new", "spawn"):
            self._spawn_session(name=rest or None)
            return
        if sub in ("switch", "go", "sw"):
            if not mgr.exists(rest):
                self._add_message(f"No such session '{rest}'.", "assistant")
                return
            self._switch_session(rest)
            return
        if sub in ("close", "rm", "kill"):
            target = rest or mgr.active_id
            switch_away = target == mgr.active_id
            ok, msg = mgr.close(target)
            self._add_message(msg, "assistant")
            if ok and switch_away:
                # We closed the active session; rebuild for the new active one.
                self._rebuild_conversation()
                self._update_status()
            self._refresh_panels()
            return
        if sub in ("rename", "mv"):
            self._add_message(self.ryu._cmd_session(f"rename {rest}"), "assistant")
            self._refresh_panels()
            return
        from ryu_ai import commands as _cmdreg
        self._add_message(_cmdreg.help_text("session"), "assistant")

    def action_open_conversations(self) -> None:
        """Alt+C / F2 — browse saved conversations and restore one."""
        if self.ryu is None:
            return
        # Capture the live conversation first so it appears in the picker and
        # cannot be lost by restoring over it.
        self._persist_scrollback()

        def _picked(conv_id: str | None) -> None:
            if conv_id:
                self._restore_conversation(conv_id)

        self.push_screen(
            ConversationPickerScreen(
                self.ryu.conversations,
                active_id=self.ryu._active_conversation_id,
            ),
            _picked,
        )

    def action_new_session(self) -> None:
        """Ctrl+N — spawn a fresh interactive session and focus it."""
        self._spawn_session()

    def action_next_session(self) -> None:
        """Ctrl+Tab — cycle focus to the next interactive session."""
        order = [s["id"] for s in self.ryu.sessions.snapshot(self.ryu.api.count_tokens_estimate)]
        if len(order) < 2:
            return
        cur = self.ryu.sessions.active_id
        try:
            nxt = order[(order.index(cur) + 1) % len(order)]
        except ValueError:
            nxt = order[0]
        self._switch_session(nxt)

    def _discard_stream(self) -> None:
        """Tear down a streaming block after an error, without recording it."""
        block = getattr(self, "_stream_block", None)
        if block is not None and block.is_mounted:
            block.remove()
        self._stream_block = None
        self._stream_text = ""
        self._last_stream_had_text = False

    async def _send_streaming(self, augmented_system: Any) -> dict[str, Any]:
        """Send one request, rendering assistant text as it arrives.

        Falls back transparently to a plain blocking send on backends whose
        ``supports_streaming()`` is False, so behaviour is unchanged there
        (the base ``stream_message`` would still work, but skipping the
        placeholder block avoids a pointless mount/unmount).
        """
        api = self.ryu.api
        self._last_stream_had_text = False
        # Volatile per-turn status rides at the END of the message list, not in
        # the system prompt, so it cannot invalidate the cached prefix. Both
        # TUI send paths funnel through here, so this one call covers them.
        msgs = self.ryu.messages_with_status()

        if not getattr(api, "supports_streaming", lambda: False)():
            return await asyncio.to_thread(
                api.send_message, msgs, augmented_system
            )

        self._begin_stream()

        # on_token fires on the worker thread; hop back to the UI thread.
        def on_token(chunk: str) -> None:
            self.app.call_from_thread(self._append_stream, chunk)

        try:
            resp = await asyncio.to_thread(
                api.stream_message, msgs, augmented_system, None, on_token
            )
        except Exception:
            self._discard_stream()
            raise

        self._last_stream_had_text = bool(getattr(self, "_stream_text", ""))
        self._end_stream()
        return resp

    @work(exclusive=True)
    async def _process_message(self, text: str) -> None:
        self._set_processing(True)
        try:
            self.ryu.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})

            self.ryu.messages, freed = self.ryu.context_mgr.auto_evict(self.ryu.messages)
            if freed:
                self._add_message(f"[context] Auto-evicted turns, freed ~{freed:,} tokens", "assistant")
                self._update_status()
            # Enforce tool_use ⇔ tool_result pairing before every API send.
            # Mirrors core.py's send_user_message guard: orphaned tool_use
            # blocks left by an interrupted loop (e.g. finish, exception,
            # rollback) would otherwise cause a 400 from the Anthropic API.
            self.ryu.messages = self.ryu.context_mgr._sanitize_tool_pairs(self.ryu.messages)

            try:
                # Cache-aware system blocks: stable prefix + volatile tail with
                # a cache_control breakpoint between them (same as headless
                # core). A flat string here would bust the prompt cache on
                # every TUI turn.
                augmented_system = self.ryu._build_system_blocks()
                _t0 = time.monotonic()
                resp = await self._send_streaming(augmented_system)
                self.ryu._trace_api(resp, time.monotonic() - _t0)
                self.ryu._record_cost(resp)
            except Exception as e:
                self._discard_stream()
                self._add_message(f"API error: {str(e)}", "assistant")
                self._set_processing(False)
                return

            # Text already rendered incrementally by the stream; suppress the
            # duplicate render in _handle_response for this first response.
            await self._handle_response(resp, streamed=self._last_stream_had_text)
        except Exception as e:
            self._add_message(f"Internal error: {str(e)}", "assistant")
        finally:
            self._set_processing(False)

    async def _handle_response(self, resp: dict[str, Any], streamed: bool = False) -> None:
        # `streamed` applies to THIS response only: its text was already
        # rendered token-by-token, so re-rendering here would duplicate it.
        # Subsequent responses in the tool loop are fetched by the blocking
        # path below and must render normally, hence the reset at the end
        # of each iteration.
        suppress_text = streamed
        while True:
            assistant_content = resp.get("content", [])
            self.ryu.messages.append({"role": "assistant", "content": assistant_content})

            tool_uses = []
            for block in assistant_content:
                btype = block.get("type")
                if btype == "text":
                    text_block = block.get("text", "")
                    if text_block and not suppress_text:
                        self._add_message(text_block, "assistant")
                elif btype == "tool_use":
                    tool_uses.append(block)
            suppress_text = False

            self._update_status()

            stop_reason = resp.get("stop_reason")
            if not tool_uses:
                break
            if stop_reason in ("end_turn", "stop_sequence"):
                self.ryu.messages[-1] = {"role": "assistant", "content": [b for b in assistant_content if b.get("type") != "tool_use"]}
                if not self.ryu.messages[-1]["content"]:
                    self.ryu.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
                break

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
            finish_triggered = False
            finish_payload = ""

            for tool_use in tool_uses:
                tool_id = tool_use.get("id")
                tool_name = tool_use.get("name")
                tool_input = tool_use.get("input", {}) or {}

                if tool_name == "clear_context":
                    tool_desc, tool_full = self._tool_desc(tool_name, tool_input)
                    self._add_tool(tool_desc, "Context cleared", full_command=tool_full)
                    self.ryu.tool_executor.exec_tool(tool_use)
                    context_cleared = True
                    break

                if tool_name == "compact":
                    tool_desc, tool_full = self._tool_desc(tool_name, tool_input)
                    tb = self._add_tool(tool_desc, full_command=tool_full)
                    result = await asyncio.to_thread(self.ryu.tool_executor.exec_tool, tool_use)
                    sig = interpret_tool_result(result)
                    if sig.action is ToolAction.COMPACT:
                        compaction_summary = sig.payload
                        self._update_tool(tb, "Compacting context...")
                        compaction_triggered = True
                    else:
                        self._update_tool(tb, result)
                        tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result})
                    break

                if tool_name == "get_user_input":
                    tool_desc, tool_full = self._tool_desc(tool_name, tool_input)
                    tb = self._add_tool(tool_desc, full_command=tool_full)
                    prompt = tool_input.get("prompt", "Input required:")
                    self._update_tool(tb, f"Waiting for input: {prompt}")
                    user_response = await self._get_user_input_async(prompt)
                    self._update_tool(tb, f"User: {user_response[:100]}")
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": user_response})
                    continue

                tool_desc, tool_full = self._tool_desc(tool_name, tool_input)
                tb = self._add_tool(tool_desc, full_command=tool_full)

                result = await asyncio.to_thread(self.ryu.tool_executor.exec_tool, tool_use)
                sig = interpret_tool_result(result)

                if sig.action is ToolAction.CLEAR_CONTEXT:
                    self._update_tool(tb, "Context cleared")
                    context_cleared = True
                    break

                if sig.action is ToolAction.FOCUS_TASK:
                    self.ryu.messages = []
                    self.ryu.messages.append({"role": "user", "content": [{"type": "text", "text": sig.payload}]})
                    self._update_tool(tb, "Context cleared and focused on task")
                    # Scrollback preserved — mark the boundary instead of wiping
                    self._add_context_divider("context reset · focused on task")
                    self._update_status()
                    self._process_message("Focused on task. Begin work.")
                    return

                if sig.action is ToolAction.FINISH:
                    self._update_tool(tb, "Finished ✓")
                    finish_triggered = True
                    finish_payload = sig.payload
                    # Add result for the finish tool_use so the message list
                    # stays protocol-valid (tool_use must have a tool_result).
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": sig.payload})
                    break

                if sig.action is ToolAction.TASK_DONE:
                    self._update_tool(tb, "Task complete ✓")
                    self._add_summary_card(sig.payload, title="task complete")
                    self._update_status()
                    # Deliver result back to the model so it knows completion succeeded
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": sig.payload})
                    continue

                if sig.action is ToolAction.COMPACT:
                    compaction_summary = sig.payload
                    self._update_tool(tb, "Compacting context...")
                    compaction_triggered = True
                    break

                self._update_tool(tb, result)

                tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": result if result else f"{tool_name} completed successfully."})

            if context_cleared:
                # clear_context wipes the MODEL'S context — the on-screen
                # scrollback is the user's history and is preserved.
                self._add_context_divider("context cleared")
                self._update_status()
                break

            if compaction_triggered:
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                path = self.ryu.config.get_context_dir() / f"compaction_{ts}.txt"
                path.write_text(compaction_summary)

                self.ryu.messages = []
                self.ryu.messages.append({"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{compaction_summary}"}]})
                self.ryu.messages.append({"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]})

                self._add_message("Context compacted and reset.", "assistant")
                self._update_status()

                # Continue in the TUI async loop
                self._process_message("Compaction complete. Continue.")
                return

            if finish_triggered:
                # Flush the tool_result(s) accumulated so far (including the
                # finish result added above) so the message list stays
                # protocol-valid, then stop — context is preserved.
                result_ids = {r["tool_use_id"] for r in tool_results}
                for tu in tool_uses:
                    if tu["id"] not in result_ids:
                        tool_results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "(skipped: finish triggered)"})
                if tool_results:
                    self.ryu.messages.append({"role": "user", "content": tool_results})
                self._add_summary_card(finish_payload, title="finish")
                self._update_status()
                return

            result_ids = {r["tool_use_id"] for r in tool_results}
            for tu in tool_uses:
                if tu["id"] not in result_ids:
                    tool_results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "Skipped."})

            # ── Drain steering queue ──
            # Steering messages are appended as a plain `text` block inside
            # the SAME user turn as the tool_results.  This avoids both:
            #   (a) the ValidationException caused by fake tool_result blocks
            #       with no matching toolUse ("steering" id has no prior use),
            #   (b) consecutive user turns, which violate role-alternation.
            # Plain text blocks alongside toolResult blocks are legal in both
            # the Bedrock Converse and Anthropic APIs.
            if self._steering_queue:
                steered = []
                while self._steering_queue:
                    steered.append(self._steering_queue.popleft())
                steering_note = "[USER STEERING — injected mid-run]\n" + "\n".join(
                    f"  • {m}" for m in steered
                )
                tool_results.append({"type": "text", "text": steering_note})

            if tool_results:
                self.ryu.messages.append({"role": "user", "content": tool_results})

            self.ryu.messages, freed = self.ryu.context_mgr.auto_evict(self.ryu.messages)
            if freed:
                self._add_message(f"[context] Auto-evicted turns, freed ~{freed:,} tokens", "assistant")
                self._update_status()

            try:
                augmented_system = self.ryu._build_system_blocks()
                _t0 = time.monotonic()
                # Stream the continuation too — during an agentic run this is
                # where most assistant text appears.
                resp = await self._send_streaming(augmented_system)
                self.ryu._trace_api(resp, time.monotonic() - _t0)
                self.ryu._record_cost(resp)
                suppress_text = self._last_stream_had_text
            except Exception as e:
                self._discard_stream()
                self._add_message(f"API error: {str(e)}", "assistant")
                return

    async def _get_user_input_async(self, prompt: str) -> str:
        self._add_message(f"[Input requested] {prompt}", "assistant")

        input_widget = self.query_one("#user-input", ChatInput)
        # Distinct visual cue: blue border while awaiting explicit tool input
        input_widget.remove_class("processing")
        input_widget.add_class("awaiting-input")
        input_widget.focus()

        self._waiting_for_input = True
        self._update_status()
        self._input_event = asyncio.Event()
        self._input_response = ""

        await self._input_event.wait()

        self._waiting_for_input = False
        self._input_event = None
        self._update_status()

        # Restore processing style now that explicit input is done
        input_widget.remove_class("awaiting-input")
        if self._processing:
            input_widget.add_class("processing")

        return self._input_response if self._input_response else "(empty response)"

    def _permission_approver(self, request) -> str:
        """Blocking approver bridging the tool worker thread to a modal.

        Called on the exec_tool worker thread (never the UI thread — yolo
        mode short-circuits before this, and the UI thread never runs
        exec_tool directly). Pushes a ConfirmScreen via call_from_thread
        and parks the worker on a threading.Event until answered.
        Escape/cancel maps to deny (fail closed).
        """
        import threading as _threading

        done = _threading.Event()
        answer: list[str] = ["deny"]

        def _show() -> None:
            def _answered(choice: str | None) -> None:
                mapping = {"allow": "allow", "session": "allow_session"}
                answer[0] = mapping.get(choice or "", "deny")
                done.set()

            try:
                self.push_screen(
                    ConfirmScreen(
                        f"Permission: {request.tool} ({request.capability})",
                        request.summary,
                        [
                            ("allow", "Allow once"),
                            ("session", f"Allow '{request.session_grant}' this session"),
                            ("deny", "Deny"),
                        ],
                    ),
                    _answered,
                )
            except Exception:
                done.set()  # UI unavailable → deny

        try:
            self.call_from_thread(_show)
        except Exception:
            return "deny"
        done.wait()
        return answer[0]

def main() -> None:
    import argparse

    from ryu_ai import Ryu as RyuCLI
    
    parser = argparse.ArgumentParser(description="Ryu AI agent")
    parser.add_argument("-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER,
                        help="Execute a command non-interactively and exit")
    parser.add_argument("--permission-mode", dest="permission_mode",
                        choices=["yolo", "gated", "plan"], default=None,
                        help="Tool permission mode (default: yolo — fully permissive)")
    parser.add_argument("--yolo", action="store_const", const="yolo",
                        dest="permission_mode",
                        help="Full permissive mode: no approval prompts (default)")
    parser.add_argument("--gated", action="store_const", const="gated",
                        dest="permission_mode",
                        help="Prompt for approval on write/exec/spawn tools")
    parser.add_argument("--plan", action="store_const", const="plan",
                        dest="permission_mode",
                        help="Read-only planning mode: deny mutations")
    parser.add_argument("--sandbox", dest="sandbox_mode",
                        choices=["off", "jail", "docker"], default=None,
                        help="Execution sandbox mode (default: off)")
    args = parser.parse_args()

    def _apply_modes(r) -> None:
        if args.permission_mode:
            r.config.permission_mode = args.permission_mode
            r.tool_executor.permissions.mode = args.permission_mode
        if args.sandbox_mode:
            from ryu_ai.sandbox import SandboxPolicy
            r.config.sandbox_mode = args.sandbox_mode
            r.tool_executor.sandbox = SandboxPolicy.from_config(r.config)

    if args.exec_cmd:
        prompt = " ".join(args.exec_cmd)
        r = RyuCLI(allow_user_input=False)
        _apply_modes(r)
        r.send_user_message(prompt)
    else:
        app = RyuTUI()
        if app.ryu is not None:
            _apply_modes(app.ryu)
        app.run()


if __name__ == "__main__":
    main()
