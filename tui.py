from __future__ import annotations

import asyncio
import collections
import contextvars
import json as _json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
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
from ryu_ai.agents import format_transcript
from ryu_ai.core import (
    _MAX_PAUSE_TURN_RESUMES,
    WATCH_INTERVAL_S,
    ToolAction,
    interpret_tool_result,
)
from ryu_ai.fleet_stats import IDLE as _FLEET_IDLE
from ryu_ai.fleet_stats import phase_for_tool
from ryu_ai.fleet_stats import render as render_fleet_stats
from ryu_ai.projects import InstanceRegistry, discover, fetch_transcript, send_prompt

_SETTINGS_PATH = Path.home() / ".ryu" / "tui_settings.json"

_FONT_SIZE_PRESETS: dict[str, dict] = {
    "xs": {"label": "XS  (compact)", "padding": 0, "msg_padding": "0 0", "input_min": 2, "input_max": 6},
    "s": {"label": "S   (small)", "padding": 0, "msg_padding": "0 1", "input_min": 2, "input_max": 8},
    "m": {"label": "M   (normal)", "padding": 1, "msg_padding": "0 1", "input_min": 3, "input_max": 10},
    "l": {"label": "L   (spacious)", "padding": 1, "msg_padding": "1 1", "input_min": 4, "input_max": 12},
    "xl": {"label": "XL  (very large)", "padding": 2, "msg_padding": "1 2", "input_min": 5, "input_max": 14},
}
_FONT_SIZE_ORDER = ["xs", "s", "m", "l", "xl"]

from ryu_ai import toolsets as _toolsets  # noqa: E402

_MODEL_CHOICES: list[tuple[str, str]] = [
    ("opus", "Opus — deepest reasoning (TUI default)"),
    ("fable", "Fable — Mythos-class, 1M context"),
    ("sonnet", "Sonnet — faster, cheaper"),
    ("haiku", "Haiku — cheapest, quick edits"),
    ("", "Inherit from config.yml"),
]

_TOOLSET_CHOICES: list[str] = [
    "",
    "readonly",
    "base",
    "min",
    "kit",
    "coding",
    "standard",
    "orchestrator",
    "meta",
    "complete",
    "max",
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
  alt+p       projects pane — every project you can reach
  alt+o       open another project folder in the orchestrator
  alt+t       give the selected project a task (no switch)

projects
  /open <name|path>   open a project here, stay on the current one
  /goto <name|path>   switch to it — open or CREATE it if ryu does not know it
  /start <name> [goal]  /goto, write the goal as a task, run it, keep tabs on it
  /close [name]        close a project (default: this one), back to the orchestrator
  /orchestrate [msg]   switch to the orchestrator (~/.ryu/orchestration, its own
                       tasks, agents and memory) and send it msg, if given
  unknown names are created under the workspace dir (config workspace_dir,
  else $RYU_WORKSPACE, else ~/projects); a path needs its parent to exist.
  ryu starts on the orchestrator and runs once; every project opens inside it.
    ▸ / ·  open here — enter SWITCHES to it (conversation, config, tasks and
           .ryu all move with the switch)
    ○      known but not open — enter opens it here
  alt+t writes a task into the selected project without switching to it.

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


def _wrap_width_for(area: TextArea, width: int) -> int:
    """The width Textual itself wraps at, for a widget of content width *width*.

    Mirrors ``TextArea.wrap_width`` exactly: content width minus the gutter and
    the single cell TextArea reserves for the cursor. Deriving it any other way
    is what made every block over-report its height -- wrapping 4 cells
    narrower than it renders turns each full line into two, so a 6-line message
    claimed 12 rows and left 8 blank rows of scroll inside its own border.
    """
    try:
        gutter = area.gutter_width
    except Exception:
        gutter = 0
    return max(1, width - gutter - 1)


def _force_wrap(area: TextArea, width: int) -> None:
    """Re-wrap the document at the width the widget will actually render at."""
    if width and width > 1:
        try:
            area.wrapped_document.wrap(_wrap_width_for(area, width))
        except Exception:
            pass


def _wrapped_height(area: TextArea, width: int) -> int:
    """Wrapped line count for a height:auto TextArea, cached per document shape.

    ``WrappedDocument.wrap`` rebuilds every line's offsets from scratch and
    ``height`` then sums them, so an uncached call is O(document text). Textual
    asks every visible block for its height on every relayout -- a focus
    change, a pane toggle, a scroll -- so without this cache one keystroke
    re-wraps the whole conversation.

    The key is the width plus every line's length: that is exactly what the
    wrap result depends on. A finished block never changes; a streaming block
    always does, so it re-measures correctly.
    """
    lines = area.document.lines
    key = (width, tuple(map(len, lines)))
    if getattr(area, "_wrap_cache_key", None) == key:
        return area._wrap_cache_height
    _force_wrap(area, width)
    height = area.wrapped_document.height
    if height <= 0:
        # The document has never been laid out: estimate rather than report 0,
        # which would collapse the block and clip its text on the first pass.
        usable = _wrap_width_for(area, width) if width > 1 else 0
        height = (
            sum(max(1, -(-len(line) // usable)) for line in lines) if usable else len(lines)
        )
    area._wrap_cache_key = key
    area._wrap_cache_height = max(1, height)
    return area._wrap_cache_height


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
            selected = self.text
        if selected:
            _copy_to_system_clipboard(selected)
            self.app.copy_to_clipboard(selected)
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
        self.add_class(role)

    def get_content_height(self, container, viewport, width: int) -> int:
        """Return wrapped line count so height:auto expands correctly."""
        return _wrapped_height(self, width)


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

    _PREVIEW_WIDTH = 80

    def __init__(
        self,
        tool_name: str,
        output: str | None = None,
        full_command: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.full_command = full_command or tool_name
        self.output = output
        self._cmd_collapsible: Collapsible | None = None
        self._out_collapsible: Collapsible | None = None
        self._out_widget: ToolOutput | None = None
        super().__init__()
        self.border_title = Content(tool_name.split("(")[0])

    def _command_text(self) -> str:
        """Full command/invocation string (everything after the bare name)."""
        return self.full_command

    def _command_preview(self) -> Content:
        cmd = self._command_text()
        if len(cmd) <= self._PREVIEW_WIDTH:
            return Content(cmd)
        return Content(cmd[: self._PREVIEW_WIDTH] + " …▼")

    def _command_is_truncated(self) -> bool:
        return len(self._command_text()) > self._PREVIEW_WIDTH

    def _get_summary(self) -> Content:
        if self.output is None:
            return Content("running...")
        if not self.output:
            return Content("completed (no output)")
        lines = self.output.split("\n")
        first_line = lines[0][: self._PREVIEW_WIDTH]
        if len(lines[0]) > self._PREVIEW_WIDTH or len(lines) > 1:
            first_line += " …▼"
        return Content(first_line)

    def compose(self) -> ComposeResult:
        if self._command_is_truncated():
            self._cmd_collapsible = Collapsible(
                ToolOutput(self._command_text()),
                title=self._command_preview(),
                collapsed=True,
                classes="cmd-collapsible",
            )
            yield self._cmd_collapsible

        content = self.output or "..."
        self._out_widget = ToolOutput(content)
        self._out_collapsible = Collapsible(
            self._out_widget,
            title=self._get_summary(),
            collapsed=True,
        )
        yield self._out_collapsible

    def update_output(self, output: str) -> None:
        # Set the field first and unconditionally: a block whose mount is still
        # pending composes from ``self.output`` later, so this is what keeps a
        # fast (or prefetched) result from rendering as "running..." forever.
        self.output = output
        try:
            if self._out_collapsible is not None:
                self._out_collapsible.title = self._get_summary()
            # Hold the widget directly: the Collapsible composes its children
            # only once *it* is mounted, so a query_one(ToolOutput) here can
            # still raise NoMatches for a block mounted but not yet composed.
            if self._out_widget is not None:
                self._out_widget.update(output)
        except Exception:
            pass


class ConversationPane(ScrollableContainer):
    #: Rows from the top at which scrolling up pulls in older records.
    BACKFILL_MARGIN = 8

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if new_value < old_value and new_value <= self.BACKFILL_MARGIN:
            backfill = getattr(self.app, "_backfill_on_scroll", None)
            if backfill is not None:
                backfill()

    def on_mouse_scroll_up(self, event) -> None:
        if self.scroll_y <= self.BACKFILL_MARGIN:
            backfill = getattr(self.app, "_backfill_on_scroll", None)
            if backfill is not None:
                backfill()


class SummaryCard(_CopyableMixin):
    """Selectable summary card — shown after task_complete / finish.

    Shares the same get_content_height / on_resize fix as MessageBlock.
    """

    def __init__(self, content: str) -> None:
        super().__init__(content, read_only=True, show_line_numbers=False, soft_wrap=True, language=None)

    def get_content_height(self, container, viewport, width: int) -> int:
        return _wrapped_height(self, width)


class NavTree(DirectoryTree):
    """File-tree explorer — selecting a file opens it in the editor."""

    #: Last fingerprint seen by the poll, so an unchanged tree costs a stat
    #: sweep instead of a full reload-and-re-expand.
    _disk_fingerprint: tuple | None = None

    _IGNORE = {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }

    def filter_paths(self, paths):
        return [p for p in paths if p.name not in self._IGNORE and not p.name.endswith(".egg-info")]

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

    def disk_fingerprint(self) -> tuple:
        """Cheap change-token for what the tree is actually showing.

        Only directories the tree has expanded are rendered, so only their
        entries matter. A stat sweep over them is ~4ms, against ~48ms for a
        reload-and-re-expand pass -- and the poll that calls this runs every 4s
        while you are typing, so the unchanged case has to be nearly free.
        """
        try:
            dirs = {str(self.root.data.path)} | self._snapshot_expanded()
            out = []
            for path in sorted(dirs):
                try:
                    with os.scandir(path) as it:
                        out.append((path, tuple(sorted(e.name for e in it))))
                except OSError:
                    continue
            return tuple(out)
        except Exception:
            return ()

    @work(exclusive=True, group="navtree-reload")
    async def _restore_after_reload(self, expanded: set[str], cursor_path) -> None:
        await self.reload()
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
        self._rail_rows = 0

    def _label_text(self) -> str:
        if self._rail:
            rows = [self._glyph] if self._glyph else []
            rows += list(self._title.upper())
            rows = [r for r in rows if r]
            budget = self._rail_rows
            if budget and len(rows) > budget:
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
        self.tooltip = f"{self._title} — click to collapse / expand  (alt+r: whole column)"

    def on_click(self, event) -> None:  # type: ignore[override]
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


_EDITOR_LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".pyw": "python",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".jsonc": "json",
    ".ipynb": "json",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".ksh": "bash",
    ".rs": "rust",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "javascript",
    ".tsx": "javascript",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".less": "css",
    ".sql": "sql",
    ".go": "go",
    ".java": "java",
    ".xml": "xml",
    ".svg": "xml",
    ".xsd": "xml",
    ".plist": "xml",
    ".regex": "regex",
}

_EDITOR_NAME_MAP: dict[str, str] = {
    "Dockerfile": "bash",
    "Makefile": "bash",
    ".bashrc": "bash",
    ".bash_profile": "bash",
    ".zshrc": "bash",
    ".profile": "bash",
    ".gitignore": "bash",
    "CMakeLists.txt": "bash",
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
        self._choices = choices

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
            self.dismiss(btn_id[len("confirm-") :])

    def action_cancel(self) -> None:
        self.dismiss("cancel")


class OpenProjectScreen(ModalScreen):
    """Ask for a project directory to open in this terminal.

    Prefilled with the active project's *parent* rather than the project itself:
    "open another project" almost always means a sibling folder, and typing a
    path from scratch when the answer is one directory up is the common case.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, start: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._start = start

    def compose(self) -> ComposeResult:
        with Vertical(id="open-project-box"):
            yield Static("Open a project in this terminal", id="open-project-title", markup=False)
            yield Static(
                "A directory path, or a name ryu already knows. "
                "Switching later needs no new process.",
                id="open-project-hint",
                markup=False,
            )
            yield Input(placeholder="/path/to/project", id="open-project-input")
            with Horizontal(id="open-project-btns"):
                yield Button("Open", id="open-project-ok")
                yield Button("Cancel", id="open-project-cancel")

    def on_mount(self) -> None:
        field = self.query_one("#open-project-input", Input)
        try:
            parent = str(Path(self._start).expanduser().resolve().parent) if self._start else ""
        except (OSError, ValueError):
            parent = ""
        field.value = parent
        field.focus()
        # Put the cursor at the end so typing continues the prefilled path.
        try:
            field.cursor_position = len(field.value)
        except Exception:
            pass

    @on(Input.Submitted, "#open-project-input")
    def _submitted(self, event: Input.Submitted) -> None:
        self._finish()

    @on(Button.Pressed, "#open-project-ok")
    def _ok(self, event: Button.Pressed) -> None:
        self._finish()

    @on(Button.Pressed, "#open-project-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        self.dismiss(None)

    def _finish(self) -> None:
        value = (self.query_one("#open-project-input", Input).value or "").strip()
        if not value:
            return
        self.dismiss(value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class GiveTaskScreen(ModalScreen):
    """Ask for a task title to write into another project's task store."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, project_path: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._path = project_path

    def compose(self) -> ComposeResult:
        with Vertical(id="give-task-box"):
            yield Static(
                f"Give a task to {Path(self._path).name or self._path}",
                id="give-task-title",
                markup=False,
            )
            yield Static(self._path, id="give-task-hint", markup=False)
            yield Input(placeholder="what should it do?", id="give-task-input")
            with Horizontal(id="give-task-btns"):
                yield Button("Add task", id="give-task-ok")
                yield Button("Cancel", id="give-task-cancel")

    def on_mount(self) -> None:
        self.query_one("#give-task-input", Input).focus()

    @on(Input.Submitted, "#give-task-input")
    def _submitted(self, event: Input.Submitted) -> None:
        self._finish()

    @on(Button.Pressed, "#give-task-ok")
    def _ok(self, event: Button.Pressed) -> None:
        self._finish()

    @on(Button.Pressed, "#give-task-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        self.dismiss(None)

    def _finish(self) -> None:
        value = (self.query_one("#give-task-input", Input).value or "").strip()
        if not value:
            return
        self.dismiss((self._path, value))

    def action_cancel(self) -> None:
        self.dismiss(None)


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
        self._active_id: str | None = None
        self._last_query: str = ""
        self._prompt_mode: str = ""
        self._suppress_prompt_change = False

    def compose(self) -> ComposeResult:
        yield HorizontalScroll(id="editor-tabs")
        yield ContentSwitcher(id="editor-switcher")
        yield EditorPrompt(id="editor-prompt")
        yield Static("(no file open)", id="editor-status", markup=False)

    def on_mount(self) -> None:
        self.query_one("#editor-prompt", EditorPrompt).display = False

    def on_resize(self, event) -> None:  # type: ignore[override]
        self._sync_status()
        self._scroll_active_tab_into_view()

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
        doc = EditorDoc(eid, path, area.text, read_only=read_only, note=note)
        self.query_one("#editor-switcher", ContentSwitcher).add_content(area)
        self._docs.append(doc)
        self._set_active(eid)
        self._rebuild_tabs()
        self._sync_status()
        self.app._show_view("editor")

        def _settle() -> None:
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
            return EditorArea(text, **kwargs)  # type: ignore[arg-type]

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
        sel = area.selection
        row, col = min(sel.start, sel.end)
        for step in range(n + 1):
            if direction > 0:
                r = (row + step) % n
                begin = col + 1 if step == 0 else 0
                idx = lines[r].lower().find(needle, min(begin, len(lines[r])))
            else:
                r = (row - step) % n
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
        row, col = area.cursor_location if area else (0, 0)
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
        width = status.size.width or 80
        hints = "^S save · ^W close · ^F find · ^G line · ^Z undo · esc chat"
        full = "  │  ".join(bits) + "   —   " + hints
        if len(full) > width:
            full = "  │  ".join(bits)
        while len(full) > width and len(bits) > 1:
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
        root = Path.cwd()
        try:
            # Follow the active session's project when one is rooted elsewhere;
            # fall back to the process cwd during construction, before Ryu
            # exists. A later session switch re-points this via
            # ``_repoint_file_tree``.
            root = self.app._project_root()
        except Exception:
            pass
        yield NavTree(root, id="nav-tree")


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
        self._open_task_id: str | None = None
        self._rendered_width: int = 0

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-render rows when the pane is resized."""
        self.relayout_content()

    def relayout_content(self) -> None:
        """Force a width-aware rebuild of the list rows."""
        self._signature = None
        self.refresh_tasks()

    def compose(self) -> ComposeResult:
        yield PaneHeader("tasks", "task-panel", glyph="✓", classes="pane-header")
        yield SafeListView(id="task-list")

    def _task_root(self):
        """The project the *visible* session works in, or None for the process cwd.

        Tasks are written by the executor into the session's project
        (``.ryu/tasks/``), so the panel must read from the same place. Two
        corrections over ``ryu.project_root``:

        * it must follow the session the pane is SHOWING, not the turn that is
          pinned right now — otherwise a build running in project A redraws
          this pane with A's tasks while the user is looking at B;
        * it must never fall back to ``TaskManager(None)``, which silently reads
          the boot directory and shows a *third* project's tasks.
        """
        try:
            root = self.app._project_root()
            if root is not None:
                return root
        except Exception:
            pass
        try:
            return self.app.ryu.project_root
        except Exception:
            # Unmounted (a bare panel in a test, or a widget built before it is
            # installed): there is no app to ask, so the process cwd — the same
            # root ``TaskManager()`` would have used — is the only answer.
            return None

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

            root = self._task_root()
            tm = TaskManager(root)
            # The root belongs in the signature: two projects can present the
            # same ids, sizes and mtimes (or no tasks at all), and a switch
            # then left the previous project's rows on screen.
            fingerprint = (str(root), tm.tasks_fingerprint())
        except Exception:
            tm, fingerprint = None, ()
        avail = _pane_content_width(self)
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
        # The open task belongs to the project this panel was showing. After a
        # switch its id may mean something else here — or nothing — so a view
        # still displaying it would describe another project's work. Ids are
        # per project, so identity has to be re-established, not assumed.
        if self._open_task_id is not None and self._open_task_id not in self._tasks:
            self.close_detail()
        try:
            done = sum(1 for t in tasks if t.get("status") == "complete")
            self.query_one(PaneHeader).set_badge(f"{done}/{len(tasks)}" if tasks else "")
        except Exception:
            pass
        lv = self.query_one("#task-list", ListView)
        prev_index = lv.index
        rows = []
        for t in tasks:
            depth = t["id"].count("-")
            status = t.get("status", "pending")
            glyph = self._STATUS_GLYPHS.get(status, "○")
            prefix = f"{'  ' * depth}{glyph} {t['id']} "
            title = _ellipsize(t.get("title", ""), max(4, avail - len(prefix)))
            classes = f"row-{status}" + (" row-blocked" if t.get("blocked_by") else "")
            rows.append((t["id"], f"{prefix}{title}", classes))
        # Reuse mounted rows in place: clear()+append re-ran widget init and a
        # stylesheet pass per row on every change (~75 ms per project switch).
        existing = [i for i in lv.children if isinstance(i, ListItem) and getattr(i, "task_id", None)]
        if len(existing) != len(lv.children) or not rows:
            lv.clear()
            existing = []
        for item, (tid, text, classes) in zip(existing[: len(rows)], rows[: len(existing)], strict=True):
            item.task_id = tid
            wanted = set(classes.split())
            for cls in [c for c in item.classes if c.startswith("row-") and c != "row-active"]:
                if cls not in wanted:
                    item.remove_class(cls)
            item.add_class(*wanted)
            item.set_class(tid == self._open_task_id, "row-active")
            try:
                item.query_one(Label).update(text)
            except Exception:
                pass
        for item in existing[len(rows) :]:
            item.remove()
        for tid, text, classes in rows[len(existing) :]:
            item = ListItem(Label(text, markup=False), classes=classes)
            item.task_id = tid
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
                getattr(item, "task_id", None) is not None and item.task_id == self._open_task_id,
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

    def _project_root(self) -> str:
        """Root of the project the pane is showing, or '' when unknowable."""
        try:
            return str(self.app._project_root())
        except Exception:
            return ""

    def _mine(self, snapshot: list[dict]) -> list[dict]:
        """Subagents dispatched by the visible project.

        An agent with no recorded project (built directly by a test, or created
        before agents carried the field) is kept: dropping rows because the tag
        is missing would hide real work, which is the one failure this pane
        exists to prevent.
        """
        root = self._project_root()
        if not root:
            return list(snapshot)
        return [a for a in snapshot if not a.get("project") or a.get("project") == root]

    def refresh_agents(self, snapshot: list[dict], sessions: list[dict] | None = None) -> None:
        sessions = sessions or []
        # Subagents belong to the project that dispatched them, so the pane must
        # show the ones belonging to the project on screen. Listing every
        # project's workers here made "who is working for me" unanswerable, and
        # clicking a foreign row opened a transcript from another project.
        snapshot = self._mine(snapshot)
        self._last_snapshot = snapshot
        self._last_sessions = sessions
        avail = _pane_content_width(self)
        sig = (
            avail,
            tuple((s["id"], s["name"], s["active"], s["messages"]) for s in sessions),
            tuple((a["id"], a["status"], a["iterations"], a.get("leader", False)) for a in snapshot),
        )
        if sig == self._signature:
            return
        self._signature = sig
        try:
            running = sum(1 for a in snapshot if a.get("status") == "running")
            total = len(sessions) + len(snapshot)
            badge = f"{running}▸" if running else (str(total) if total else "")
            self.query_one(PaneHeader).set_badge(badge)
        except Exception:
            pass
        lv = self.query_one("#agent-list", ListView)
        prev_index = lv.index
        lv.clear()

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

        if snapshot:
            _section("subagents")
        for a in snapshot:
            indent = "  " * max(0, a["depth"] - 1)
            glyph = self._STATUS_GLYPHS.get(a["status"], "○")
            tier = "♦ " if a.get("leader") else ""
            prefix = f"{indent}{glyph} {tier}{a['id']} "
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

        if not sessions and not snapshot:
            hint = ListItem(Label("no sessions or agents", markup=False), classes="row-empty")
            hint.session_id = None
            hint.agent_id = None
            hint.disabled = True
            lv.append(hint)

        if prev_index is not None and 0 <= prev_index < len(lv):
            lv.index = prev_index


class ProjectPanel(Vertical):
    """Every project this terminal can reach, in one roster.

    Three kinds of row, and the glyph says which:

    ``▸`` / ``·``
        Open in *this* process, active or not. Enter switches the whole
        terminal to it — its conversation, config, task store and ``.ryu``.
    ``●``
        A sibling ryu terminal that answered on its control socket. Enter
        reads its transcript and dispatches prompts to it.
    ``○``
        A project ryu has seen whose terminal has exited. Enter opens it here
        rather than asking for another process.

    The point is that "many projects" no longer implies "many terminals": the
    first group is what makes one ryu enough, and the other two keep projects
    you started separately (or on another machine) in the same list.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._signature: tuple | None = None
        self._last: list = []
        self._last_local: list = []

    def compose(self) -> ComposeResult:
        yield PaneHeader("projects", "projects-panel", glyph="⬢", classes="pane-header")
        yield SafeListView(id="project-list")

    def on_resize(self, event) -> None:  # type: ignore[override]
        self._signature = None
        self.refresh_projects(self._last, self._last_local)

    def relayout_content(self) -> None:
        self._signature = None
        self.refresh_projects(self._last, self._last_local)

    def refresh_projects(self, instances: list | None = None, local: list | None = None) -> None:
        """Rebuild rows from local (in-process) projects and remote instances."""
        if instances is not None:
            self._last = instances
        if local is not None:
            self._last_local = local
        instances = self._last
        local = self._last_local

        # A project open here has no socket of its own, but a duplicate terminal
        # for the same folder can exist; the local row wins, because switching
        # to it is what the user is actually reaching for.
        local_paths = {e["path"] for e in local}
        remote = [i for i in instances if i.path not in local_paths]

        avail = _pane_content_width(self)
        sig = (
            avail,
            tuple((e["path"], e["active"], e["name"]) for e in local),
            tuple((i.path, i.alive, i.busy, i.model, i.name) for i in remote),
        )
        if sig == self._signature:
            return
        self._signature = sig
        try:
            live = sum(1 for i in remote if i.alive)
            busy = sum(1 for i in remote if i.busy)
            badge = f"{busy}▸" if busy else str(len(local) + live)
            self.query_one(PaneHeader).set_badge(badge)
        except Exception:
            pass

        lv = self.query_one("#project-list", ListView)
        prev_index = lv.index
        lv.clear()

        for entry in local:
            mark = "▸" if entry["active"] else "·"
            suffix = "  active" if entry["active"] else ""
            prefix = f"{mark} "
            name = _ellipsize(entry["name"], max(4, avail - len(prefix) - len(suffix)))
            item = ListItem(
                Label(f"{prefix}{name}{suffix}", markup=False),
                classes="row-local row-active" if entry["active"] else "row-local",
            )
            item.project_path = entry["path"]
            item.project_kind = "local"
            item.project_session = entry["session"]
            lv.append(item)

        for inst in remote:
            dot = "●" if inst.alive else "○"
            suffix = ""
            if inst.alive:
                suffix = "  " + (_short_model(inst.model) if inst.model else "")
                if inst.busy:
                    suffix += " ▸"
            prefix = f"{dot} "
            name = _ellipsize(inst.name, max(4, avail - len(prefix) - len(suffix)))
            item = ListItem(Label(f"{prefix}{name}{suffix}", markup=False), classes="row-live" if inst.alive else "row-idle")
            item.project_path = inst.path
            item.project_kind = "remote" if inst.alive else "offline"
            item.project_session = None
            lv.append(item)

        if not local and not remote:
            empty = ListItem(Label("no projects yet — alt+o opens one", markup=False), classes="row-empty")
            empty.project_path = None
            empty.project_kind = None
            empty.project_session = None
            empty.disabled = True
            lv.append(empty)
        if prev_index is not None and 0 <= prev_index < len(lv):
            lv.index = prev_index


class CostPanel(Vertical):
    """Live spend, cache hit rate, prompt size and current wait, per session.

    Reads :class:`ryu_ai.fleet_stats.FleetStats`, which every API call and
    tool dispatch writes into from its own thread. A refresh is an in-memory
    snapshot plus string formatting -- no disk -- and repaints only when the
    stats changed or a row is mid-phase (its elapsed-seconds counter moves).
    Rows are sorted most expensive first, so the top row answers "who is
    burning tokens".
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._version: int = -1
        self._text: str = ""
        self._width: int = 0
        self._live: bool = False

    def compose(self) -> ComposeResult:
        yield PaneHeader("cost", "cost-panel", glyph="$", classes="pane-header")
        yield Static("", id="cost-body", markup=False)

    def on_resize(self, event) -> None:  # type: ignore[override]
        self.relayout_content()

    def relayout_content(self) -> None:
        self._version = -1
        self.refresh_stats()

    def refresh_stats(self, stats: Any = None) -> None:
        if stats is None:
            stats = getattr(getattr(self.app, "ryu", None), "fleet_stats", None)
        if stats is None:
            return
        width = _pane_content_width(self)
        version = stats.version
        if version == self._version and width == self._width and not self._live:
            return
        rows = stats.snapshot()
        self._version, self._width = version, width
        self._live = any(r["phase"] != _FLEET_IDLE for r in rows)
        text = "\n".join(render_fleet_stats(rows, width))
        try:
            total = sum(r["total_cost"] for r in rows)
            badge = f"${total:.2f}" + (" ▸" if self._live else "")
            self.query_one(PaneHeader).set_badge(badge if rows else "")
        except Exception:
            pass
        if text == self._text:
            return
        self._text = text
        try:
            self.query_one("#cost-body", Static).update(text)
        except Exception:
            pass


class ProjectView(Vertical):
    """Center-pane view of one project instance: status, transcript, prompt.

    This is the orchestrating half of the sidebar.  Reading is passive (the
    transcript is pulled from the peer's socket); writing dispatches a prompt
    into that terminal, which runs it as a normal turn in its own session.  The
    peer keeps its own conversation and context — this view never mutates it
    behind its back.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.project_path: str | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="project-header", markup=False)
        yield AgentTranscript(id="project-transcript")
        yield Input(placeholder="prompt this project — enter to dispatch, esc to go back", id="project-prompt")

    def show(self, instance, transcript: str = "") -> None:
        self.project_path = instance.path
        state = "running" if instance.alive else "offline"
        busy = " · working" if instance.busy else ""
        header = [f"⬢ {instance.name}   {state}{busy}", instance.path]
        if instance.alive:
            bits = []
            if instance.model:
                bits.append(instance.model)
            if instance.session:
                bits.append(f"session {instance.session}")
            if instance.tokens:
                bits.append(f"{_fmt_tokens(instance.tokens)} tok")
            if instance.pid:
                bits.append(f"pid {instance.pid}")
            if bits:
                header.append("  ·  ".join(bits))
        else:
            header.append("not running — start ryu in that project to dispatch to it")
        try:
            self.query_one("#project-header", Static).update("\n".join(header))
            self.query_one("#project-transcript", AgentTranscript).show(transcript)
            self.query_one("#project-prompt", Input).disabled = not instance.alive
        except Exception:
            pass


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
            return
        same_task = self._task_id == t.get("id")
        scroll_y = self.scroll_y if same_task else 0
        self._task_id = t.get("id")
        self.load_text(text)
        if same_task:
            self.scroll_to(y=scroll_y, animate=False)

    @staticmethod
    def _format(t: dict) -> str:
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
        for key, label in (("created_at", "created"), ("updated_at", "updated"), ("completed_at", "completed")):
            if t.get(key):
                meta.append(f"{label:<10} {t[key]}")
        if meta:
            lines += meta + [""]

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
        if event.key not in ("tab", "shift+tab"):
            self._completion_cycle = []
        if event.key == "enter" and event.character == "\n" and getattr(event, "is_printable", False):
            await super()._on_key(event)
            return
        if event.key in ("shift+enter",):
            self.insert("\n")
            event.prevent_default()
            event.stop()
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            self.post_message(self.Submitted(self.text))
            return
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
            if ti == 0 or t[ti - 1] in "/._-":
                score += 10
            if ti == prev_match + 1:
                run += 1
                score += 5 + run * 2
            else:
                run = 0
            score += max(0, 6 - (ti - prev_match - 1))
            prev_match = ti
            qi += 1
    if qi != len(q):
        return None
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
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".ryu",
    }
    _MAX_RESULTS = 200

    def __init__(self, root: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self._root = root
        self._files: list[str] = []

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
            dirnames[:] = [d for d in dirnames if d not in self._IGNORE_DIRS and not d.endswith(".egg-info")]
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
            yield Static("Conversations — enter to restore, d to delete, esc to close", id="conv-title", markup=False)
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


_MONO_FONTS: list[tuple[str, str, str]] = [
    ("JetBrains Mono", "JetBrains Mono", "⭑ Ligatures · large x-height · top pick for coding"),
    ("Fira Code", "Fira Code", "⭑ Iconic ligatures · excellent symbol coverage"),
    ("Cascadia Code", "Cascadia Code", "Microsoft · cursive italics · PowerShell-tuned"),
    ("Cascadia Mono", "Cascadia Mono", "Microsoft · no ligatures · clean terminal variant"),
    ("Hack", "Hack", "Highly legible · optimised for source code"),
    ("IBM Plex Mono", "IBM Plex Mono", "Corporate polish · wide glyph set · humanist touch"),
    ("Source Code Pro", "Source Code Pro", "Adobe · timeless clarity · excellent for long sessions"),
    ("Inconsolata", "Inconsolata", "Narrow · elegant · low visual noise"),
    ("Roboto Mono", "Roboto Mono", "Google · consistent weight · familiar feel"),
    ("Space Mono", "Space Mono", "Quirky retro vibe · high contrast · distinctive"),
]

# Platform font locations. macOS keeps user fonts in ~/Library/Fonts and ships
# no fontconfig by default; Linux uses the XDG font dirs and fc-list.
_FONT_EXTS = {".ttf", ".otf", ".ttc", ".dfont"}

if sys.platform == "darwin":
    _FONT_INSTALL_DIR = Path.home() / "Library" / "Fonts" / "ryu-mono"
    _FONT_SEARCH_DIRS = [
        Path.home() / "Library" / "Fonts",
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
    ]
else:
    _FONT_INSTALL_DIR = Path.home() / ".local" / "share" / "fonts" / "ryu-mono"
    _FONT_SEARCH_DIRS = [
        Path.home() / ".local" / "share" / "fonts",
        Path.home() / ".fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
    ]

_font_file_cache: frozenset[str] | None = None


def _display_font_dir() -> str:
    """Font dir with the home prefix collapsed to ``~`` (for the hint text)."""
    try:
        return "~/" + str(_FONT_INSTALL_DIR.relative_to(Path.home()))
    except ValueError:
        return str(_FONT_INSTALL_DIR)


def _installed_font_files() -> frozenset[str]:
    """Normalised stems of every font file in the platform font directories."""
    global _font_file_cache
    if _font_file_cache is None:
        names: set[str] = set()
        for d in _FONT_SEARCH_DIRS:
            try:
                if not d.is_dir():
                    continue
                for f in d.rglob("*"):
                    if f.suffix.lower() in _FONT_EXTS:
                        names.add(f.stem.lower().replace(" ", "").replace("-", ""))
            except OSError:
                continue
        _font_file_cache = frozenset(names)
    return _font_file_cache


def _check_font_installed(fc_name: str) -> bool:
    """Return True if *fc_name* is installed on this machine.

    Prefers fontconfig's ``fc-list`` when present (Linux, or macOS with
    fontconfig installed), then falls back to scanning the platform font
    directories so the picker is accurate on macOS without extra tooling.
    """
    import subprocess

    try:
        result = subprocess.run(
            ["fc-list", f":family={fc_name}"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.stdout.strip():
            return True
    except Exception:
        pass

    stem = fc_name.lower().replace(" ", "").replace("-", "")
    return any(stem in name for name in _installed_font_files())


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
        try:
            self._right_width = int(current_settings.get("right_width", 34))
        except (TypeError, ValueError):
            self._right_width = 34
        self._right_rail = bool(current_settings.get("right_rail", False))
        self._model = str(current_settings.get("model", "") or "")
        self._tool_set = str(current_settings.get("tool_set", "") or "")
        self._font_pick: int | None = None
        for i, (_, fc_name, _) in enumerate(_MONO_FONTS):
            if fc_name == self._font_family:
                self._font_pick = i
                break

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-box"):
            yield Static("⚙  Settings", id="settings-title")

            yield Static("Monospace Font", classes="settings-section-label")
            yield Static(
                f"Fonts install to {_display_font_dir()}  ·  "
                "Apply the chosen name in your terminal emulator settings.",
                classes="settings-hint",
            )
            with Vertical(id="font-catalogue"):
                for i, (display, fc_name, tagline) in enumerate(_MONO_FONTS):
                    installed = _check_font_installed(fc_name)
                    dot = "●" if installed else "○"
                    dot_cls = "font-dot-on" if installed else "font-dot-off"
                    selected = i == self._font_pick
                    row_cls = "font-row font-row-selected" if selected else "font-row"
                    with Horizontal(classes=row_cls, id=f"frow-{i}"):
                        yield Static(dot, classes=dot_cls, id=f"fdot-{i}")
                        with Vertical(classes="font-row-text"):
                            yield Static(display, classes="font-name", id=f"fname-{i}")
                            yield Static(tagline, classes="font-tag")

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

            yield Static("Tool Set", classes="settings-section-label")
            yield Static(
                "Which slice of the tool space the model sees.  Smaller sets "
                "cut schema tokens and reduce tool-choice errors on small "
                "models.  Not a security boundary — use /permissions for that.",
                classes="settings-hint",
            )
            with RadioSet(id="toolset-radio"):
                for key in _TOOLSET_CHOICES:
                    label = "Inherit from config" if not key else f"{key} — {_toolsets.DESCRIPTIONS.get(key, '')}"
                    yield RadioButton(
                        label,
                        value=(key == self._tool_set),
                        id=f"toolset-{key or 'inherit'}",
                    )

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
                "Minimise the right column to a narrow activity-bar strip (alt+r).  Panes stay one click away.",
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
        if self._font_pick is not None:
            try:
                self.query_one(f"#frow-{self._font_pick}").scroll_visible()
            except Exception:
                pass
        else:
            self.query_one("#font-family-input", Input).focus()

    @on(Click)
    def _row_click(self, event: Click) -> None:
        """Select a font catalogue row when the user clicks anywhere on it."""
        node = event.widget
        for _ in range(4):
            if node is None:
                break
            widget_id: str = getattr(node, "id", "") or ""
            if widget_id.startswith(("frow-", "fname-", "fdot-")):
                idx_str = widget_id.split("-", 1)[1] if "-" in widget_id else ""
                if idx_str.isdigit():
                    self._select_font_row(int(idx_str))
                    return
            node = getattr(node, "parent", None)  # type: ignore[assignment]

    def _select_font_row(self, idx: int) -> None:
        """Highlight row *idx* and populate the custom input."""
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

    @on(Button.Pressed, "#font-copy-btn")
    def _copy_font(self) -> None:
        name = self._resolved_font_name()
        if name:
            _copy_to_system_clipboard(name)
            self.query_one("#settings-status", Static).update(
                f"✓ Copied  '{name}'  — paste into your terminal emulator"
            )

    @on(Input.Changed, "#font-family-input")
    def _custom_changed(self, event: Input.Changed) -> None:
        if event.value.strip():
            if self._font_pick is not None:
                try:
                    self.query_one(f"#frow-{self._font_pick}").remove_class("font-row-selected")
                except Exception:
                    pass
                self._font_pick = None

    @on(RadioSet.Changed, "#font-size-radio")
    def _size_changed(self, event: RadioSet.Changed) -> None:
        btn_id = event.pressed.id or ""
        if btn_id.startswith("size-"):
            self._font_size = btn_id[5:]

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
            self.query_one("#settings-status", Static).update(f"{what} saved — takes effect on restart")
        except Exception:
            pass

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
            app._apply_rail()
        except Exception:
            pass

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
                        btn.value = btn.id == target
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


_HDR_ACCENT = "#00ff88"
_HDR_DIM = "#4e4e68"
_HDR_LABEL = "#6f6f90"
_HDR_VALUE = "#c9c9d6"
_HDR_INFO = "#5fb3ff"
_HDR_WARN = "#ffaa00"
_HDR_ALERT = "#ff5555"
_HDR_PLAN = "#c58aff"
_HDR_FREE = "#57d98a"

_HDR_SEP = "  "
_HDR_SPINNER = ("◐", "◓", "◑", "◒")
_HDR_GAUGE_CELLS = 8
_HDR_MIN_GAP = 2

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
            text = "~" + text[len(home) :]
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
        return _elide_middle(name, budget)
    head = "~" if text.startswith("~") else (os.sep if text.startswith(os.sep) else parts[0])
    tail_start = len(parts) - 1
    best = f"{head}{os.sep}…{os.sep}{name}"
    if len(best) > budget:
        best = f"…{os.sep}{name}"
        return best if len(best) <= budget else _ellipsize(name, budget)
    while tail_start > 0:
        cand = head + os.sep + "…" + os.sep + os.sep.join(parts[tail_start - 1 :])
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
    return text[:head] + "…" + (text[len(text) - tail :] if tail else "")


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
    degrades to ``RYU@399 · model`` instead of clipping mid-word.  Left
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
        self._system_path = system_path
        self._max_context = max_context
        self._plan = plan
        self._session = session
        self._state = state
        self._spin = 0
        super().__init__(self._render_bar())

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

    def _segments(self, width: int) -> list[_HdrSeg]:
        """Build every header segment for the current state.

        Each segment declares the row it belongs to (0 = primary,
        1 = secondary), the edge it hugs, and a drop priority. Lower priority
        is shed first when the terminal is too narrow.
        """
        segs: list[_HdrSeg] = []

        def add(
            row: int,
            side: str,
            prio: int,
            content: Content,
            min_width: int = 0,
            shrink: Callable[[int], Content] | None = None,
        ) -> None:
            if content.cell_length:
                segs.append(_HdrSeg(row, side, prio, content, min_width, shrink))

        wide = width >= 100
        roomy = width >= 76

        add(
            0,
            "l",
            100,
            Content.assemble(
                ("RYU", f"{_HDR_ACCENT} bold"),
                (f"@{self._version}", _HDR_DIM),
            ),
        )

        if self._cwd:
            add(
                0,
                "l",
                84,
                Content.assemble(
                    (_short_path(self._cwd, 34 if roomy else 20), _HDR_VALUE),
                ),
            )

        if self._session:
            add(
                0,
                "l",
                66,
                Content.assemble(
                    ("§ ", _HDR_DIM),
                    (_ellipsize(self._session, 18), _HDR_INFO),
                ),
            )

        if self._backend or self._model:
            model_short = _short_model(self._model)
            add(
                0,
                "r",
                90,
                Content.assemble(
                    (self._backend or "", _HDR_LABEL),
                    (":" if self._backend and model_short else "", _HDR_DIM),
                    (model_short, f"{_HDR_VALUE} bold"),
                ),
            )

        if self._cost_shown:
            amount = f"${self._cost:.4f}" if self._cost < 1.0 else f"${self._cost:.2f}"
            tone = _HDR_ALERT if self._cost >= 20.0 else _HDR_WARN if self._cost >= 5.0 else _HDR_VALUE
            add(0, "r", 78, Content.assemble((amount, tone)))
        else:
            badge = _billing_badge(self._backend, self._model, self._plan)
            if badge is not None:
                add(0, "r", 78, Content.assemble((badge[0], badge[1])))

        glyph, tone, label = self._state_bits()
        if glyph:
            if label and roomy:
                add(1, "l", 86, Content.assemble((glyph, tone), (f" {label}", _HDR_LABEL)))
            else:
                add(1, "l", 86, Content.assemble((glyph, tone)))

        # The context gauge belongs on the PRIMARY row: it is the most
        # decision-relevant number in the app, and row 1 is the first thing a
        # narrow terminal sheds. Priority 95 keeps it above cwd/session/billing.
        add(0, "l", 95, self._ctx_content(wide))

        if self._sys_mode and self._sys_mode not in ("code", ""):
            add(
                1,
                "l",
                62,
                Content.assemble(
                    ("mode ", _HDR_LABEL),
                    (_ellipsize(self._sys_mode, 20), _HDR_VALUE),
                ),
            )

        if self._system_path:
            path = self._system_path

            def _sys(cells: int, _p: str = path) -> Content:
                return Content.assemble(
                    ("system:", _HDR_LABEL),
                    (_short_path(_p, max(3, cells - len("system:"))), _HDR_INFO),
                )

            full_budget = max(12, (width if width > 0 else 120) - 44)
            floor = len("system:") + min(len(Path(path).name), 16)
            add(1, "r", 70, _sys(len("system:") + full_budget), min_width=floor, shrink=_sys)

        return segs

    def _ctx_content(self, wide: bool) -> Content:
        """The context gauge — the most decision-relevant number in the app."""
        ratio = self._ctx_ratio()
        if ratio is None:
            return Content.assemble(
                ("ctx ", _HDR_LABEL),
                (_fmt_tokens(self._tokens), _HDR_VALUE),
            )
        pct = ratio * 100
        tone = _HDR_ALERT if pct >= 85 else _HDR_WARN if pct >= 65 else _HDR_ACCENT
        pieces: list[tuple[str, str]] = [("ctx ", _HDR_LABEL)]
        if wide:
            filled = int(round(ratio * _HDR_GAUGE_CELLS))
            filled = max(0, min(_HDR_GAUGE_CELLS, filled))
            if filled == 0 and ratio > 0:
                filled = 1
            pieces.append(("▰" * filled, tone))
            pieces.append(("▱" * (_HDR_GAUGE_CELLS - filled), _HDR_DIM))
            pieces.append((" ", _HDR_DIM))
        pieces.append((_fmt_tokens(self._tokens), _HDR_VALUE))
        pieces.append((f"/{_fmt_tokens(self._max_context)}", _HDR_DIM))
        pieces.append((f" {pct:.0f}%", tone))
        return Content.assemble(*pieces)

    def _render_bar(self) -> Content:
        width = self._width()
        segs = self._segments(width)
        if width <= 0:
            return Content("\n").join([Content(_HDR_SEP).join([s.content for s in segs if s.row == r]) for r in (0, 1)])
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
            flexible = [s for s in segs if s.shrink is not None and s.content.cell_length > s.min_width]
            if flexible:
                target = max(flexible, key=lambda s: s.content.cell_length - s.min_width)
                slack = target.content.cell_length - target.min_width
                want = target.content.cell_length - min(slack, overflow)
                shrunk = target.shrink(want)  # type: ignore[misc]
                if shrunk.cell_length >= target.content.cell_length:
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
            w = int(self.content_size.width)
            if w > 0:
                return w
            return int(self.size.width)
        except Exception:
            return 0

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
        system_path: str | None = None,
        max_context: int | None = None,
        plan: str | None = None,
        session: str | None = None,
        state: str | None = None,
    ) -> None:
        for attr, value in (
            ("_version", version),
            ("_cwd", cwd),
            ("_tokens", tokens),
            ("_sys_mode", sys_mode),
            ("_backend", backend),
            ("_model", model),
            ("_cost", cost),
            ("_system_path", system_path),
            ("_max_context", max_context),
            ("_plan", plan),
            ("_session", session),
            ("_state", state),
        ):
            if value is not None:
                setattr(self, attr, value)
        self.refresh_bar()


class _TurnContext:
    """One in-flight turn: the session it belongs to and its render state.

    Held in a ContextVar rather than on the app. Turns are asyncio tasks, so
    two concurrent turns share one thread; a single set of attributes on the
    app meant the second turn overwrote the first's session pin, stream buffer
    and "did we already render text" flag. That collision is why turns had to
    be exclusive and why /start had to queue behind one worker.
    """

    __slots__ = ("session", "streamed_text", "pause_resumes", "open_tools")

    def __init__(self, session: Any) -> None:
        self.session = session
        self.streamed_text = False
        self.pause_resumes = 0
        #: Tool blocks painted by this turn that have not received a result.
        #: Closed in the turn's ``finally`` so an exception, a cancel or an
        #: early break can never leave a block reading "running..." forever.
        self.open_tools: list[Any] = []

    @property
    def key(self) -> str:
        return str(getattr(self.session, "id", "") or "")


_TURN_CONTEXT: contextvars.ContextVar[_TurnContext | None] = contextvars.ContextVar(
    "ryu_tui_turn", default=None
)


@dataclass
class _StreamState:
    """Progressive-render buffer for ONE turn's reply.

    Keyed by session so two projects streaming at once never paint into each
    other's block. The flush timer is app-level and walks every dirty state.
    """

    block: Any = None
    text: str = ""
    rendered: str = ""
    dirty: bool = False


class RyuTUI(App):
    TITLE = ""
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

    /* Open-a-project and give-a-task share one shape: a prompt, a field, and
       two buttons. Kept in the same visual language as the confirm modal so a
       modal always looks like a modal in this app. */
    #open-project-box, #give-task-box {
        width: 66;
        height: auto;
        border: solid #00ff88;
        background: #0e0e18;
        padding: 1 2;
    }

    #open-project-title, #give-task-title {
        width: 100%;
        height: 1;
        color: #00ff88;
        text-style: bold;
        margin-bottom: 1;
    }

    #open-project-hint, #give-task-hint {
        width: 100%;
        height: auto;
        color: #888899;
        margin-bottom: 1;
    }

    #open-project-input, #give-task-input {
        width: 100%;
        background: #16162a;
        color: #c8c8d4;
        border: solid #333355;
    }

    #open-project-input:focus, #give-task-input:focus {
        border: solid #00ff88;
    }

    #open-project-btns, #give-task-btns {
        height: 3;
        align-horizontal: right;
        margin-top: 1;
    }

    #open-project-btns Button, #give-task-btns Button {
        min-width: 12;
        margin-left: 1;
        background: #1a1a2e;
        color: #888899;
        border: solid #333355;
    }

    #open-project-btns Button:focus, #give-task-btns Button:focus {
        background: #1a3328;
        color: #00ff88;
        border: solid #00ff88;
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
    #right-panels.rail AgentPanel,
    #right-panels.rail CostPanel,
    #right-panels.rail ProjectPanel {
        height: 1fr;
        min-height: 3;
        max-height: 100%;
        border-top: none;
        border-bottom: solid #252535;
    }

    #right-panels.rail ProjectPanel {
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

    CostPanel {
        height: 1fr;
        border-top: solid #252535;
    }

    #cost-body {
        height: 1fr;
        background: #0a0a12;
        color: #888899;
        padding: 0 1;
    }

    #right-panels.rail #cost-body,
    CostPanel.collapsed #cost-body {
        display: none;
    }

    ProjectPanel {
        height: 2fr;
        border-top: solid #252535;
    }

    /* Collapsed panes shrink to just their header row and sink to the
       bottom of the column, yielding their flexible space to the rest.
       height: 2 = 1 row for the border-top + 1 row for the PaneHeader;
       without the extra row the border consumes the only cell and the
       title + arrow are clipped to nothing, making re-expand impossible. */
    FileTreePanel.collapsed,
    TaskPanel.collapsed,
    AgentPanel.collapsed,
    CostPanel.collapsed,
    ProjectPanel.collapsed {
        height: 2;
        min-height: 2;
        max-height: 2;
        border-bottom: none;
        border-top: solid #252535;
    }

    FileTreePanel.collapsed NavTree,
    TaskPanel.collapsed ListView,
    AgentPanel.collapsed ListView,
    ProjectPanel.collapsed ListView {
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

    /* ── projects: one row per ryu terminal ─────────────────── */
    #project-list {
        height: 1fr;
        background: #0a0a12;
        scrollbar-size: 1 1;
    }

    #project-list > ListItem {
        background: #0a0a12;
        color: #888899;
        padding: 0 1;
    }

    #project-list > ListItem.--highlight {
        background: #1a3328;
        color: #00ff88;
    }

    #project-list > ListItem.row-live { color: #66ccaa; }
    #project-list > ListItem.row-idle { color: #44506a; }
    #project-list > ListItem.row-local { color: #88aaff; }
    #project-list > ListItem.row-local.row-active {
        color: #00ff88;
        text-style: bold;
    }
    #project-list > ListItem.row-empty {
        color: #44506a;
        text-style: italic;
    }

    ProjectView {
        height: 1fr;
    }

    #project-header {
        height: auto;
        max-height: 4;
        padding: 0 1;
        color: #66aa88;
        background: #12121e;
    }

    #project-transcript {
        height: 1fr;
    }

    #project-prompt {
        dock: bottom;
        height: 3;
        border: solid #252535;
        background: #0e0e18;
        color: #c8c8d4;
    }

    #project-prompt:focus {
        border: solid #00ff88;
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
        Binding("ctrl+q", "request_quit", "Quit", priority=True),
        Binding("ctrl+b", "toggle_files", "Files"),
        Binding("ctrl+e", "toggle_editor", "Editor"),
        Binding("ctrl+p", "find_file", "Go to file"),
        Binding("f1", "show_help", "Keys"),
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
        Binding("alt+c", "open_conversations", "Conversations", show=False, priority=True),
        Binding("f2", "open_conversations", "Conversations", priority=True),
        Binding("tab", "focus_ring_next", "Next pane", show=False, priority=True),
        Binding("shift+tab", "focus_ring_prev", "Prev pane", show=False, priority=True),
    ]

    _RIGHT_MIN_WIDTH = 24
    _RIGHT_MAX_WIDTH = 80
    _RIGHT_STEP = 4

    def __init__(self, boot_root: str | Path | None = None) -> None:
        super().__init__()
        self._startup_error: str | None = None
        self._tui_settings: dict = _load_tui_settings()
        #: Where this process is rooted: the orchestration space for a real
        #: launch (see ``main``), the cwd when constructed bare (tests).
        self._boot_root = Path(boot_root).expanduser().resolve() if boot_root else Path.cwd().resolve()
        try:
            self.ryu: Ryu | None = Ryu(config_mutator=self._apply_tui_config_defaults, project_root=self._boot_root)
            self.ryu.tool_executor.permissions.approver = self._permission_approver
        except Exception as e:
            self.ryu = None
            self._startup_error = str(e)
        self._version = self._get_version()
        self._waiting_for_input = False
        self._input_event: asyncio.Event | None = None
        self._input_response: str = ""
        #: Concurrent turns in flight. ``_processing`` stays the boolean every
        #: existing guard reads; the count is what makes /start on a second
        #: project genuinely parallel instead of waiting for the first.
        self._active_turns = 0
        self._processing = False
        #: Session ids with a turn in flight right now. ``_TURN_CONTEXT`` is a
        #: ContextVar, so the UI thread cannot ask another task which session it
        #: is working on — and ``_processing`` alone says *someone* is busy, not
        #: who. Without this, a prompt typed for an idle project while another
        #: project worked was steered into a queue nothing ever drained: the
        #: receipt appeared in the right window and the text was never sent.
        self._turns_in_flight: set[str] = set()
        #: Session ids with a slash command in flight. Commands are per-project
        #: work too: one project running a command must not block another's, and
        #: must not be silently run twice over itself.
        self._commands_in_flight: set[str] = set()
        #: Per-turn stream buffers, keyed by session id.
        self._streams: dict[str, _StreamState] = {}
        self._steering_queues: dict[str, collections.deque[str]] = {}
        #: Kickoff prompts left over from an older build that queued /start.
        #: Kept as an empty deque so a restored session or an external caller
        #: referencing it cannot crash; nothing appends here any more.
        self._queued_starts: collections.deque[str] = collections.deque()
        #: Job ids whose completion notice has already been painted into the
        #: conversation by the idle tick, so it is shown once, not every tick.
        self._collapsed_panes: dict[str, bool] = {
            "files-panel": False,
            "task-panel": False,
            "agent-panel": False,
            "cost-panel": False,
            "projects-panel": False,
        }
        self._project_path: str | None = None
        self._project_instances: list = []
        self._instance_registry: InstanceRegistry | None = None
        self._discovering: bool = False
        self._persisting: bool = False
        self._persisted_mark: tuple[int, int, int] | None = None
        self._autosave_warned: bool = False
        self._rail: bool = False
        self._pre_rail: dict[str, bool] = {}
        self._auto_rail: bool = False
        self._font_size: str = self._tui_settings.get("font_size", "m")
        try:
            saved_width = int(self._tui_settings.get("right_width", 34))
        except (TypeError, ValueError):
            saved_width = 34
        self._right_width = max(self._RIGHT_MIN_WIDTH, min(self._RIGHT_MAX_WIDTH, saved_width))
        self._rail = bool(self._tui_settings.get("right_rail", False))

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

        chosen_backend = str(settings.get("backend", "") or "").strip()
        if chosen_backend:
            if chosen_backend.lower() == "codex" and cfg.backend.lower() != "codex":
                cfg.model = ""
            cfg.backend = chosen_backend

        chosen_model = str(settings.get("model", "") or "").strip()
        if chosen_model:
            cfg.model = chosen_model
        elif cfg.backend.lower() != "codex" and cfg.is_field_default("model"):
            cfg.model = self.TUI_DEFAULT_MODEL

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
        # The visible session's messages, not ``ryu.messages``: during a turn that
        # accessor follows the pinned turn, and the bar must describe the chat
        # on screen. Goes through ``Session.summary`` so it shares that cache —
        # a real tokeniser over a long conversation is ~300ms, and the earlier
        # direct call re-ran it on every status update, i.e. on the UI thread.
        if self.ryu is None:
            return 0
        sessions = getattr(self.ryu, "sessions", None)
        sess = getattr(sessions, "active", None) if sessions is not None else None
        if sess is None:
            try:
                return self.ryu.api.count_tokens_estimate(self.ryu.messages)
            except Exception:
                return 0
        return sess.display_tokens(self.ryu.api.count_tokens_estimate)

    def _system_prompt_path(self) -> str:
        """Path of the system prompt actually in force (project override wins).

        Resolved against the *active session's* project, since that is the
        project whose ``.ryu/system_prompt.txt`` the prompt builder reads.
        """
        root = self._project_root()
        custom = root / ".ryu" / "system_prompt.txt"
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
            cwd=str(self._project_root()),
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
                yield ProjectView(id="project-view")
                # NOT mounted here. 104 widgets that are never shown still sit
                # in every widget's event-dispatch walk and layout pass, which
                # measured ~26% of the per-keystroke cost (117ms -> 87ms with it
                # gone). Mounted on first Ctrl+, instead -- see _ensure_settings_view.
            with Vertical(id="right-panels"):
                yield FileTreePanel(id="files-panel")
                yield TaskPanel(id="task-panel")
                yield AgentPanel(id="agent-panel")
                yield CostPanel(id="cost-panel")
                yield ProjectPanel(id="projects-panel")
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
        self.query_one("#conversation", ConversationPane).anchor()
        self.query_one("#user-input", ChatInput).focus()
        self.set_interval(0.4, self._tick_header)
        self._update_status()
        self._viewing_agent: str | None = None
        self.set_interval(2.0, self._refresh_panels)
        self.set_interval(WATCH_INTERVAL_S, self._check_watches)
        # Check faster than the project watches: a job's result is usually the
        # thing blocking the next step, so it should appear within a second or
        # so of the process exiting.
        self.set_interval(1.0, self._check_jobs)
        self.ryu.tool_executor.job_wakeup = True
        self.set_interval(4.0, self._reload_file_tree)
        self.ryu.orchestrator.on_event = self._on_agent_event
        self.ryu.turn_host = self._host_dispatched_turn
        self._start_registry()
        self._refresh_panels()
        self.set_interval(30.0, lambda: self._persist_scrollback(background=True))
        self.call_after_refresh(self._import_legacy_scrollback)
        for pane_id in self._collapsed_panes:
            self._apply_pane_collapse(pane_id)
        self._reorder_right_panes()
        if self._rail:
            self._pre_rail = dict(self._collapsed_panes)
            self._apply_rail()
        else:
            self._apply_right_width()
        self._apply_font_size(self._font_size)

    def _tick_header(self) -> None:
        """Drive the header's activity spinner (no-op while idle)."""
        try:
            self.query_one(StatusBar).tick()
        except Exception:
            pass

    def _refresh_panels(self) -> None:
        try:
            panel = self.query_one("#task-panel", TaskPanel)
            panel.refresh_tasks()
            panel.refresh_open_detail()
        except Exception:
            pass
        try:
            snapshot = self.ryu.orchestrator.snapshot() if self.ryu else []
            sessions = (
                self.ryu.sessions.snapshot(self.ryu.api.count_tokens_estimate, background=True) if self.ryu else []
            )
            self.query_one("#agent-panel", AgentPanel).refresh_agents(snapshot, sessions)
            if self._viewing_agent:
                transcript = self.ryu.orchestrator.get_transcript(self._viewing_agent)
                self.query_one("#agent-view", AgentTranscript).show(transcript)
        except Exception:
            pass
        try:
            self.query_one("#cost-panel", CostPanel).refresh_stats()
        except Exception:
            pass
        self._refresh_projects()

    def _reload_file_tree(self) -> None:
        """Refresh the nav tree from disk, preserving expand state + cursor.

        Gated on a stat fingerprint: this fires every 4s on the UI thread, and
        a reload-and-re-expand pass costs ~48ms even when nothing changed, which
        is a visible hitch in the middle of typing. The fingerprint covers the
        expanded directories only -- which is exactly what is on screen.
        """
        try:
            tree = self.query_one("#nav-tree", NavTree)
        except Exception:
            return
        try:
            editor = self.query_one("#editor", FileEditorPanel)
            for doc in list(editor._docs):
                editor.reload_if_unmodified(doc.path)
        except Exception:
            pass
        if tree.has_focus:
            return
        try:
            fingerprint = tree.disk_fingerprint()
            if fingerprint == tree._disk_fingerprint:
                return
            tree._disk_fingerprint = fingerprint
            tree.reload_preserving_state()
        except Exception:
            pass

    def _repoint_file_tree(self) -> None:
        """Re-root the nav tree at the active session's project.

        Assigning ``path`` fires Textual's ``watch_path``, which repopulates the
        tree from the new root — so this is the whole operation.  Only done when
        the root actually changed: re-pointing on every switch would collapse
        the user's expanded folders and cursor for no reason.
        """
        try:
            tree = self.query_one("#nav-tree", NavTree)
        except Exception:
            return
        target = self._project_root()
        try:
            if Path(tree.path).resolve() == Path(target).resolve():
                return
            tree.path = target
        except Exception:
            pass

    def _on_agent_event(self, event: dict[str, Any]) -> None:
        """Orchestrator callback — fires on subagent worker threads."""
        try:
            self.call_from_thread(self._refresh_panels)
        except Exception:
            pass

    def _show_view(self, view: str) -> None:
        if view == "settings-view":
            # Mounted lazily (see _ensure_settings_view), and ContentSwitcher
            # refuses to switch to a child it does not have yet — so create it
            # before the switch, not after.
            self._ensure_settings_view()
        self.query_one("#center", ContentSwitcher).current = view
        if view != "agent-view":
            self._viewing_agent = None
        if view == "conversation":
            self.query_one("#user-input", ChatInput).focus()
        elif view == "editor":
            self.query_one("#editor", FileEditorPanel)._focus_current()
        elif view == "task-view":
            self.call_after_refresh(lambda: self._safe_focus("#task-view"))
        elif view == "settings-view":
            try:
                self.query_one("#settings-view", SettingsView).sync_from(self._tui_settings, self)
            except Exception:
                pass
            self.call_after_refresh(lambda: self._safe_focus("#settings-view"))
        elif view == "project-view":
            self.call_after_refresh(lambda: self._safe_focus("#project-prompt"))

    _RING_PANES = (
        ("files-panel", "#nav-tree"),
        ("task-panel", "#task-list"),
        ("agent-panel", "#agent-list"),
        ("projects-panel", "#project-list"),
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
        elif current == "project-view":
            _add("#project-prompt")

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

    def _apply_pane_collapse(self, pane_id: str) -> None:
        """Reflect ``self._collapsed_panes[pane_id]`` onto the live widget."""
        try:
            pane = self.query_one(f"#{pane_id}", Vertical)
        except Exception:
            return
        collapsed = self._collapsed_panes.get(pane_id, False)
        pane.set_class(collapsed, "collapsed")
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
        order = list(self._PANE_ORDER)
        expanded = [p for p in order if not self._collapsed_panes.get(p, False)]
        collapsed = [p for p in order if self._collapsed_panes.get(p, False)]
        desired = expanded + collapsed
        widgets = []
        for pid in desired:
            try:
                widgets.append(self.query_one(f"#{pid}", Vertical))
            except Exception:
                pass
        for i, widget in enumerate(widgets):
            try:
                if i == 0:
                    current_first = container._nodes[0]
                    if widget is not current_first:
                        container.move_child(widget, before=current_first)
                else:
                    container.move_child(widget, after=widgets[i - 1])
            except Exception:
                pass

    _RAIL_WIDTH = 4
    _PANE_ORDER: ClassVar[tuple[str, ...]] = (
        "files-panel",
        "task-panel",
        "agent-panel",
        "cost-panel",
        "projects-panel",
    )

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
        self._pre_rail = dict(self._collapsed_panes)
        self._rail = True
        self._apply_rail()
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

        self.push_screen(FileFinderScreen(self._project_root()), _opened)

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
        width = self._RAIL_WIDTH if self._rail else self._right_width
        panel.styles.width = width
        panel.styles.min_width = width
        panel.styles.max_width = width
        self.refresh(layout=True)
        self.call_after_refresh(self._relayout_right_panes)
        if announce and not self._rail:
            self.notify(f"Right panel width: {self._right_width}", timeout=1.0)

    def _relayout_right_panes(self) -> None:
        """Ask each right-column pane to re-render its content at the new width."""
        for selector, kind in (
            ("#task-panel", TaskPanel),
            ("#agent-panel", AgentPanel),
            ("#cost-panel", CostPanel),
            ("#projects-panel", ProjectPanel),
        ):
            try:
                self.query_one(selector, kind).relayout_content()
            except Exception:
                pass
        self.refresh(layout=True)

    _PANEL_PAGE_ACTIONS: dict[str, str] = {
        "alt+p": "toggle_projects",
        "alt+o": "open_project",
        "alt+t": "give_task",
        "alt+h": "narrow_right",
        "alt+l": "widen_right",
        "f5": "narrow_right",
        "f6": "widen_right",
        "alt+j": "page_editor_prev",
        "alt+k": "page_editor_next",
        "f7": "page_editor_prev",
        "f8": "page_editor_next",
        "alt+r": "toggle_right_column",
        "f9": "toggle_right_column",
    }

    _GLOBAL_ACTIONS: ClassVar[dict[str, str]] = {
        "ctrl+e": "toggle_editor",
        "ctrl+b": "toggle_files",
        "ctrl+p": "find_file",
        "f1": "show_help",
    }

    _ALT_CHAR_ACTIONS: dict[str, str] = {
        "p": "toggle_projects",
        "o": "open_project",
        "t": "give_task",
        "h": "narrow_right",
        "l": "widen_right",
        "j": "page_editor_prev",
        "k": "page_editor_next",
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
        if getattr(event, "character", None) and (getattr(event, "meta", False) or getattr(event, "alt", False)):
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
        self.dispatch_hotkey(event)

    def action_widen_right(self) -> None:
        if self._rail:
            self.exit_rail()
            return
        self._right_width = min(self._RIGHT_MAX_WIDTH, self._right_width + self._RIGHT_STEP)
        self._apply_right_width(announce=True)
        self._persist_right_width()

    def action_narrow_right(self) -> None:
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

    def action_open_settings(self) -> None:
        """Ctrl+, — toggle the settings view in the center pane.

        Toggle (not just open): pressing the same key that opened a view should
        put it away again, matching ctrl+e for the editor.
        """
        switcher = self.query_one("#center", ContentSwitcher)
        if switcher.current == "settings-view":
            self.action_show_conversation()
            return
        self._show_view("settings-view")

    def _ensure_settings_view(self) -> SettingsView:
        """Mount the settings view on first use and return it.

        The view is a hundred-odd widgets, and its cost is paid by *every*
        keystroke whether or not it is on screen: Textual walks all mounted
        widgets to dispatch and lay out. Mounting it eagerly bought a one-frame
        head start on a key most sessions never press. ``_show_view`` calls this
        before switching, because a ContentSwitcher will not activate a child it
        does not have yet.
        """
        try:
            return self.query_one("#settings-view", SettingsView)
        except Exception:
            pass
        view = SettingsView(self._tui_settings, id="settings-view")
        self.query_one("#center", ContentSwitcher).mount(view)
        return view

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

        try:
            pane = self.query_one("#conversation", ConversationPane)
            pane.styles.padding = (0, pad + 1)
        except Exception:
            pass

        mp = preset["msg_padding"]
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
        switcher = self.query_one("#center", ContentSwitcher)
        if switcher.current == "task-view":
            try:
                panel = self.query_one("#task-panel", TaskPanel)
                panel._open_task_id = None
                panel._mark_active_row()
            except Exception:
                pass
        if switcher.current == "project-view":
            self._project_path = None
        if switcher.current != "conversation":
            self._show_view("conversation")

    @on(DirectoryTree.FileSelected, "#nav-tree")
    def _on_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self._open_file_path(event.path)

    @on(ListView.Selected, "#task-list")
    def _on_task_selected(self, event: ListView.Selected) -> None:
        task_id = getattr(event.item, "task_id", None)
        if task_id:
            self.query_one("#task-panel", TaskPanel).toggle_detail(task_id)

    @on(ListView.Selected, "#agent-list")
    def _on_agent_selected(self, event: ListView.Selected) -> None:
        session_id = getattr(event.item, "session_id", None)
        if session_id is not None:
            self._switch_session(session_id)
            return
        agent_id = getattr(event.item, "agent_id", None)
        if agent_id is None:
            self._show_view("conversation")
            return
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
            cwd=str(self._project_root()),
            tokens=self._get_token_count(),
            sys_mode=self.ryu.get_system_mode_display(),
            backend=self.ryu.api.backend_name,
            model=self.ryu.config.model,
            cost=self.ryu.session_cost,
            system_path=self._system_prompt_path(),
            max_context=self.ryu.config.max_context_token_count,
            plan=self._plan_label(),
            session=self._session_label(),
            state=self._header_state(),
        )

    def _scrollback(self) -> list:
        """Render-record list for the session the pane is *showing*."""
        sess = self.ryu.sessions.active
        if not isinstance(sess.scrollback, list):
            sess.scrollback = []
        return sess.scrollback

    @property
    def _pinned_turn_session(self) -> Any:
        """The session the current turn belongs to, or ``None`` outside a turn.

        The turn binding used to be one attribute on the app; it is per-task
        now so concurrent turns cannot collide. This keeps the old name working
        as the *current* turn's session, for callers that read or set it
        directly.
        """
        turn = _TURN_CONTEXT.get()
        return turn.session if turn is not None else None

    @_pinned_turn_session.setter
    def _pinned_turn_session(self, value: Any) -> None:
        turn = _TURN_CONTEXT.get()
        if turn is None:
            turn = _TurnContext(value)
            _TURN_CONTEXT.set(turn)
        else:
            turn.session = value

    def _current_turn_session(self) -> Any:
        """The session the calling task's turn belongs to.

        Used to decide whether an incoming message should steer the running
        turn (same conversation) or start its own (different one).
        """
        turn = _TURN_CONTEXT.get()
        if turn is not None and turn.session is not None:
            return turn.session
        return self.ryu.sessions.active

    def _record_session(self, session: Any | None = None) -> Any:
        """Session a new scrollback record belongs to.

        Explicit *session* wins; otherwise the turn's pinned session during a
        turn, else whatever is active. This is what keeps a mid-turn navigation
        from filing the reply under the wrong project.
        """
        if session is not None:
            return session
        turn = _TURN_CONTEXT.get()
        if turn is not None:
            return turn.session
        return self.ryu.sessions.active

    def _turn_context(self) -> _TurnContext:
        """The current turn's context, created on demand outside a turn.

        One accessor for every per-turn read, so a call made outside a turn
        (an idle repaint, a slash command) gets a context scoped to whatever is
        active rather than a ``None`` every caller has to guard.
        """
        turn = _TURN_CONTEXT.get()
        if turn is None:
            turn = _TurnContext(self.ryu.sessions.active if self.ryu else None)
            _TURN_CONTEXT.set(turn)
        return turn

    def _stream(self) -> _StreamState:
        """This turn's render buffer, created on first use.

        Keyed by the turn's session: with two projects streaming at once, one
        shared buffer painted project B's tokens into project A's block.
        """
        turn = _TURN_CONTEXT.get()
        key = turn.key if turn is not None else ""
        state = self._streams.get(key)
        if state is None:
            state = _StreamState()
            self._streams[key] = state
        return state

    def _records_for(self, session: Any | None = None) -> list:
        """Scrollback record list for *session* (lazily created)."""
        sess = self._record_session(session)
        if not isinstance(sess.scrollback, list):
            sess.scrollback = []
        return sess.scrollback

    def _paint_target(self, session: Any | None = None):
        """The pane to mount into, or None when it is showing another session."""
        sess = self._record_session(session)
        if sess is not self.ryu.sessions.active:
            return None
        try:
            return self.query_one("#conversation", ConversationPane)
        except Exception:
            return None

    #: Cap on *mounted* conversation widgets. Scrollback itself is the durable
    #: archive and is never trimmed -- but every record is also a live widget,
    #: and Textual walks every mounted widget on every relayout, which happens
    #: on every scroll step AND on every keystroke. Measured: ~0.4ms of typing
    #: latency per live block, ~1.5ms of scroll per 100 blocks. Past the cap the
    #: oldest widgets are unmounted; their records stay for the archive and for
    #: a rebuild.
    _MAX_MOUNTED_BLOCKS = 200

    def _record(self, rec: dict, *, session: Any | None = None) -> None:
        """Append a scrollback record, unmounting the oldest beyond the cap."""
        self._records_for(session).append(rec)
        pane = self._paint_target(session)
        if pane is None:
            return
        stream = self._stream().block
        mounted = len(pane.children)
        if mounted <= self._MAX_MOUNTED_BLOCKS:
            return
        for child in list(pane.children)[: mounted - self._MAX_MOUNTED_BLOCKS]:
            if child is not stream:
                child.remove()

    def _add_message(self, content: str, role: str, *, session: Any | None = None) -> None:
        pane = self._paint_target(session)
        if pane is not None:
            block = MessageBlock(content, role)
            block.border_title = "user" if role == "user" else "assistant"
            pane.mount(block)
        self._record({"kind": "message", "content": content, "role": role}, session=session)
        if not self._processing:
            self.query_one("#user-input", ChatInput).focus()

    def _begin_stream(self) -> MessageBlock:
        """Mount an empty assistant block to receive streamed text.

        Deliberately NOT recorded in scrollback here -- ``_end_stream``
        records the final text once. Appending per token would write
        hundreds of partial duplicates into the persisted transcript.
        """
        block = MessageBlock("", "assistant")
        block.border_title = "assistant"
        # Only mount when the pane is showing this turn's conversation. The
        # block is still created so buffering and the final scrollback record
        # work unchanged; it simply has no widget to paint into.
        pane = self._paint_target()
        if pane is not None:
            pane.mount(block)
        state = self._stream()
        state.block = block
        state.text = ""
        state.dirty = False
        state.rendered = ""
        self._start_stream_timer()
        return block

    #: Repaint interval for streamed text. ~16fps -- fast enough to read as
    #: continuous, slow enough that a fast backend cannot force one full
    #: re-wrap + pane relayout per token.
    _STREAM_FLUSH_INTERVAL = 0.06

    #: Repaint interval tiers, keyed on how much text is buffered. A flush is
    #: O(rows): the pane is height:auto, so every repaint relayouts the whole
    #: conversation and the terminal redraws the region. At 60ms that is fine
    #: for a paragraph and slow for a 40KB reply, where a repaint lands right on
    #: the edge of a frame. Backing off as the text grows keeps long replies
    #: smooth instead of progressively worse; ``_end_stream`` refreshes once
    #: more at the end either way.
    _STREAM_FLUSH_TIERS = ((2_000, 0.06), (8_000, 0.10), (32_000, 0.18))
    _STREAM_FLUSH_SLOWEST = 0.30

    def _stream_interval_for(self, buffered: int) -> float:
        """Repaint interval appropriate to *buffered* characters of text."""
        for limit, interval in self._STREAM_FLUSH_TIERS:
            if buffered < limit:
                return interval
        return self._STREAM_FLUSH_SLOWEST

    def _start_stream_timer(self) -> None:
        self._stop_stream_timer()
        try:
            self._stream_timer_interval = self._STREAM_FLUSH_INTERVAL
            self._stream_timer = self.set_interval(
                self._stream_timer_interval, self._flush_stream
            )
        except Exception:
            self._stream_timer = None

    def _stop_stream_timer(self) -> None:
        timer = getattr(self, "_stream_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        self._stream_timer = None
        self._stream_timer_interval = self._STREAM_FLUSH_INTERVAL

    def _retune_stream_timer(self, buffered: int) -> None:
        """Re-arm the flush timer if the buffered size calls for another tier.

        Only re-arms on a tier *change*, so the common case costs one comparison
        rather than a timer restart every tick. Restarting is safe: any text
        still buffered is picked up by the next flush and by the final paint in
        :meth:`_end_stream`.
        """
        want = self._stream_interval_for(buffered)
        if want == getattr(self, "_stream_timer_interval", None):
            return
        old = getattr(self, "_stream_timer", None)
        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
        try:
            self._stream_timer_interval = want
            self._stream_timer = self.set_interval(want, self._flush_stream)
        except Exception:
            pass

    # Compatibility view of the *current* turn's stream buffer. The buffers are
    # per-turn now, but "the stream" is singular for any caller outside a turn
    # (and for the tests), so these read and write the active one.

    @property
    def _stream_text(self) -> str:
        return self._stream().text

    @_stream_text.setter
    def _stream_text(self, value: str) -> None:
        self._stream().text = value

    @property
    def _stream_block(self) -> Any:
        return self._stream().block

    @_stream_block.setter
    def _stream_block(self, value: Any) -> None:
        self._stream().block = value

    @property
    def _stream_dirty(self) -> bool:
        return self._stream().dirty

    @_stream_dirty.setter
    def _stream_dirty(self, value: bool) -> None:
        self._stream().dirty = value

    @property
    def _stream_rendered(self) -> str:
        return self._stream().rendered

    @_stream_rendered.setter
    def _stream_rendered(self, value: str) -> None:
        self._stream().rendered = value

    def _append_stream(self, chunk: str, state: _StreamState | None = None) -> None:
        """Buffer a token chunk for the active streaming block.

        Called from the API worker thread via ``call_from_thread``; safe to
        invoke after the block is gone (a context clear can unmount it).

        Deliberately does NOT touch the widget. Rendering per token meant a
        document rebuild plus a relayout per token; because MessageBlock is
        ``height: auto``, that forced ``get_content_height`` and relaid out the
        whole ConversationPane every token -- the pane collapsed and
        re-expanded each time, which is what produced the black flashing, and
        it got worse the longer the reply. The timer in
        :meth:`_start_stream_timer` coalesces those repaints instead.
        """
        # Guard on the block EXISTING, not on it being mounted. A token can
        # arrive in the window between pane.mount(block) and the mount actually
        # completing; the old `not block.is_mounted` guard DROPPED those tokens
        # outright, silently truncating the start of a reply. Buffering is
        # harmless -- _flush_stream re-checks is_mounted before painting, and
        # _end_stream does the final paint once the widget is live.
        state = state if state is not None else self._stream()
        if state.block is None:
            return
        state.text += chunk
        state.dirty = True

    def _flush_stream(self) -> None:
        """Paint every dirty stream, at most once per flush interval.

        Walks all streams rather than one: the timer belongs to the app, but
        the buffers belong to turns, and two projects can be streaming at once.
        """
        if not self._streams:
            return
        biggest = 0
        for state in list(self._streams.values()):
            if not state.dirty:
                continue
            block = state.block
            if block is None:
                state.dirty = False
                continue
            if not block.is_mounted:
                # Mount has not completed yet. Stay DIRTY and try again next tick --
                # clearing the flag here would strand everything buffered so far
                # until the next token happened to arrive (and forever, if that was
                # the last token).
                continue
            if state.text == state.rendered:
                state.dirty = False
                continue
            state.rendered = state.text
            state.dirty = False
            self._paint_stream(block, state.text)
            biggest = max(biggest, len(state.text))
        # Back off before the NEXT repaint is due: this one just proved how
        # expensive the work is at the current size.
        if biggest:
            self._retune_stream_timer(biggest)

    @staticmethod
    def _paint_stream(block: MessageBlock, text: str) -> None:
        """Show *text* in *block*, appending only what is new.

        ``load_text`` throws the document away and rebuilds it: new Document,
        new WrappedDocument, one full O(document) re-wrap, plus a cursor move
        back to the origin. At 60ms that is the single most expensive thing a
        streaming reply does, and it gets worse the longer the reply.

        Text only ever grows here, so the common case is an ``insert`` at the
        end, which Textual resolves through ``wrap_range`` on just the new
        lines. Identical pixels, a small fraction of the work.
        """
        rendered = block.text
        if text == rendered:
            return
        if text.startswith(rendered):
            block.insert(text[len(rendered) :], location=block.document.end)
        else:
            block.load_text(text)
        block.refresh(layout=True)

    def _end_stream(self) -> str:
        """Finalise the streaming block and record it in scrollback once.

        Stops the coalescing timer and does ONE final paint. The final paint is
        mandatory: tokens that arrived inside the last flush interval are still
        buffered, so skipping it would silently truncate the reply on screen.
        """
        state = self._stream()
        block, text = state.block, state.text
        if block is not None and block.is_mounted and text and text != state.rendered:
            self._paint_stream(block, text)
        state.block = None
        state.text = ""
        state.rendered = ""
        state.dirty = False
        # Only stand the timer down once NOTHING is streaming: a second
        # project's turn is still repainting through this same timer.
        if not any(s.dirty or s.block is not None for s in self._streams.values()):
            self._stop_stream_timer()
        if block is None:
            return text
        if not text:
            if block.is_mounted:
                block.remove()
            return text
        self._record({"kind": "message", "content": text, "role": "assistant"})
        return text

    def _add_summary_card(self, content: str, title: str = "complete", *, session: Any | None = None) -> None:
        """Mount a green summary card — used for task_complete and finish."""
        pane = self._paint_target(session)
        if pane is not None:
            card = SummaryCard(content)
            card.border_title = title
            pane.mount(card)
        self._record({"kind": "summary", "content": content, "title": title}, session=session)

    def _add_context_divider(self, label: str, *, session: Any | None = None) -> None:
        """Mark a context boundary in the scrollback instead of wiping it."""
        pane = self._paint_target(session)
        if pane is not None:
            divider = Static(f"──────── {label} ────────", markup=False)
            divider.add_class("context-divider")
            pane.mount(divider)
        self._record({"kind": "divider", "label": label}, session=session)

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
        block = ToolBlock(tool_name, output, full_command=full_command)
        pane = self._paint_target()
        if pane is not None:
            pane.mount(block)
        rec = {
            "kind": "tool",
            "tool_name": tool_name,
            "output": output,
            "full_command": full_command,
        }
        self._record(rec)
        block._record = rec
        if output is None:
            turn = _TURN_CONTEXT.get()
            if turn is not None:
                turn.open_tools.append(block)
        return block

    def _close_open_tools(self, turn: _TurnContext) -> None:
        """Give every still-pending tool block of *turn* a terminal state."""
        for block in turn.open_tools:
            if block.output is None:
                self._update_tool(block, "(not run — turn ended before this call completed)")
        turn.open_tools.clear()

    def _update_tool(self, block: ToolBlock, output: str) -> None:
        # Always update the block, mounted or not. Gating on ``is_mounted`` lost
        # every result that arrived before Textual finished the (async) mount,
        # leaving the block stuck on "running...". An unmounted block (user
        # navigated away) is harmless to update; the record below replays it.
        block.update_output(output)
        rec = getattr(block, "_record", None)
        if rec is None:
            return
        rec["output"] = output
        # Switching sessions mid-turn rebuilds the pane from records, so the
        # block on screen is a *replica* of ``block``, not ``block`` itself.
        # Update every live replica bound to the same record, or the visible
        # one reads "running..." until the next full rebuild.
        try:
            pane = self.query_one("#conversation", ConversationPane)
        except Exception:
            return
        for child in pane.children:
            if child is not block and isinstance(child, ToolBlock) and getattr(child, "_record", None) is rec:
                child.update_output(output)

    def _persist_scrollback(self, background: bool = False) -> None:
        """Archive the active conversation (best-effort, never disturbs the UI).

        Writes through :class:`ConversationStore`, so the periodic autosave and
        an explicit `/conversations save` update the *same* archive entry rather
        than accumulating duplicates.

        ``background=True`` (the 30s timer) encodes and writes off the event
        loop and skips an unchanged conversation: at 4k messages the save is
        ~180ms, a visible freeze every 30s. Exit and the picker save inline,
        because what follows them needs the archive written.
        """
        if self.ryu is None:
            return
        if not background:
            try:
                self.ryu.save_conversation()
            except Exception:
                pass
            return
        if self._persisting:
            return
        try:
            sess = self.ryu.sessions.active
            mark = (id(sess), len(self.ryu.messages), len(sess.scrollback or []))
            if mark == self._persisted_mark:
                return
            save = self.ryu.conversation_saver()
        except Exception:
            return
        self._persisting = True

        def run() -> None:
            try:
                if save():
                    self._persisted_mark = mark
            except Exception as exc:
                logging.getLogger("ryu").exception("autosave failed")
                if not self._autosave_warned:
                    self._autosave_warned = True
                    try:
                        self.call_from_thread(
                            self._add_message,
                            f"Autosave failed ({type(exc).__name__}: {exc}); conversation may not be archived. "
                            "See the ryu log.",
                            "assistant",
                        )
                    except Exception:
                        pass
            finally:
                self._persisting = False

        ctx = contextvars.copy_context()
        threading.Thread(target=ctx.run, args=(run,), daemon=True, name="ryu-autosave").start()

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
                    f"Previous history archived as conversation {conv_id} — alt+c to browse.",
                    timeout=6.0,
                )
        except Exception:
            pass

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

    #: Records mounted synchronously when a conversation is rebuilt; the rest of
    #: the ``_MAX_MOUNTED_BLOCKS`` window is backfilled above them in chunks.
    _REBUILD_EAGER = 12
    _REBUILD_CHUNK = 6

    @staticmethod
    def _widget_for(rec: dict) -> Any | None:
        kind = rec.get("kind")
        if kind == "message":
            block = MessageBlock(rec["content"], rec["role"])
            block.border_title = "user" if rec["role"] == "user" else "assistant"
            return block
        if kind == "summary":
            card = SummaryCard(rec["content"])
            card.border_title = rec.get("title", "complete")
            return card
        if kind == "divider":
            divider = Static(f"──────── {rec['label']} ────────", markup=False)
            divider.add_class("context-divider")
            return divider
        if kind == "tool":
            block = ToolBlock(rec["tool_name"], rec.get("output"), full_command=rec.get("full_command"))
            block._record = rec
            return block
        return None

    @staticmethod
    def _reuse_key(rec: dict) -> tuple | None:
        """Pool bucket for *rec*; ``None`` means always build fresh.

        Tool blocks compose collapsibles from their record, so they are never
        re-pointed. Messages are bucketed by role so a reused block never
        changes CSS class (a class change re-runs the stylesheet on it).
        """
        kind = rec.get("kind")
        if kind == "message":
            return ("message", rec.get("role"))
        if kind in ("summary", "divider"):
            return (kind,)
        return None

    @staticmethod
    def _widget_key(widget: Any) -> tuple | None:
        if type(widget) is MessageBlock:
            return ("message", getattr(widget, "role", None))
        if type(widget) is SummaryCard:
            return ("summary",)
        if type(widget) is Static and widget.has_class("context-divider"):
            return ("divider",)
        return None

    @staticmethod
    def _repoint(widget: Any, rec: dict) -> None:
        """Show *rec* in a reused widget, resetting every field a record sets."""
        kind = rec["kind"]
        if kind == "divider":
            widget.update(f"──────── {rec['label']} ────────")
            return
        if kind == "message":
            widget.border_title = "user" if rec["role"] == "user" else "assistant"
        else:
            widget.border_title = rec.get("title", "complete")
        widget._wrap_cache_key = None
        if widget.text != rec["content"]:
            widget.load_text(rec["content"])
        else:
            widget.move_cursor((0, 0))
        widget.refresh(layout=True)

    def _rebuild_conversation(self) -> None:
        """Tear down the conversation pane and replay the newest records.

        Only the newest ``_REBUILD_EAGER`` records — what is on screen — mount
        now. Older ones are prepended a chunk at a time when the user scrolls
        near the top (or while the pane cannot yet scroll). Backfilling the
        whole window on a timer cost a full relayout per chunk (~30 per
        switch) and left ~200 widgets for the next switch to tear down, whose
        garbage surfaced as 200-400ms gen-2 GC stalls. A newer rebuild bumps
        the generation and strands any backlog still pending.
        """
        pane = self.query_one("#conversation", ConversationPane)
        self._rebuild_gen = getattr(self, "_rebuild_gen", 0) + 1
        self._backfill_inflight = False
        window = self._scrollback()[-self._MAX_MOUNTED_BLOCKS :]
        older, recent = window[: -self._REBUILD_EAGER], window[-self._REBUILD_EAGER :]
        self._backlog = older
        self._reuse_children(pane, recent)
        pane.anchor()
        if older:
            self.set_timer(0.05, lambda gen=self._rebuild_gen: self._fill_viewport(gen))

    def _reuse_children(self, pane: ConversationPane, recent: list) -> None:
        """Make *pane* show exactly *recent*, re-pointing mounted widgets of the same kind.

        Constructing and mounting 12 blocks (TextArea init, register, CSS) was
        ~48ms of every switch and the discarded widgets were the cyclic garbage
        behind gen-2 GC pauses. A live stream block is never reused: its turn
        still paints into it while it is mounted.
        """
        streaming = {id(s.block) for s in self._streams.values() if s.block is not None}
        pool: dict[tuple, list] = {}
        for child in pane.children:
            key = self._widget_key(child)
            if key is not None and id(child) not in streaming:
                pool.setdefault(key, []).append(child)
        widgets = []
        for rec in recent:
            key = self._reuse_key(rec)
            bucket = pool.get(key) if key is not None else None
            if bucket:
                widget = bucket.pop(0)
                self._repoint(widget, rec)
            else:
                widget = self._widget_for(rec)
            if widget is not None:
                widgets.append(widget)
        keep = {id(w) for w in widgets}
        stale = [c for c in pane.children if id(c) not in keep]
        if stale:
            pane.remove_children(stale)
        prev = None
        for widget in widgets:
            if widget.parent is pane:
                if prev is None:
                    pane.move_child(widget, before=0)
                else:
                    pane.move_child(widget, after=prev)
            elif prev is None:
                pane.mount(widget, before=0) if pane.children else pane.mount(widget)
            else:
                pane.mount(widget, after=prev)
            prev = widget

    def _fill_viewport(self, gen: int) -> None:
        """Backfill a chunk per laid-out frame only while the pane cannot scroll yet."""
        if gen != getattr(self, "_rebuild_gen", 0) or not getattr(self, "_backlog", None):
            return
        try:
            pane = self.query_one("#conversation", ConversationPane)
        except Exception:
            return
        if pane.max_scroll_y > pane.BACKFILL_MARGIN:
            return
        self._backfill_conversation(gen, self._backlog)
        self.set_timer(0.05, lambda: self._fill_viewport(gen))

    def _backfill_on_scroll(self) -> None:
        """The user scrolled near the top: prepend the next older chunk."""
        if getattr(self, "_backfill_inflight", False) or not getattr(self, "_backlog", None):
            return
        self._backfill_conversation(self._rebuild_gen, self._backlog)

    def _backfill_conversation(self, gen: int, pending: list) -> None:
        """Prepend the newest chunk of *pending*, keeping the view where it was."""
        if gen != getattr(self, "_rebuild_gen", 0) or not pending:
            return
        try:
            pane = self.query_one("#conversation", ConversationPane)
        except Exception:
            return
        rest, chunk = pending[: -self._REBUILD_CHUNK], pending[-self._REBUILD_CHUNK :]
        self._backlog = rest
        widgets = [w for w in map(self._widget_for, chunk) if w is not None]
        if not widgets:
            return
        scrollable = pane.max_scroll_y > pane.BACKFILL_MARGIN
        gap, before = pane.max_scroll_y - pane.scroll_y, pane.virtual_size.height
        if pane.children:
            pane.mount(*widgets, before=pane.children[0])
        else:
            pane.mount(*widgets)
        if not scrollable:
            return
        self._backfill_inflight = True

        def keep_place(tries: int = 20) -> None:
            if gen != self._rebuild_gen:
                return
            if pane.virtual_size.height == before and tries:
                self.set_timer(0.02, lambda: keep_place(tries - 1))
                return
            self._backfill_inflight = False
            pane.scroll_to(y=max(0, pane.max_scroll_y - gap), animate=False)

        self.call_after_refresh(keep_place)

    def _switch_session(self, session_id: str) -> None:
        """Make ``session_id`` the active session and swap the conversation view.

        The current session's scrollback is already kept up to date as records
        are appended, so switching is just: flip the active pointer, rebuild the
        pane from the new session's records, and refocus input.
        """
        if session_id == self.ryu.sessions.active_id:
            self._show_view("conversation")
            return
        # Allowed mid-turn: the in-flight turn is pinned to its own session, so
        # switching the *view* cannot misroute its output.
        if not self.ryu.sessions.switch(session_id):
            self.notify(f"No such session '{session_id}'", timeout=2.0)
            return
        self._after_session_swap()

    def _after_session_swap(self) -> None:
        """Bring the whole UI in line with the newly active session.

        One implementation for both ways the active session changes (picking a
        session, and switching project): every surface that reads the session's
        project has to be re-pointed, and a second copy of this sequence is a
        second place to forget one.
        """
        self._show_view("conversation")
        self._rebuild_conversation()
        sess = self.ryu.sessions.active
        if not self._scrollback():
            # Explicit session: a swap can happen mid-turn now, and the pinned
            # turn owns the record list. Without this the placeholder would be
            # filed under the project we are leaving.
            self._add_message(
                f"[session '{sess.name}' — fresh context. Type to begin.]",
                "assistant",
                session=sess,
            )
        self._update_status()
        self._refresh_panels()
        self._repoint_file_tree()
        self.query_one("#user-input", ChatInput).focus()

    def _spawn_session(self, name: str | None = None, project_root: str | None = None) -> None:
        """Create a new interactive session and switch focus to it."""
        # Allowed mid-turn: the running turn stays pinned to the session it
        # began in, so spawning and moving to a new one leaves it intact.
        sess = self.ryu.new_session(name=name, project_root=project_root)
        self._switch_session(sess.id)
        where = f" in {sess.project_root}" if sess.project_root else ""
        self.notify(f"New session '{sess.name}' (id {sess.id}){where}", timeout=2.0)

    def _do_restart(self) -> None:
        """Re-exec the current process to pick up newly installed code."""
        self.exit()
        os.execv(sys.executable, [sys.executable] + sys.argv)

    def _set_processing(self, active: bool) -> None:
        """Mark a turn as started/finished, ref-counted across concurrent turns.

        A boolean was correct while exactly one turn could run. With two
        projects in flight, the first turn to finish cleared the flag and the
        UI advertised "idle" while work was still going.
        """
        self._active_turns = max(0, self._active_turns + (1 if active else -1))
        self._processing = self._active_turns > 0
        self._update_status()
        input_widget = self.query_one("#user-input", ChatInput)
        if active:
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

        if self._waiting_for_input:
            self._input_response = text
            input_widget.text = ""
            if self._input_event:
                self._input_event.set()
            return

        if not text:
            return

        input_widget.text = ""
        await self._route_submitted_text(text)

    async def _route_submitted_text(self, text: str) -> None:
        """Send one submitted line to whatever owns it.

        Order is the whole point. This used to steer first and dispatch
        second, so *any* line typed while a turn was in flight was folded into
        that turn as "USER STEERING" prose -- including slash commands, which
        the model cannot execute. `/start ven` typed from the orchestration
        window while a peer worked was delivered as text and nothing started.

        So: commands are never steering (they are addressed to ryu, not the
        model); text written into the orchestration window is the
        orchestrator's business even mid-turn; only plain prose meant for the
        project already running is steering.
        """
        if text.startswith("/"):
            await self._route_slash_command(text)
            return

        # Steering is for the conversation that is actually working. Text for a
        # *different*, idle project starts its own turn — turns are per-task now,
        # so that runs concurrently instead of queueing. Checking
        # ``_processing`` alone sent the prompt to the idle project's steering
        # queue, where it sat until that project was next asked something.
        sess = self.ryu.sessions.active
        sid = str(getattr(sess, "id", ""))
        if self._processing and (not self._turns_in_flight or sid in self._turns_in_flight):
            self._steer(text)
            return

        self._add_message(text, "user")
        self._update_status()

        self._process_message(text)

    async def _route_slash_command(self, text: str) -> None:
        """Dispatch a slash command, front-end-owned ones first.

        `/session`, `/conversations`, `/orchestrate` and the project movers
        change what the UI is showing, so the front-end has to drive them.
        Everything else delegates to core through ``_process_slash_command`` --
        which is itself a turn-group worker, so it must not be launched while
        another turn is running.
        """
        from ryu_ai import commands as _cmdreg

        _res = _cmdreg.resolve(text)
        if _res.ok and _res.command.name == "session":
            self._add_message(text, "user")
            self._handle_session_command("/session " + _res.arg)
            return
        if _res.ok and _res.command.name == "conversations":
            self._add_message(text, "user")
            self._handle_conversation_command(_res.arg)
            return
        if _res.ok and _res.command.name == "orchestrate":
            self._add_message(text, "user")
            self._handle_orchestrate_command(_res.arg)
            return
        if _res.ok and _res.command.name in ("open", "goto", "start", "close"):
            # These three change which project the terminal is on. The
            # front-end owns the view swap and the turn machinery, so core
            # cannot drive them -- same rule as /session and /orchestrate.
            # `/start` refuses on its own when a turn is running; the others
            # are safe mid-turn because the running turn is pinned.
            self._add_message(text, "user")
            self._handle_project_command(_res.command.name, _res.arg)
            return
        if self._processing:
            # A command that needs no turn is a render of facts ryu already
            # holds (`/help` reads the registry table). Refusing it while a
            # turn runs, or queueing it, told the operator "a turn is running"
            # for a question that never needed one. Answer it inline: the
            # command is cheap by declaration, and the exclusive turn worker is
            # deliberately NOT used here because entering it would cancel the
            # live turn.
            if _res.ok and not _res.command.needs_turn:
                self._add_message(text, "user")
                try:
                    result = self.ryu.handle_slash_command(text)
                except Exception as e:  # noqa: BLE001 - a bad render must not kill the turn
                    result = f"Command error: {e}"
                if result:
                    self._add_message(result, "assistant")
                self._update_status()
                return
            # Scoped to THIS project. A turn running in another project is not a
            # reason to refuse work here — turns are per-task, and the fleet
            # pane is most useful precisely when peers are busy. Only this
            # project's own turn (or its own running command) defers it.
            sid = str(getattr(self.ryu.sessions.active, "id", ""))
            busy_here = sid in self._turns_in_flight or sid in self._commands_in_flight
            if busy_here:
                # Dropping it in the steering queue would hand the model prose it
                # has no way to run, and silently losing the command is worse than
                # saying so.
                self.notify("A turn is running — commands are accepted when it finishes.", timeout=3.0)
                return
        self._add_message(text, "user")
        self._process_slash_command(text)

    #: NON-exclusive, and never on a group that cancels turns. This worker used
    #: to be ``exclusive=True, group="turn"``, which put commands and turns in
    #: one cancellation group: running a command while a turn was live cancelled
    #: the turn. That is why every command had to be refused mid-turn, which is
    #: why `/help` answered "a turn is running". Scoping is per PROJECT instead:
    #: ``_commands_in_flight`` refuses a second command for the *same* session
    #: only, and a turn in another project no longer blocks this one.
    @work(exclusive=False, group="turn")
    async def _process_slash_command(self, text: str) -> None:
        """Process a slash command asynchronously to keep TUI responsive."""
        sid = str(getattr(self.ryu.sessions.active, "id", ""))
        self._commands_in_flight.add(sid)
        self._set_processing(True)
        try:

            def _progress(msg: str) -> None:
                self.app.call_from_thread(self._add_message, f"[progress] {msg}", "assistant")
                self.app.call_from_thread(self._update_status)

            result = await asyncio.to_thread(self.ryu.handle_slash_command, text, progress_callback=_progress)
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
            self._commands_in_flight.discard(sid)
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

    def _handle_project_command(self, name: str, arg: str) -> None:
        """Front-end handler for `/open`, `/goto` and `/start`.

        All three end by moving the *session*, which means the conversation pane,
        status bar, file tree and project list are looking at the wrong project
        until :meth:`_after_session_swap` runs. `/start` additionally kicks off a
        turn -- that is what makes it "start", rather than a goto that leaves a
        task file behind and nothing running.
        """
        if self.ryu is None:
            return
        if name == "close":
            before = self.ryu.sessions.active_id
            ok, detail = self.ryu.close_project(arg)
            if not ok:
                self.notify(detail, severity="error", timeout=4.0)
                self._add_message(f"Error: {detail}", "assistant")
                return
            if self.ryu.sessions.active_id != before:
                self._project_path = None
                self._after_session_swap()
            self._add_message(detail, "assistant")
            self._refresh_projects()
            return
        if name == "open":
            if not arg.strip():
                self._add_message(
                    f"Usage: /open <path|name>  ·  unknown names are created under "
                    f"{self.ryu.workspace_root()}",
                    "assistant",
                )
                return
            self._add_message(self.ryu._cmd_open(arg), "assistant")
            self._refresh_projects()
            return

        if name == "goto":
            if not arg.strip():
                self._add_message(
                    f"Usage: /goto <path|name>  ·  unknown names are created under "
                    f"{self.ryu.workspace_root()}",
                    "assistant",
                )
                return
            ok, detail = self.ryu.goto_project(arg)
            if not ok:
                self.notify(detail, severity="error", timeout=4.0)
                self._add_message(f"Error: {detail}", "assistant")
                return
            self._project_path = None
            self._after_session_swap()
            self._add_message(detail, "assistant")
            self._refresh_projects()
            return

        # /start — go there, record the goal, then actually run it. The
        # navigation below is safe mid-turn (the running turn is pinned to its
        # own session), so it always happens; only the turn /start would BEGIN
        # has to wait, because the worker group is exclusive and it would cancel
        # or race the turn already in flight. Queueing it beats refusing: the
        # user asked for the project to be put to work, and it still will be.
        words = arg.strip().split(None, 1)
        if not words:
            self._add_message(
                f"Usage: /start <path|name> [goal]  ·  unknown names are created under "
                f"{self.ryu.workspace_root()}",
                "assistant",
            )
            return
        target = words[0]
        goal = words[1].strip() if len(words) > 1 else ""
        ok, detail = self.ryu.start_project(target, goal)
        if not ok:
            self.notify(detail, severity="error", timeout=4.0)
            self._add_message(f"Error: {detail}", "assistant")
            return
        self._project_path = None
        self._after_session_swap()
        self._add_message(detail, "assistant")
        self._refresh_projects()

        kickoff = self.ryu.kickoff_prompt(self._project_root(), goal)
        if not kickoff:
            self.notify(detail.splitlines()[-1], timeout=3.0)
            return
        # Runs CONCURRENTLY with any turn already in flight. The turn binding is
        # per-task, so this project's tools, context and stream land in its own
        # conversation while the other turn keeps going. Queueing it was a
        # workaround for the single-slot state this refactor removed.
        self._add_message(kickoff, "user", session=self.ryu.sessions.active)
        self._update_status()
        self._process_message(kickoff)

    def _check_watches(self) -> None:
        """Timer tick: report transitions for projects a `/start` set working.

        Deliberately silent when nothing changed. A check-in that repeats "still
        idle" every few seconds trains people to ignore it, which is worse than
        having none.

        Each note is addressed to the party that can act on it — the
        orchestrator, via :meth:`_note_to_project`. ``poll_watch`` returns
        ``(root, message)`` pairs precisely so the caller can route them;
        dropping the root and painting into the active conversation put a note
        about project B into project A's transcript, where it read as a
        statement about the wrong project.
        """
        if self.ryu is None:
            return
        try:
            notes = self.ryu.poll_watch()
        except Exception:
            return
        for root, text in notes:
            self._note_to_project(root, text)
        if notes:
            self._update_status()

    def _note_to_project(self, root: str, text: str) -> None:
        """Deliver a project check-in to the party that can act on it.

        A check-in says a project stalled, ticked over, or finished. Its audience
        is the **orchestrator**, which decides what to do about it — not the
        project itself, whose transcript is the wrong place for "your work has
        stalled", and emphatically not whichever conversation happened to be
        on screen. Painting into the active session is what surfaced one note in
        two unrelated projects at once.

        So: record it durably as a loop event (the orchestration window always
        shows it), and additionally speak it into the orchestrator's transcript
        when one is open. With no orchestrator session there is nobody to tell,
        and saying nothing is correct.
        """
        try:
            self.ryu.tool_executor.fleet.note("check_in", root, text)
        except Exception:
            pass
        try:
            sess = self.ryu.orchestrator_session()
        except Exception:
            sess = None
        if sess is None:
            return
        show = Path(root).name or root
        self._add_message(f"[check-in] {show}: {text}", "assistant", session=sess)

    def _drain_job_notice(self) -> str:
        """Take the background-job completions queued for the leader, or ''.

        Called from the turn loop so a job that finished during the round is
        delivered in the next request. Scoped to the leader's owner (None) and
        to the turn's own session: a subagent's jobs belong to that subagent's
        own loop, and another project's jobs belong to that project's turn.
        """
        executor = getattr(self.ryu, "tool_executor", None) if self.ryu else None
        drain = getattr(executor, "drain_job_completions", None)
        if drain is None:
            return ""
        try:
            done = drain(None, self._current_turn_session().id)
        except Exception:
            return ""
        if not done:
            return ""
        return "\n\n".join(item["text"] for item in done)

    def _check_jobs(self) -> None:
        """Timer tick: hand a finished job's result to the project that spawned it.

        A completion is an event, not something to poll for. If the spawning
        session has a turn in flight, that turn drains it at its next tool
        round; otherwise the result STARTS a turn there, so the model reacts to
        it without anyone asking — the reason it is told never to call `job` to
        wait. Subagent-owned jobs are left to the subagent's own loop.
        """
        if self.ryu is None:
            return
        executor = getattr(self.ryu, "tool_executor", None)
        peek = getattr(executor, "peek_job_completions", None)
        if peek is None:
            return
        try:
            queued = [item for item in peek() if item.get("owner") is None]
        except Exception:
            return
        tags = {str(item.get("session") or "") for item in queued}
        for tag in tags:
            owner = self._session_by_id(tag) if tag else self.ryu.sessions.active
            if owner is None:
                # Its project was closed while the job ran; no turn can ever
                # claim it, so take it out of the queue and say so once.
                done = executor.drain_job_completions(None, tag)
                for item in done:
                    head = item["text"].splitlines()[0] if item["text"] else "job finished"
                    self.notify(f"closed session {tag}: {head}", timeout=5.0)
                continue
            if str(owner.id) in self._turns_in_flight:
                continue
            done = executor.drain_job_completions(None, str(owner.id))
            if not done:
                continue
            text = "\n\n".join(item["text"] for item in done)
            self._add_message(text, "assistant", session=owner)
            if owner is not self.ryu.sessions.active:
                self.notify(f"{owner.name}: {text.splitlines()[0]}", timeout=5.0)
            self._process_message(text, session=owner)

    def _session_by_id(self, session_id: Any) -> Any | None:
        """The session with this id, or None when it is unknown/closed."""
        if not session_id or self.ryu is None:
            return None
        try:
            return self.ryu.sessions.get(str(session_id))
        except Exception:
            return None

    def _handle_orchestrate_command(self, arg: str) -> None:
        """Front-end `/orchestrate [message]`: go to the orchestrator, then talk to it.

        One verb, no subcommands. The orchestrator lives in its own virtual
        project (``~/.ryu/orchestration``); switching there is a view act as
        well as a session act, so the front-end drives it. Trailing text is the
        first message to the orchestrator and starts (or steers) its turn.
        """
        if self.ryu is None:
            return
        ok, message, sess = self.ryu.enter_orchestration_space()
        if not ok:
            self.notify(message, severity="error", timeout=5.0)
            self._add_message(f"Error: {message}", "assistant")
            return
        self._project_path = None
        self._after_session_swap()
        self._refresh_projects()
        text = arg.strip()
        if not text:
            self._add_message(message, "assistant", session=sess)
            return
        if str(sess.id) in self._turns_in_flight:
            self._steer(text)
            return
        self._add_message(text, "user", session=sess)
        self._update_status()
        self._process_message(text, session=sess)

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
            # ``new [name] [path]`` — a second word roots it at another project.
            bits = rest.split(None, 1)
            name = bits[0] if bits else None
            path = bits[1].strip() if len(bits) > 1 else None
            self._spawn_session(name=name, project_root=path)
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
                self._rebuild_conversation()
                self._update_status()
            self._refresh_panels()
            return
        if sub in ("rename", "mv"):
            self._add_message(self.ryu._cmd_session(f"rename {rest}"), "assistant")
            self._refresh_panels()
            return
        if sub in ("root", "cwd", "project"):
            # Delegated to core: it owns the root field and resets the
            # project-keyed caches. The TUI only has to re-render, since the
            # active session may have moved to another project.
            self._add_message(self.ryu._cmd_session(f"root {rest}"), "assistant")
            self._rebuild_conversation()
            self._update_status()
            self._refresh_panels()
            self._repoint_file_tree()
            return
        from ryu_ai import commands as _cmdreg

        self._add_message(_cmdreg.help_text("session"), "assistant")

    def action_open_conversations(self) -> None:
        """Alt+C / F2 — browse saved conversations and restore one."""
        if self.ryu is None:
            return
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
        order = [s["id"] for s in self.ryu.sessions.ordered()]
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
        state = self._stream()
        block = state.block
        if block is not None and block.is_mounted:
            block.remove()
        state.block = None
        state.text = ""
        state.rendered = ""
        state.dirty = False
        turn = _TURN_CONTEXT.get()
        if turn is not None:
            turn.streamed_text = False
        if not any(s.dirty or s.block is not None for s in self._streams.values()):
            self._stop_stream_timer()

    async def _auto_compact(self) -> None:
        """Run budget-triggered compaction off the event loop, then report it."""
        notes: list[str] = []
        changed = await asyncio.to_thread(self.ryu._maybe_auto_compact, notes.append)
        for note in notes:
            self._add_message(note, "assistant")
        if changed or notes:
            self._update_status()

    async def _send_round(self) -> dict[str, Any]:
        """Build the system IR once, stream one request, and record trace + cost."""
        from ryu_ai.policy import retry_observer

        self.ryu._ir_cache = self.ryu._system_prompt_ir()
        token = retry_observer.set(self.ryu._trace_retry)
        t0 = time.monotonic()
        try:
            augmented_system = self.ryu._build_system_blocks()
            self.ryu.fleet_phase("model")
            t0 = time.monotonic()
            resp = await self._send_streaming(augmented_system)
            self.ryu._trace_api(resp, time.monotonic() - t0)
            self.ryu._record_cost(resp)
            self.ryu._observe_prompt(resp, getattr(self, "_last_outgoing", None) or self.ryu.messages)
            return resp
        except Exception as exc:
            self.ryu._trace_api_error("API error", exc, time.monotonic() - t0)
            raise
        finally:
            retry_observer.reset(token)
            self.ryu._ir_cache = None

    async def _send_streaming(self, augmented_system: Any) -> dict[str, Any]:
        """Send one request, rendering assistant text as it arrives.

        Falls back transparently to a plain blocking send on backends whose
        ``supports_streaming()`` is False, so behaviour is unchanged there
        (the base ``stream_message`` would still work, but skipping the
        placeholder block avoids a pointless mount/unmount).
        """
        api = self.ryu.api
        msgs = self.ryu.messages_with_status()
        self._last_outgoing = msgs

        if not getattr(api, "supports_streaming", lambda: False)():
            send = getattr(self.ryu, "_send_message", None)
            if send is not None:
                return await asyncio.to_thread(send, msgs, augmented_system)
            return await asyncio.to_thread(api.send_message, msgs, augmented_system)

        self._begin_stream()
        state = self._stream()

        def on_token(chunk: str) -> None:
            # The state object travels with the callback. Resolving it inside
            # _append_stream would read the ContextVar on whatever thread/context
            # call_from_thread lands in, which is not the turn's.
            self.app.call_from_thread(self._append_stream, chunk, state)

        try:
            resp = await asyncio.to_thread(api.stream_message, msgs, augmented_system, None, on_token)
        except Exception as exc:
            self._discard_stream()
            # A stream that dies transiently can still be served by the
            # take that path when the choke point would actually fail over --
            # otherwise re-raise so the error surfaces unchanged.
            send = getattr(self.ryu, "_send_message", None)
            if send is not None and self.ryu._is_transient_error(exc) and self.ryu._free_failover_available():
                resp = await asyncio.to_thread(send, msgs, augmented_system)
            else:
                raise

        self._turn_context().streamed_text = bool(state.text)
        self._end_stream()
        return resp

    #: Worker group for turn execution. Turns are NOT exclusive within this
    #: group: two projects running at once is the point of the fleet pane, and
    #: an exclusive group made the second turn cancel the first. State that used
    #: to be a single slot on the app is now per-turn (see ``_TurnContext``).
    _TURN_GROUP = "turn"

    @work(exclusive=False, group="turn")
    async def _process_message(self, text: str, session: Any | None = None, claimed: bool = False) -> None:
        """Run one turn.

        ``session`` names the conversation the turn belongs to; it defaults to
        whatever is active. It is passed explicitly when the turn targets a
        project other than the one on screen (the orchestrator pane), so the
        reply lands in the right conversation even though the UI is showing
        another.

        ``claimed`` means the caller already owns the session's busy slot (a
        dispatch, or an inbox follow-up). Otherwise the turn claims it, and if
        another turn owns the conversation the text is queued to its inbox
        instead of starting a second loop over the same history.

        Everything this turn touches -- the pane it paints into, the project
        its tools run in, its streamed block -- is resolved from a binding made
        here and released in ``finally``. It used to be one set of attributes on
        the app, which is why concurrent turns were impossible and /start had
        to be queued behind a single exclusive worker.
        """
        turn = _TurnContext(session or self.ryu.sessions.active)
        if not claimed and not self.ryu.claim_session(turn.session, text):
            self.notify("A turn is already running in this conversation; message queued for it.", timeout=4.0)
            return
        _TURN_CONTEXT.set(turn)
        # Mirror the pin into core, where messages/context_mgr/project_root
        # live. Core keeps its own ContextVar (it is used headless too), so
        # this is the one hand-off between the two.
        self.ryu.bind_turn(turn.session)
        self._turns_in_flight.add(turn.key)
        busy_sid = str(getattr(turn.session, "id", "") or "")
        self.ryu.__dict__.setdefault("_busy_sessions", set()).add(busy_sid)
        self._set_processing(True)
        try:
            opening: list[dict[str, Any]] = [{"type": "text", "text": text}]
            # A job that finished while this session was idle is waiting.
            # Deliver it with the user's own message: a turn that just answers
            # a question makes no tool calls, so the end-of-round drain would
            # never fire and the result would sit unread.
            pending_job = self._drain_job_notice()
            if pending_job:
                opening.append({"type": "text", "text": pending_job})
            inbox = self.ryu._drain_inbox()
            if inbox:
                opening.append({"type": "text", "text": inbox})
            # An effort whose `end` never came pins its files for the rest of
            # the session. Swept before this prompt is appended so the newest
            # indexed turn is the work that just finished. The notice rides on
            # this message: silently dropping context the model believed was
            # protected is how it re-reads files it thought it still had.
            for closed in self.ryu.context_mgr.sweep_efforts(self.ryu.messages):
                opening.append({"type": "text", "text": closed.notice})
                self._add_message(closed.notice, "assistant")
            self.ryu.messages.append({"role": "user", "content": opening})

            await self._auto_compact()
            self.ryu.messages = self.ryu.context_mgr._sanitize_tool_pairs(self.ryu.messages)

            try:
                resp = await self._send_round()
            except Exception as e:
                self._discard_stream()
                self._add_message(f"API error: {str(e)}", "assistant")
                return

            await self._handle_response(resp, streamed=self._turn_context().streamed_text)
        except Exception as e:
            self._add_message(f"Internal error: {str(e)}", "assistant")
        finally:
            # Release the pin in the same breath as the processing flag, so the
            # UI starts following the live active session again. If the user
            # navigated away, the finished turn is already recorded in the
            # pinned session's scrollback and replays when they return.
            try:
                self._close_open_tools(turn)
            except Exception:
                pass
            try:
                self.ryu.fleet_phase("idle")
            except Exception:
                pass
            self.ryu.unbind_turn()
            _TURN_CONTEXT.set(None)
            self._turns_in_flight.discard(turn.key)
            self._set_processing(False)
            follow = ""
            try:
                self.ryu.flush_replies(turn.session)
                follow = self.ryu.take_inbox_followup(turn.session, release_sid=busy_sid)
            except Exception:
                self.ryu.__dict__.setdefault("_busy_sessions", set()).discard(busy_sid)
            self._note_turn_finished(turn.session)
            if follow:
                # Dispatches that arrived after this turn's last tool round
                # were never seen; their senders await a turn that answers them.
                self._add_message(follow, "user", session=turn.session)
                self._process_message(follow, session=turn.session, claimed=True)

    def _host_dispatched_turn(self, sess: Any, prompt: str, reply: Any) -> None:
        """Run a prompt another project dispatched here as a visible turn.

        ``Ryu.dispatch_local`` calls this from a tool worker thread. Running
        it through ``_process_message`` (rather than core's headless thread)
        paints the peer's turn into its own pane, so the user can watch and
        steer it, and its permission prompts reach the modal.
        """

        def start() -> None:
            self.ryu.expect_reply(sess, reply)
            self._add_message(prompt, "user", session=sess)
            self._process_message(prompt, session=sess, claimed=True)

        try:
            self.call_from_thread(start)
        except RuntimeError:
            start()

    def _note_turn_finished(self, sess: Any | None = None) -> None:
        """Record that a project's turn ended, so the loop is visible.

        This is the transition the orchestration window exists to show: the
        peer's turn is over and the next decision is the orchestrator's. It is
        filed as an *event*, never inferred from idleness — a peer goes idle
        after every turn, including one that only asked a question.
        """
        if self.ryu is None:
            return
        try:
            sess = sess or self.ryu.sessions.active
            ledger = self.ryu.tool_executor.fleet
            ledger.note(
                "turn_finished",
                str(self.ryu._session_root(sess)),
                f"{len(sess.messages)} msgs — awaiting direction",
            )
        except Exception:
            return

    # ── projects: sibling instances, one per project ──────────────────

    def _project_root(self) -> Path:
        """Project directory of the session the UI is *showing*, or the cwd.

        This terminal's *identity* stays the process cwd (``_project_name``,
        the registry, the presence file) — one process is one instance. What
        can vary per session is where its tools act, which is this.

        Read from the live active session, NOT ``ryu.project_root``: that
        follows the pinned turn while one is running, and the status bar, file
        tree and finder must describe the project you navigated to, not the one
        the turn is still working in.
        """
        if self.ryu is None:
            return Path.cwd()
        sessions = getattr(self.ryu, "sessions", None)
        sess = getattr(sessions, "active", None) if sessions is not None else None
        root = getattr(sess, "project_root", None) or getattr(sessions, "default_root", None)
        if not root:
            root = getattr(self.ryu, "project_root", None)
        return Path(root) if root is not None else Path.cwd()

    def _project_name(self) -> str:
        try:
            return str(self.ryu.config.project_name or self._boot_root.name) if self.ryu else self._boot_root.name
        except Exception:
            return self._boot_root.name

    def _start_registry(self) -> None:
        """Publish this instance and start serving sibling requests.

        A second ryu in the same project is a mistake but not a fatal one: it
        loses its control socket (``registry.error``) and keeps working, rather
        than refusing to open a terminal.
        """
        try:
            registry = InstanceRegistry(self._boot_root, name=self._project_name())
            registry.start(self._handle_ipc_request)
        except Exception as exc:  # noqa: BLE001 - registry is best-effort
            # Silent failure here reads to the user as "projects never work".
            self._instance_registry = None
            self.notify(
                f"Projects: could not start the control channel "
                f"({type(exc).__name__}: {exc}). This terminal is not dispatchable.",
                severity="warning",
                timeout=6.0,
            )
            return
        self._instance_registry = registry
        if registry.serving and self.ryu is not None:
            self.ryu.reply_socket = str(registry.socket)
        if registry.error and not registry.serving:
            self.notify(
                f"Projects: control channel unavailable ({registry.error}). "
                "This terminal is not dispatchable.",
                severity="warning",
                timeout=6.0,
            )
        self._refresh_projects()

    def on_unmount(self) -> None:
        if self._instance_registry is not None:
            try:
                self._instance_registry.stop()
            except Exception:
                pass
            self._instance_registry = None

    def _instance_status(self) -> dict[str, Any]:
        """Snapshot handed to a sibling asking `status`. Cheap on purpose."""
        out: dict[str, Any] = {"project": self._project_name(), "processing": bool(self._processing)}
        if self.ryu is not None:
            try:
                out["model"] = self.ryu.config.model
                out["session"] = self.ryu.sessions.active.name
                out["messages"] = len(self.ryu.messages)
                out["cwd"] = str(self._boot_root)
                # Active session memoises by message signature; counting afresh
                # here would run on every peer poll.
                out["tokens"] = self.ryu.sessions.active.display_tokens(self.ryu.api.count_tokens_estimate)
            except Exception:
                pass
        return out

    def _handle_ipc_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Serve one sibling request. Runs on the control server's thread.

        Nothing here touches widgets: UI work is handed to the app thread via
        ``call_from_thread``, which is the only safe crossing.
        """
        op = str(payload.get("op") or "status")
        if op == "status":
            return {"ok": True, **self._instance_status()}
        if op == "transcript":
            try:
                limit = max(1, int(payload.get("limit") or 40))
            except (TypeError, ValueError):
                limit = 40
            messages = self.ryu.messages if self.ryu is not None else []
            truncated = len(messages) > limit
            body = format_transcript(messages[-limit:]) if messages else ""
            if not body:
                body = "(no messages yet)"
            if truncated:
                body = f"… showing the last {limit} of {len(messages)} messages\n\n" + body
            return {"ok": True, "transcript": body, "messages": len(messages)}
        if op == "send":
            text = str(payload.get("text") or "").strip()
            if not text:
                return {"ok": False, "error": "empty prompt"}
            if self.ryu is None:
                return {"ok": False, "error": "instance has no backend"}
            reply_to = payload.get("reply_to") if isinstance(payload.get("reply_to"), dict) else None
            try:
                self.call_from_thread(self._dispatch_remote_prompt, text, reply_to)
            except Exception as exc:  # noqa: BLE001 - app thread may be gone
                return {"ok": False, "error": f"could not dispatch: {exc}"}
            return {"ok": True, "queued": True, "busy": bool(self._processing), "reports": bool(reply_to)}
        if op == "report":
            text = str(payload.get("text") or "").strip()
            if not text or self.ryu is None:
                return {"ok": False, "error": "empty report"}
            session = str(payload.get("session") or "")
            if session and self._session_by_id(session) is None:
                session = ""
            self.ryu.tool_executor.push_completion(text, session=session, label="project report")
            return {"ok": True}
        return {"ok": False, "error": f"unknown op {op!r}"}

    def _steer(self, text: str) -> None:
        """Fold *text* into the in-flight turn as steering input.

        Local submits and prompts dispatched from a sibling terminal both land
        here, so a remote prompt renders exactly like one typed in this
        terminal. Appending to the queue is what actually delivers it.

        **Scoped to the session that owns the running turn**, not to whatever
        the user happens to be looking at. With several projects open in one
        process those are routinely different — typing while project B works,
        from project A's conversation, used to file the receipt under A while
        the text was actually delivered to B's turn. Each "I told it X" then
        pointed at the wrong transcript, and the reader had no way to tell.
        """
        target = self._record_session()
        sid = getattr(target, "id", None)
        queue = self._steering_for(sid)
        queue.append(text)
        # The receipt goes where the text will be delivered.
        self._add_message(f"[steering] {text}", "user", session=target)

    def _steering_for(self, session_id: str | None) -> collections.deque[str]:
        """The steering queue for one session, created on demand."""
        key = session_id or ""
        queue = self._steering_queues.get(key)
        if queue is None:
            queue = collections.deque()
            self._steering_queues[key] = queue
        return queue

    def _take_steering(self, session_id: str | None) -> list[str]:
        """Drain steering queued for *session_id* only.

        Taking the whole queue delivered steers to whichever turn reached a
        tool boundary first, so a message meant for a still-running project
        could be consumed by an unrelated turn in another project.
        """
        queue = self._steering_queues.get(session_id or "")
        if not queue:
            return []
        taken = list(queue)
        queue.clear()
        return taken

    def _dispatch_remote_prompt(self, text: str, reply_to: dict[str, Any] | None = None) -> None:
        """Run a prompt another terminal sent us, as a normal turn.

        With *reply_to*, the turn's final message goes back to the sender as
        a ``[PROJECT REPORT]``, so an orchestrator driving separate terminals
        is woken by the result exactly as it is for in-process projects.
        """
        if self.ryu is None:
            return
        self._show_view("conversation")
        sess = self.ryu.sessions.active
        sid = str(getattr(sess, "id", ""))
        if reply_to:
            from ryu_ai.core import format_project_report
            from ryu_ai.projects import send_report

            name = self._project_name()
            root = self._project_root()

            def _report(body: str, stop: str = "done", cost: float | None = None) -> None:
                try:
                    hint = self.ryu.next_step_hint(root)
                except Exception:
                    hint = ""
                threading.Thread(
                    target=contextvars.copy_context().run,
                    args=(send_report, reply_to, format_project_report(name, body, stop, cost, hint)),
                    daemon=True,
                ).start()

            self.ryu.expect_reply(sess, _report)
        if self._processing and (not self._turns_in_flight or sid in self._turns_in_flight):
            # The conversation being addressed is the one working: fold it in as
            # steering. A turn running in a *different* project must not take
            # this prompt -- that is the same misroute as a local submit.
            self._steer(text)
            return
        self._add_message(text, "user")
        self._update_status()
        self._process_message(text)

    def _refresh_projects(self) -> None:
        """Kick a background discovery pass; rows update when it returns."""
        if self._discovering:
            return
        self._discovering = True
        self._discover_worker()

    @work(thread=True, group="projects-discover")
    def _discover_worker(self) -> None:
        """Discover siblings and the selected transcript off the UI thread.

        Socket probes block (up to their timeout) when a peer is wedged; doing
        that on the 2s UI tick would stutter typing in a healthy instance
        because a *sibling* hung.

        Deliberately not ``exclusive``: the ``_discovering`` guard already
        serialises passes, and a cancelled pass would leave that guard set with
        nothing left to clear it, freezing the pane for the rest of the session.
        """
        instances: list = []
        transcript = ""
        try:
            try:
                instances = discover()
            except Exception:
                instances = []
            path = self._project_path
            if path:
                target = next((i for i in instances if i.path == path), None)
                if target is not None and target.alive:
                    try:
                        reply = fetch_transcript(path, limit=40, timeout=1.5)
                        if reply.get("ok"):
                            transcript = str(reply.get("transcript") or "")
                    except Exception:
                        transcript = ""
            self.call_from_thread(self._apply_projects, instances, transcript)
        except Exception:
            pass
        finally:
            # The guard must always release, even if the app thread went away.
            self._discovering = False

    def _local_projects(self) -> list:
        """Projects open in this process, defensively.

        ``local_projects`` reads the session table, which is cheap and local —
        no socket, no subprocess — so it is safe to call on the UI thread on
        every tick, unlike :func:`discover`.
        """
        if self.ryu is None:
            return []
        try:
            return self.ryu.local_projects()
        except Exception:
            return []

    def _apply_projects(self, instances: list, transcript: str = "") -> None:
        # ``_discovering`` is deliberately NOT cleared here: this runs on the app
        # thread while the worker is still unwinding, and clearing it here would
        # let the worker's ``finally`` release a *newer* pass's guard.
        self._project_instances = instances
        try:
            self.query_one("#projects-panel", ProjectPanel).refresh_projects(
                instances, self._local_projects()
            )
        except Exception:
            pass
        path = self._project_path
        if not path:
            return
        inst = next((i for i in instances if i.path == path), None)
        if inst is None:
            self._project_path = None
            self._show_view("conversation")
            return
        try:
            self.query_one("#project-view", ProjectView).show(inst, transcript)
        except Exception:
            pass

    @on(ListView.Selected, "#project-list")
    def _on_project_selected(self, event: ListView.Selected) -> None:
        """One roster, three behaviours — decided by what the row *is*.

        A local row switches this terminal to the project. Anything else keeps
        the dispatch view, because those are other processes and the only way to
        act on them is a hand-off.
        """
        path = getattr(event.item, "project_path", None)
        kind = getattr(event.item, "project_kind", None)
        if not path:
            self._show_view("conversation")
            return
        if kind == "local":
            self._go_to_project(path)
            return
        inst = next((i for i in self._project_instances if i.path == path), None)
        if inst is None:
            if kind == "remote":
                # The row came from an earlier discovery pass and the peer has
                # since exited. Saying "no project matching" would be wrong —
                # the project is known, it is the *terminal* that is gone.
                self.notify("That terminal is no longer running.", timeout=2.5)
                self._project_path = None
                self._show_view("conversation")
                self._refresh_projects()
                return
            # Offline (known, not running): opening it here is always more
            # useful than refusing, since this terminal can host it.
            self._go_to_project(path)
            return
        self._project_path = path
        try:
            self.query_one("#project-view", ProjectView).show(inst, "loading…")
        except Exception:
            pass
        self._show_view("project-view")
        self._refresh_projects()

    def _go_to_project(self, path: str) -> None:
        """Switch this terminal to *path*, or explain why it cannot.

        Allowed while a turn is running. The turn pins its session, so the
        reply, its tool output and the project its tools act in all stay with
        the conversation that started them; this only moves what you are
        *looking at*. The finished turn is recorded in its own scrollback and
        replays the moment you navigate back to it.
        """
        if self.ryu is None:
            return
        ok, detail = self.ryu.switch_project(path)
        if not ok:
            self.notify(detail, severity="error", timeout=4.0)
            return
        self._project_path = None
        # A project switch *is* a session switch (each project gets its own
        # session), so the swap is the same one picking a session does.
        self._after_session_swap()
        self.notify(detail, timeout=2.5)
        self._refresh_projects()

    def action_open_project(self) -> None:
        """alt+o — open another project folder in this terminal."""
        if self.ryu is None:
            return
        self.push_screen(
            OpenProjectScreen(str(self._project_root())),
            self._opened_project,
        )

    def _opened_project(self, target: str | None) -> None:
        if not target or self.ryu is None:
            return
        ok, detail = self.ryu.open_project(target)
        if not ok:
            self.notify(detail, severity="error", timeout=4.0)
            return
        self.notify(detail, timeout=2.5)
        self._refresh_projects()
        # An opened project is also *reachable* now, so go there: "open" means
        # the user wants to work on it, and a row they then have to hunt for
        # would be a worse answer than the switch itself.
        self._go_to_project(target)

    def action_give_task(self) -> None:
        """alt+t — write a task into the selected project without leaving here."""
        if self.ryu is None:
            return
        try:
            lv = self.query_one("#project-list", ListView)
            item = lv.highlighted_child
        except Exception:
            item = None
        path = getattr(item, "project_path", None) if item is not None else None
        if not path:
            self.notify("Select a project first.", timeout=2.5)
            return
        self.push_screen(GiveTaskScreen(path), self._task_given)

    def _task_given(self, result: tuple[str, str] | None) -> None:
        if not result or self.ryu is None:
            return
        path, title = result
        if not title.strip():
            return
        ok, detail = self.ryu.give_task(path, title)
        if ok:
            self.notify(detail, timeout=3.0)
        else:
            self.notify(detail, severity="error", timeout=4.0)
        self._refresh_projects()

    @on(Input.Submitted, "#project-prompt")
    def _on_project_prompt(self, event: Input.Submitted) -> None:
        """Dispatch a prompt to the selected project's terminal."""
        text = (event.value or "").strip()
        event.input.value = ""
        path = self._project_path
        if not text or not path:
            return
        inst = next((i for i in self._project_instances if i.path == path), None)
        self._send_to_project(path, inst.name if inst is not None else path, text)

    @work(thread=True, group="projects-send")
    def _send_to_project(self, path: str, name: str, text: str) -> None:
        """Dispatch off the UI thread: an unreachable peer blocks for the
        request timeout, which would otherwise freeze this terminal's input."""
        reply = send_prompt(path, text, timeout=3.0)
        try:
            self.call_from_thread(self._report_send, name, reply)
        except Exception:
            pass

    def _report_send(self, name: str, reply: dict[str, Any]) -> None:
        ok = bool(reply.get("ok"))
        if ok:
            state = " (queued as steering — it is mid-turn)" if reply.get("busy") else ""
            self.notify(f"Sent to {name}{state}", timeout=2.5)
        else:
            self.notify(f"{name}: {reply.get('error', 'send failed')}", severity="error", timeout=4.0)
        # Record both halves of the hand-off. "I gave it new instructions" is
        # the event that closes the loop, so it belongs next to the turn that
        # prompted it rather than only in a transient notification.
        try:
            ledger = self.ryu.tool_executor.fleet if self.ryu else None
            if ledger is not None:
                if ok:
                    ledger.note("instructions_sent", self._project_path or name, name)
                else:
                    ledger.note("dispatch_failed", self._project_path or name, str(reply.get("error", ""))[:60])
        except Exception:
            pass
        self._refresh_projects()

    def action_toggle_projects(self) -> None:
        """alt+p — reveal the projects pane and focus its list."""
        if self._rail:
            self.exit_rail(only="projects-panel")
        elif self._collapsed_panes.get("projects-panel", False):
            self._collapsed_panes["projects-panel"] = False
            self._apply_pane_collapse("projects-panel")
            self._reorder_right_panes()
        self._refresh_projects()
        self.call_after_refresh(lambda: self._safe_focus("#project-list"))

    async def _handle_response(self, resp: dict[str, Any], streamed: bool = False) -> None:
        suppress_text = streamed
        while True:
            assistant_content = resp.get("content", [])
            self.ryu.messages.append({"role": "assistant", "content": assistant_content})
            # The reply above is the model's acknowledgement that it read what
            # it asked for; only now are those bodies replaced by ids, so the
            # edit re-bills this single new turn rather than the history.
            self.ryu.tool_executor.apply_stubs(self.ryu.messages)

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

            # Provider-side terminations, checked before the "no tool_use =>
            # done" shortcut. A refusal, a truncation or a context overflow
            # used to fall through as a clean end_turn here, so a cut-off
            # answer was rendered as a finished one with no indication.
            if stop_reason in ("refusal", "context_exceeded", "api_error", "max_tokens"):
                self.ryu.messages[-1] = {
                    "role": "assistant",
                    "content": [b for b in assistant_content if b.get("type") != "tool_use"]
                    or [{"type": "text", "text": ""}],
                }
                if stop_reason == "max_tokens":
                    self._add_message(
                        f"[output cap reached — reply truncated at {self.ryu.config.max_tokens} tokens]",
                        "assistant",
                    )
                    if tool_uses:
                        self._add_message("[truncated tool call discarded, not run]", "assistant")
                elif stop_reason == "refusal":
                    self._add_message("[model declined the request]", "assistant")
                elif stop_reason == "context_exceeded":
                    self._add_message("[context window exceeded — work may be incomplete]", "assistant")
                else:
                    self._add_message("[provider returned an unrecognised stop reason — see logs]", "assistant")
                self._update_status()
                return

            if stop_reason == "pause_turn":
                turn_ctx = self._turn_context()
                resumes = turn_ctx.pause_resumes + 1
                turn_ctx.pause_resumes = resumes
                if resumes > _MAX_PAUSE_TURN_RESUMES:
                    self.ryu.messages[-1] = {
                        "role": "assistant",
                        "content": [b for b in assistant_content if b.get("type") != "tool_use"]
                        or [{"type": "text", "text": ""}],
                    }
                    self._add_message(f"[model paused {resumes}x without finishing; stopping]", "assistant")
                    self._update_status()
                    return
                self._add_message(f"[model paused — resuming {resumes}/{_MAX_PAUSE_TURN_RESUMES}]", "assistant")
                await self._auto_compact()
                self.ryu.messages = self.ryu.context_mgr._sanitize_tool_pairs(self.ryu.messages)
                try:
                    resp = await self._send_round()
                    suppress_text = self._turn_context().streamed_text
                except Exception as e:
                    self._discard_stream()
                    self._add_message(f"API error: {str(e)}", "assistant")
                    return
                continue
            self._turn_context().pause_resumes = 0

            if not tool_uses:
                break
            if stop_reason in ("end_turn", "stop_sequence"):
                self.ryu.messages[-1] = {
                    "role": "assistant",
                    "content": [b for b in assistant_content if b.get("type") != "tool_use"],
                }
                if not self.ryu.messages[-1]["content"]:
                    self.ryu.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
                break

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
            finish_triggered = False
            finish_payload = ""

            await asyncio.to_thread(self.ryu.tool_executor.prefetch_readonly, tool_uses)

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

                self.ryu.fleet_phase(phase_for_tool(tool_name), tool_name)
                _tt0 = time.monotonic()
                result = await asyncio.to_thread(self.ryu.tool_executor.exec_tool, tool_use)
                self.ryu._emit_trace(
                    "tool_call",
                    name=tool_name,
                    duration_s=round(time.monotonic() - _tt0, 2),
                    result_len=len(result or ""),
                    error=bool(result and result.startswith("Error")),
                )
                sig = interpret_tool_result(result)

                if sig.action is ToolAction.CLEAR_CONTEXT:
                    self._update_tool(tb, "Context cleared")
                    context_cleared = True
                    break

                if sig.action is ToolAction.FOCUS_TASK:
                    self.ryu.messages = []
                    self.ryu.messages.append({"role": "user", "content": [{"type": "text", "text": sig.payload}]})
                    self._update_tool(tb, "Context cleared and focused on task")
                    self._add_context_divider("context reset · focused on task")
                    self._update_status()
                    self._process_message("Focused on task. Begin work.", session=self._turn_context().session)
                    return

                if sig.action is ToolAction.FINISH:
                    self._update_tool(tb, "Finished ✓")
                    finish_triggered = True
                    finish_payload = sig.payload
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": sig.payload})
                    break

                if sig.action is ToolAction.TASK_DONE:
                    self._update_tool(tb, "Task complete ✓")
                    self._add_summary_card(sig.payload, title="task complete")
                    self._update_status()
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": sig.payload})
                    continue

                if sig.action is ToolAction.COMPACT:
                    compaction_summary = sig.payload
                    self._update_tool(tb, "Compacting context...")
                    compaction_triggered = True
                    break

                self._update_tool(tb, result)

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": self.ryu._result_content(
                            self.ryu.tool_executor,
                            tool_name,
                            tool_input,
                            tool_id,
                            result,
                            sig.action is ToolAction.NORMAL,
                        ),
                    }
                )

            if context_cleared:
                self._add_context_divider("context cleared")
                self._update_status()
                break

            if compaction_triggered:
                self.ryu._apply_compaction_snapshot(compaction_summary)

                self._add_message("Context compacted and reset.", "assistant")
                self._update_status()

                self._process_message("Compaction complete. Continue.", session=self._turn_context().session)
                return

            if finish_triggered:
                result_ids = {r["tool_use_id"] for r in tool_results}
                for tu in tool_uses:
                    if tu["id"] not in result_ids:
                        tool_results.append(
                            {"type": "tool_result", "tool_use_id": tu["id"], "content": "(skipped: finish triggered)"}
                        )
                if tool_results:
                    self.ryu.messages.append({"role": "user", "content": tool_results})
                self._add_summary_card(finish_payload, title="finish")
                self._update_status()
                return

            result_ids = {r["tool_use_id"] for r in tool_results}
            for tu in tool_uses:
                if tu["id"] not in result_ids:
                    tool_results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": "Skipped."})

            steered = self._take_steering(getattr(self._record_session(), "id", None))
            if steered:
                steering_note = "[USER STEERING — injected mid-run]\n" + "\n".join(f"  • {m}" for m in steered)
                tool_results.append({"type": "text", "text": steering_note})

            # A background job that finished during this round is a result the
            # model asked to be told about, not something to poll for. Deliver
            # it in the same user message as the tool results so it is in the
            # very next request.
            job_notice = self._drain_job_notice()
            if job_notice:
                tool_results.append({"type": "text", "text": job_notice})
            inbox = self.ryu._drain_inbox()
            if inbox:
                tool_results.append({"type": "text", "text": inbox})

            if tool_results:
                self.ryu.messages.append({"role": "user", "content": tool_results})

            await self._auto_compact()
            self.ryu.messages = self.ryu.context_mgr._sanitize_tool_pairs(self.ryu.messages)

            try:
                resp = await self._send_round()
                suppress_text = self._turn_context().streamed_text
            except Exception as e:
                self._discard_stream()
                self._add_message(f"API error: {str(e)}", "assistant")
                return

    async def _get_user_input_async(self, prompt: str) -> str:
        self._add_message(f"[Input requested] {prompt}", "assistant")

        input_widget = self.query_one("#user-input", ChatInput)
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
                done.set()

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
    parser.add_argument(
        "-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER, help="Execute a command non-interactively and exit"
    )
    parser.add_argument(
        "--permission-mode",
        dest="permission_mode",
        choices=["yolo", "gated", "plan"],
        default=None,
        help="Tool permission mode (default: yolo — fully permissive)",
    )
    parser.add_argument(
        "--yolo",
        action="store_const",
        const="yolo",
        dest="permission_mode",
        help="Full permissive mode: no approval prompts (default)",
    )
    parser.add_argument(
        "--gated",
        action="store_const",
        const="gated",
        dest="permission_mode",
        help="Prompt for approval on write/exec/spawn tools",
    )
    parser.add_argument(
        "--plan",
        action="store_const",
        const="plan",
        dest="permission_mode",
        help="Read-only planning mode: deny mutations",
    )
    parser.add_argument(
        "--sandbox",
        dest="sandbox_mode",
        choices=["off", "jail", "docker"],
        default=None,
        help="Execution sandbox mode (default: off)",
    )
    parser.add_argument(
        "--meta",
        nargs="?",
        const=".",
        default=None,
        metavar="DIR",
        help="Scaffold DIR (default: cwd) as a meta orchestrator project, then exit",
    )
    parser.add_argument(
        "--meta-status",
        nargs="?",
        const=".",
        default=None,
        metavar="DIR",
        help="Show a meta project's ledger and exit",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        dest="verbose",
        help="DEBUG logging, plus the event stream printed as it happens",
    )
    parser.add_argument(
        "--meta-refresh",
        nargs="?",
        const=".",
        default=None,
        metavar="DIR",
        help="Update a meta project's persona prompt to the current template, then exit",
    )
    args = parser.parse_args()

    if args.meta_refresh is not None:
        from ryu_ai.fleet import refresh_prompt

        ok, detail = refresh_prompt(args.meta_refresh)
        print(detail)
        raise SystemExit(0 if ok else 1)

    if args.meta is not None:
        from ryu_ai.fleet import scaffold

        ok, detail = scaffold(args.meta)
        print(f"{'Meta project ready' if ok else 'Not scaffolded'}: {detail}")
        raise SystemExit(0 if ok else 1)

    if args.meta_status is not None:
        from ryu_ai.fleet import meta_status

        print(meta_status(args.meta_status))
        raise SystemExit(0)

    def _apply_modes(r, *, verbose_stream=None) -> None:
        if args.permission_mode:
            r.config.permission_mode = args.permission_mode
            r.tool_executor.permissions.mode = args.permission_mode
        if args.sandbox_mode:
            from ryu_ai.sandbox import SandboxPolicy

            r.config.sandbox_mode = args.sandbox_mode
            r.tool_executor.sandbox = SandboxPolicy.from_config(r.config)
        if args.verbose:
            from ryu_ai.debug import enable_verbose

            enable_verbose(r, stream=verbose_stream)

    if args.exec_cmd:
        prompt = " ".join(args.exec_cmd)
        r = RyuCLI(allow_user_input=False)
        _apply_modes(r)
        r.send_user_message(prompt)
    else:
        boot_root = _orchestrator_boot_root()
        app = RyuTUI(boot_root=boot_root)
        if app.ryu is not None:
            # Detach FIRST: it installs the <data_root>/logs/ryu.log sink, and
            # verbose needs somewhere to echo that is not the tty the UI owns.
            # Echoing events to stderr under the TUI would print raw lines into
            # the painted layout -- the exact corruption this function exists to
            # prevent, reintroduced through a different door.
            _detach_console_logging(app.ryu)
            _apply_modes(app.ryu, verbose_stream=_log_sink())
        app.run()


def _orchestrator_boot_root() -> Path:
    """Ready the orchestration space and claim it, or exit if it is taken.

    ryu always opens on the orchestrator, and there is exactly one: every
    project is opened inside it (``/open``, ``/goto``, ``projects dispatch``),
    so a second terminal would only be a rival orchestrator fighting over the
    same ledger, tasks and control socket.
    """
    from ryu_ai.fleet import ensure_orchestration_space, orchestration_root
    from ryu_ai.ipc import ping
    from ryu_ai.projects import socket_path_for

    root = orchestration_root()
    if ping(socket_path_for(root)):
        print(
            f"ryu is already running (orchestrator at {root}).\n"
            "Use that terminal: /open or /goto a project there instead of starting another ryu.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    ok, detail, _created = ensure_orchestration_space()
    if not ok:
        print(f"ryu: {detail}", file=sys.stderr)
        raise SystemExit(1)
    return Path(detail)


def _log_sink():
    """The installed log-file stream, if any.

    Reuses the handler ``_detach_console_logging`` already put on the root
    logger rather than opening a second handle to the same file.
    """
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.FileHandler):
            return handler.stream
    return None


def _detach_console_logging(ryu, *, stream=None) -> None:
    """Stop log records reaching the terminal while the full-screen UI owns it.

    ``Config.load`` installs ``logging.basicConfig``, which writes to stderr.
    Under the TUI that stream is the same tty the interface is painting, so a
    single ``log.warning`` — a tool-set mismatch, a permission fallback, a
    prodiver quirk — prints a raw timestamped line below the layout and stays
    there until the next full repaint. It reads as corruption, and it is
    invisible to anyone not watching the terminal at that moment.

    Records are redirected, not discarded: they go to ``<data_root>/logs/``
    where they are still diagnosable. The console handler this replaces is the
    one ``basicConfig`` added to the root logger; handlers other code installed
    (a test capture, a user's own config) keep working.
    """
    root = logging.getLogger()
    removed = 0
    for handler in list(root.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            target = getattr(handler, "stream", None)
            if target is stream or target in (sys.stderr, sys.stdout):
                root.removeHandler(handler)
                removed += 1
    if not removed:
        return

    path = None
    data_root = getattr(getattr(ryu, "config", None), "data_root", None)
    if data_root is not None:
        try:
            log_dir = Path(data_root) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / "ryu.log"
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
            )
            root.addHandler(file_handler)
        except OSError:
            path = None
    if path is None:
        # No writable data root: silence rather than corrupt the UI.
        root.addHandler(logging.NullHandler())


if __name__ == "__main__":
    main()
