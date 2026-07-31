from __future__ import annotations

import asyncio
import collections
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.content import Content
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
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

import json as _json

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
    """Right-aligned ▼/▶ affordance in a right-pane header.

    Clicking it (or the surrounding header) collapses the pane to a single
    title row so it tucks down toward the bottom of the right column, giving
    the remaining expanded panes the freed vertical space.
    """

    def __init__(self, pane_id: str, **kwargs) -> None:
        super().__init__("▼", markup=False, **kwargs)
        self._pane_id = pane_id

    def on_click(self, event) -> None:  # type: ignore[override]
        event.stop()
        self.app.toggle_right_pane(self._pane_id)


class PaneHeader(Horizontal):
    """A right-pane header: centered title + right-aligned collapse arrow."""

    def __init__(self, title: str, pane_id: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._pane_id = pane_id

    def compose(self) -> ComposeResult:
        yield Static(self._title, classes="pane-header-title", markup=False)
        yield CollapseToggle(self._pane_id, classes="pane-header-toggle")

    def on_click(self, event) -> None:  # type: ignore[override]
        # Clicking anywhere on the header row also toggles the pane.
        event.stop()
        self.app.toggle_right_pane(self._pane_id)

    def set_arrow(self, collapsed: bool) -> None:
        try:
            self.query_one(CollapseToggle).update("▶" if collapsed else "▼")
        except Exception:
            pass


class EditorArea(TextArea):
    """Editable code area for one open document.

    Key handling:
      ^S            save this document
      esc           close this document (and reveal the next, or the chat)
      alt+j (or f7)   page to the previous open document
      alt+k (or f8)   page to the next open document
      alt+h (or f5)   narrow the right panel
      alt+l (or f6)   widen the right panel
    These are dispatched by RyuTUI.dispatch_hotkey before the editor can
    consume the key, so they work even while typing in this area.
    """

    BINDINGS = [
        Binding("ctrl+s", "save_file", "Save", priority=True),
    ]

    def __init__(self, *args, doc_path: Path | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.doc_path: Path | None = doc_path

    def action_save_file(self) -> None:
        self.app.query_one("#editor", FileEditorPanel).save()

    async def _on_key(self, event) -> None:  # type: ignore[override]
        if event.key == "escape":
            event.prevent_default()
            event.stop()
            self.app.query_one("#editor", FileEditorPanel).close_current()
            return
        # Panel-resize / document-paging hotkeys must win over the editor, which
        # would otherwise insert the literal punctuation char (VTE behaviour).
        if self.app.dispatch_hotkey(event):
            return
        await super()._on_key(event)


_EDITOR_LANG_MAP = {
    ".py": "python", ".md": "markdown", ".json": "json", ".yml": "yaml",
    ".yaml": "yaml", ".toml": "toml", ".sh": "bash", ".rs": "rust",
    ".js": "javascript", ".ts": "typescript", ".html": "html",
    ".css": "css", ".sql": "sql",
}


class FileEditorPanel(Vertical):
    """In-TUI multi-document editor.

    Each opened file gets its own ``EditorArea`` stacked into an inner
    ``ContentSwitcher`` so documents open "on top of each other". Paging
    (alt+j / alt+k) flips between them; esc closes the visible one
    and reveals the next (or the conversation when none remain).
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Ordered list of open documents: (editor_id, Path).
        self._docs: list[tuple[str, Path]] = []
        self._doc_seq = 0

    def compose(self) -> ComposeResult:
        yield Static("(no file)", id="editor-path", markup=False)
        yield ContentSwitcher(id="editor-switcher")

    # ── document model ──────────────────────────────────────────────
    @property
    def path(self) -> Path | None:
        """Path of the currently-visible document (None when empty)."""
        cur = self._current_id()
        for eid, p in self._docs:
            if eid == cur:
                return p
        return None

    @property
    def open_count(self) -> int:
        return len(self._docs)

    def _current_id(self) -> str | None:
        try:
            return self.query_one("#editor-switcher", ContentSwitcher).current
        except Exception:
            return None

    def _index_of(self, editor_id: str | None) -> int:
        for i, (eid, _p) in enumerate(self._docs):
            if eid == editor_id:
                return i
        return -1

    def load(self, path: Path) -> None:
        """Open ``path`` in a new editor on top, or focus it if already open."""
        path = Path(path)
        switcher = self.query_one("#editor-switcher", ContentSwitcher)
        # Already open? Just bring it to the front.
        for eid, p in self._docs:
            if p == path:
                switcher.current = eid
                self._sync_header()
                self._focus_current()
                return
        self._doc_seq += 1
        eid = f"editor-doc-{self._doc_seq}"
        try:
            text = path.read_text()
        except Exception as e:
            text = f"(could not read {path}: {e})"
        try:
            language = _EDITOR_LANG_MAP.get(path.suffix.lower())
        except Exception:
            language = None
        area = EditorArea(
            text,
            id=eid,
            doc_path=path,
            show_line_numbers=True,
            soft_wrap=False,
            tab_behavior="indent",
        )
        switcher.add_content(area, set_current=True)
        try:
            area.language = language
        except Exception:
            area.language = None  # tree-sitter grammar unavailable — plain text
        self._docs.append((eid, path))
        self._sync_header()
        self._focus_current()

    def close_current(self) -> None:
        """Close the visible document; reveal the next or fall back to chat."""
        cur = self._current_id()
        idx = self._index_of(cur)
        if idx < 0:
            self.app._show_view("conversation")
            return
        switcher = self.query_one("#editor-switcher", ContentSwitcher)
        eid, _p = self._docs.pop(idx)
        try:
            switcher.get_child_by_id(eid).remove()
        except Exception:
            pass
        if not self._docs:
            switcher.current = None
            self._sync_header()
            self.app._show_view("conversation")
            return
        # Reveal the neighbour that took this slot (or the new last one).
        new_idx = min(idx, len(self._docs) - 1)
        switcher.current = self._docs[new_idx][0]
        self._sync_header()
        self._focus_current()

    def page(self, delta: int) -> None:
        """Flip to the next (+1) / previous (-1) open document, wrapping."""
        if len(self._docs) <= 1:
            return
        cur = self._current_id()
        idx = self._index_of(cur)
        if idx < 0:
            idx = 0
        new_idx = (idx + delta) % len(self._docs)
        self.query_one("#editor-switcher", ContentSwitcher).current = self._docs[new_idx][0]
        self._sync_header()
        self._focus_current()

    def _focus_current(self) -> None:
        cur = self._current_id()
        if cur is None:
            return
        try:
            self.query_one(f"#{cur}", EditorArea).focus()
        except Exception:
            pass

    def _sync_header(self) -> None:
        path = self.path
        header = self.query_one("#editor-path", Static)
        if path is None:
            header.update("(no file)")
            return
        idx = self._index_of(self._current_id())
        pager = f"[{idx + 1}/{len(self._docs)}]" if len(self._docs) > 1 else ""
        hint = "^S save · esc close · alt+j/alt+k page" if len(self._docs) > 1 else "^S save · esc close"
        header.update(f"{pager} {path}  —  {hint}".strip())

    def save(self) -> None:
        path = self.path
        cur = self._current_id()
        if not path or cur is None:
            return
        try:
            area = self.query_one(f"#{cur}", EditorArea)
        except Exception:
            return
        try:
            path.write_text(area.text)
            self.app.notify(f"Saved {path.name}", timeout=1.5)
        except Exception as e:
            self.app.notify(f"Save failed: {e}", severity="error", timeout=3.0)


class FileTreePanel(Vertical):
    """Right-column file browser — a collapsible header + the directory tree."""

    def compose(self) -> ComposeResult:
        yield PaneHeader("files", "files-panel", classes="pane-header")
        yield NavTree(Path.cwd(), id="nav-tree")


class TaskPanel(Vertical):
    """Live task list — selecting a task shows its details and status."""

    _STATUS_GLYPHS = {"complete": "✓", "pending": "○", "in_progress": "▶"}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._signature: tuple | None = None
        self._tasks: dict[str, dict] = {}
        # Track which task's detail is currently open so a second click closes it.
        self._open_task_id: str | None = None
        # Last width the rows were rendered at; a change forces a rebuild so
        # labels re-truncate to the new pane width.
        self._rendered_width: int = 0

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-render rows + detail text when the pane is resized."""
        self.relayout_content()

    def relayout_content(self) -> None:
        """Force a width-aware rebuild of the list rows and the open detail."""
        self._signature = None  # invalidate the change-detection cache
        self.refresh_tasks()
        if self._open_task_id is not None:
            self.show_detail(self._open_task_id)

    def compose(self) -> ComposeResult:
        yield PaneHeader("tasks", "task-panel", classes="pane-header")
        yield ListView(id="task-list")
        detail = MessageBlock("", role="", id="task-detail")
        detail.display = False  # hidden until a task is selected
        yield detail

    def refresh_tasks(self) -> None:
        """Rebuild the list only when the on-disk task set actually changed."""
        try:
            from ryu_ai.tasks import TaskManager
            tasks = TaskManager().get_all_tasks()
        except Exception:
            tasks = []
        # Width participates in the signature so a resize re-renders the rows
        # at the new truncation width instead of early-returning unchanged.
        avail = _pane_content_width(self)
        sig = (avail, tuple((t["id"], t.get("status"), t.get("title")) for t in tasks))
        if sig == self._signature:
            return
        self._signature = sig
        self._rendered_width = avail
        self._tasks = {t["id"]: t for t in tasks}
        lv = self.query_one("#task-list", ListView)
        prev_index = lv.index
        lv.clear()
        for t in tasks:
            depth = t["id"].count("-")
            glyph = self._STATUS_GLYPHS.get(t.get("status", "pending"), "○")
            prefix = f"{'  ' * depth}{glyph} {t['id']} "
            title = _ellipsize(t.get("title", ""), max(4, avail - len(prefix)))
            label = Label(f"{prefix}{title}", markup=False)
            item = ListItem(label)
            item.task_id = t["id"]
            lv.append(item)
        if prev_index is not None and 0 <= prev_index < len(lv):
            lv.index = prev_index

    def toggle_detail(self, task_id: str) -> None:
        """Open the detail pane for ``task_id``; selecting the open task closes it."""
        if self._open_task_id == task_id:
            self.close_detail()
        else:
            self.show_detail(task_id)

    def close_detail(self) -> None:
        """Hide the task description pane and forget which task was open."""
        self._open_task_id = None
        try:
            detail = self.query_one("#task-detail", MessageBlock)
            detail.load_text("")
            detail.display = False
        except Exception:
            pass

    def show_detail(self, task_id: str) -> None:
        t = self._tasks.get(task_id)
        if not t:
            return
        lines = [
            f"{t['id']}  [{t.get('status', '?')}]  {t.get('priority', '')}",
            t.get("title", ""),
        ]
        if t.get("blocked_by"):
            lines.append(f"blocked by: {', '.join(t['blocked_by'])}")
        desc = (t.get("description") or "").strip()
        if desc:
            lines.append(desc[:400])
        result = (t.get("result") or "").strip()
        if result:
            lines.append(f"result: {result[:200]}")
        lines.append("")
        lines.append("(select again or press esc to close)")
        detail = self.query_one("#task-detail", MessageBlock)
        detail.load_text("\n".join(lines))
        detail.display = True
        # Re-wrap against the pane's *current* width: load_text alone leaves the
        # wrapped document at whatever width it was last laid out for, so after
        # a resize the detail text kept its old line breaks.
        _force_wrap(detail, detail.size.width or _pane_content_width(self))
        detail._rewrap_and_refresh_virtual_size()
        detail.refresh(layout=True)
        self._open_task_id = task_id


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
        yield PaneHeader("agents", "agent-panel", classes="pane-header")
        yield ListView(id="agent-list")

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
        lv = self.query_one("#agent-list", ListView)
        # Preserve the highlighted row across rebuilds so the cursor doesn't
        # jump while the user is navigating.
        prev_index = lv.index
        lv.clear()

        # ── sessions tier ──────────────────────────────────────────────
        if sessions:
            hdr = ListItem(Label("── sessions ──", markup=False))
            hdr.session_id = None
            hdr.agent_id = None
            hdr.disabled = True
            lv.append(hdr)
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
                item = ListItem(label)
                item.session_id = s["id"]
                item.agent_id = None
                lv.append(item)

        # ── subagents tier ─────────────────────────────────────────────
        if snapshot:
            hdr2 = ListItem(Label("── subagents ──", markup=False))
            hdr2.session_id = None
            hdr2.agent_id = None
            hdr2.disabled = True
            lv.append(hdr2)
        for a in snapshot:
            indent = "  " * max(0, a["depth"] - 1)
            glyph = self._STATUS_GLYPHS.get(a["status"], "○")
            # Leader-tier coordinators get a crown so they're distinguishable
            # from ordinary depth-N workers at a glance.
            tier = "♦ " if a.get("leader") else ""
            prefix = f"{indent}{glyph} {tier}{a['id']} "
            suffix = f" [{a['status']}]"
            name = _ellipsize(a["name"], max(4, avail - len(prefix) - len(suffix)))
            label = Label(
                f"{prefix}{name}{suffix}",
                markup=False,
            )
            item = ListItem(label)
            item.agent_id = a["id"]
            item.session_id = None
            lv.append(item)

        # Never leave the pane blank — a totally empty list reads as "broken".
        if not sessions and not snapshot:
            hint = ListItem(Label("(no sessions or agents)", markup=False))
            hint.session_id = None
            hint.agent_id = None
            hint.disabled = True
            lv.append(hint)

        if prev_index is not None and 0 <= prev_index < len(lv):
            lv.index = prev_index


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

    async def _on_key(self, event) -> None:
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


class SettingsScreen(ModalScreen):
    """Ctrl+, — UI settings: font family preference and UI scale.

    Font family is stored as a preference string (the user must apply it in
    their terminal emulator; we can't change terminal fonts from inside a TUI).
    UI scale adjusts padding / min-heights across key widgets to create a
    density effect analogous to font-size zoom.

    Settings are persisted to ~/.ryu/tui_settings.json on Save.
    """

    BINDINGS = [
        Binding("escape", "dismiss_settings", "Close", priority=True),
        Binding("ctrl+s", "save_settings", "Save", priority=True),
    ]

    def __init__(self, current_settings: dict, **kwargs) -> None:
        super().__init__(**kwargs)
        self._initial = current_settings.copy()
        self._font_family = current_settings.get("font_family", "")
        self._font_size = current_settings.get("font_size", "m")

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-box"):
            yield Static("⚙  Settings", id="settings-title")

            yield Static("Font Family", classes="settings-section-label")
            yield Static(
                "Your preferred terminal font — set this in your terminal emulator.",
                classes="settings-hint",
            )
            yield Input(
                value=self._font_family,
                placeholder="e.g. JetBrains Mono, Fira Code, Cascadia Code …",
                id="font-family-input",
            )
            yield Button("⎘ Copy", id="font-copy-btn")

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

            yield Static("", id="settings-status")

            with Horizontal(classes="settings-btn-row"):
                yield Button("Cancel", id="settings-cancel-btn")
                yield Button("Save", id="settings-save-btn")

    def on_mount(self) -> None:
        self.query_one("#font-family-input", Input).focus()

    # ── interactions ─────────────────────────────────────────────────────────

    @on(Button.Pressed, "#font-copy-btn")
    def _copy_font(self) -> None:
        text = self.query_one("#font-family-input", Input).value.strip()
        if text:
            _copy_to_system_clipboard(text)
            self.query_one("#settings-status", Static).update("✓ Copied to clipboard")

    @on(RadioSet.Changed, "#font-size-radio")
    def _size_changed(self, event: RadioSet.Changed) -> None:
        btn_id = event.pressed.id or ""
        if btn_id.startswith("size-"):
            self._font_size = btn_id[5:]

    @on(Button.Pressed, "#settings-save-btn")
    def action_save_settings(self) -> None:
        font_family = self.query_one("#font-family-input", Input).value.strip()
        result = {
            "font_family": font_family,
            "font_size": self._font_size,
        }
        self.dismiss(result)

    @on(Button.Pressed, "#settings-cancel-btn")
    def action_dismiss_settings(self) -> None:
        self.dismiss(None)


class StatusBar(Static):
    def __init__(self, version: str = "?", cwd: str = ".", tokens: int = 0, sys_mode: str = "code", backend: str = "", model: str = "", cost: float = 0.0, active_package: str = "") -> None:
        self._version = version
        self._cwd = cwd
        self._tokens = tokens
        self._sys_mode = sys_mode
        self._backend = backend
        self._model = model
        self._cost = cost
        self._active_package = active_package
        super().__init__(self._format())

    def _format(self) -> str:
        now = datetime.now()
        # Short date: M/D/YY H:MM  (no zero-padding for month/day/hour)
        date_str = f"{now.month}/{now.day}/{now.strftime('%y')} {now.hour}:{now.minute:02d}"
        # Cost: compact — sub-cent precision if < $1
        cost_display = f"${self._cost:.4f}" if self._cost < 1.0 else f"${self._cost:.2f}"
        model_short = self._model.rsplit("/", 1)[-1].split(":")[0] if self._model else "?"
        cwd_display = self._cwd
        if len(cwd_display) > 30:
            cwd_display = "…" + cwd_display[-29:]
        parts = []
        parts.append(f"v{self._version}")
        if self._active_package:
            parts.append(f"pkg:{self._active_package}")
        if self._backend:
            parts.append(f"{self._backend}:{model_short}")
        parts.append(f"sys:{self._sys_mode}")
        parts.append(f"ctx:{self._tokens:,}" if self._tokens >= 1000 else f"ctx:{self._tokens}")
        parts.append(cost_display)
        parts.append(cwd_display)
        parts.append(date_str)
        return " │ ".join(parts)

    def update_status(self, version: str | None = None, cwd: str | None = None, tokens: int | None = None, sys_mode: str | None = None, backend: str | None = None, model: str | None = None, cost: float | None = None, active_package: str | None = None) -> None:
        if version is not None:
            self._version = version
        if cwd is not None:
            self._cwd = cwd
        if tokens is not None:
            self._tokens = tokens
        if sys_mode is not None:
            self._sys_mode = sys_mode
        if backend is not None:
            self._backend = backend
        if model is not None:
            self._model = model
        if cost is not None:
            self._cost = cost
        if active_package is not None:
            self._active_package = active_package
        self.update(self._format())


class RyuTUI(App):
    TITLE = ""
    # We provide our own Ctrl+P quick-open (FileFinderScreen); disable
    # Textual's built-in command palette so it doesn't steal the binding.
    ENABLE_COMMAND_PALETTE = False
    
    CSS = """
    Screen {
        background: #0a0a12;
    }
    
    StatusBar {
        dock: top;
        height: 1;
        width: 100%;
        background: #12121e;
        color: #00ff88;
        text-align: center;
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

    #editor-path {
        height: 1;
        color: #00ff88;
        background: #12121e;
        padding: 0 1;
    }

    #editor-switcher {
        height: 1fr;
    }

    EditorArea {
        height: 1fr;
        border: solid #252535;
        background: #0e0e18;
    }

    EditorArea:focus {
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

    /* ── right-pane headers (title + collapse arrow) ─────────── */
    .pane-header {
        height: 1;
        background: #12121e;
    }

    .pane-header-title {
        width: 1fr;
        height: 1;
        color: #448866;
        text-align: center;
        padding: 0 0 0 2;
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
    TaskPanel.collapsed #task-detail,
    TaskPanel.collapsed MessageBlock#task-detail,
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

    #task-detail {
        height: auto;
        max-height: 12;
        color: #66aa88;
        background: #0e0e18;
        padding: 0 1;
        border: none;
        border-top: solid #252535;
        margin: 0;
    }

    MessageBlock#task-detail {
        height: auto;
        max-height: 12;
        color: #66aa88;
        background: #0e0e18;
        padding: 0 1;
        border: none;
        border-top: solid #252535;
        margin: 0;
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

    /* ── Settings modal ─────────────────────────────────────────── */
    SettingsScreen {
        align: center middle;
        background: #0a0a1288;
    }

    #settings-box {
        width: 64;
        height: auto;
        max-height: 80%;
        border: solid #00ff88;
        background: #0e0e18;
        padding: 1 2;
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
        height: 1;
        background: #1a3328;
        color: #00ff88;
        border: none;
        margin-top: 0;
        margin-bottom: 1;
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
        Binding("ctrl+d", "quit", "Quit"),
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+b", "toggle_files", "Files"),
        Binding("ctrl+e", "toggle_editor", "Editor"),
        Binding("ctrl+p", "find_file", "Go to file"),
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
        Binding("escape", "show_conversation", "Chat", show=False),
        Binding("ctrl+n", "new_session", "New session"),
        Binding("ctrl+tab", "next_session", "Next session", show=False),
        Binding("ctrl+comma", "open_settings", "Settings", show=False, priority=True),
    ]

    # Right-column width bounds (cells).
    _RIGHT_MIN_WIDTH = 24
    _RIGHT_MAX_WIDTH = 80
    _RIGHT_STEP = 4

    def __init__(self) -> None:
        super().__init__()
        self._startup_error: str | None = None
        try:
            self.ryu: Ryu | None = Ryu()
        except Exception as e:
            self.ryu = None
            self._startup_error = str(e)
        self._version = self._get_version()
        self._waiting_for_input = False
        self._input_event: asyncio.Event | None = None
        self._input_response: str = ""
        self._processing = False
        # Queue for steering messages typed while the agent is running.
        # Drained and injected as a synthetic user note on each tool-results cycle.
        self._steering_queue: collections.deque[str] = collections.deque()
        # Collapse state of each right-column pane (False = expanded).
        self._collapsed_panes: dict[str, bool] = {
            "files-panel": False,  # file tree starts expanded
            "task-panel": False,
            "agent-panel": False,
        }
        # TUI settings (font family pref + UI scale + right-column width).
        self._tui_settings: dict = _load_tui_settings()
        self._font_size: str = self._tui_settings.get("font_size", "m")
        # Current right-column width in cells (persisted across sessions).
        try:
            saved_width = int(self._tui_settings.get("right_width", 34))
        except (TypeError, ValueError):
            saved_width = 34
        self._right_width = max(self._RIGHT_MIN_WIDTH, min(self._RIGHT_MAX_WIDTH, saved_width))

    def _get_version(self) -> str:
        try:
            version_file = Path(__file__).parent / "VERSION"
            return version_file.read_text().strip()
        except Exception:
            return "?"

    def _get_token_count(self) -> int:
        return self.ryu.api.count_tokens_estimate(self.ryu.messages)

    def compose(self) -> ComposeResult:
        sys_mode = self.ryu.get_system_mode() if self.ryu else "error"
        backend = self.ryu.api.backend_name if self.ryu else ""
        model = self.ryu.config.model if self.ryu else ""
        yield StatusBar(version=self._version, cwd=Path.cwd().name, tokens=0, sys_mode=sys_mode, backend=backend, model=model)
        with Horizontal(id="main-area"):
            with ContentSwitcher(initial="conversation", id="center"):
                yield ConversationPane(id="conversation")
                yield FileEditorPanel(id="editor")
                yield AgentTranscript(id="agent-view")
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
        self._show_startup_config()
        # Smart scroll: anchor keeps the pane pinned to the bottom as new
        # content arrives, but RELEASES while the user scrolls back through
        # history and re-engages once they return to the bottom.
        self.query_one("#conversation", ConversationPane).anchor()
        self.query_one("#user-input", ChatInput).focus()
        self.set_interval(30, self._refresh_clock)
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
        # Apply initial collapse state for the right-column panes.
        self._apply_right_width()
        for pane_id in self._collapsed_panes:
            self._apply_pane_collapse(pane_id)
        self._reorder_right_panes()
        # Apply saved UI scale from settings.
        self._apply_font_size(self._font_size)

    def _show_startup_config(self) -> None:
        cfg = self.ryu.config
        
        custom_prompt = Path.cwd() / ".ryu" / "system_prompt.txt"
        if custom_prompt.exists():
            prompt_display = str(custom_prompt)
        else:
            prompt_display = str(Path(__file__).parent / "ryu_ai" / "templates" / "system_prompt.txt")

        lines = [
            f"v{self._version}  |  {self.ryu.api.backend_name}:{cfg.model}",
            f"context: {cfg.max_context_token_count:,} max / {cfg.max_response_token_count:,} response / {cfg.max_compaction_token_count:,} compact",
            f"system: {prompt_display}",
            f"cwd: {Path.cwd()}",
        ]
        
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        if metadata_path.exists():
            try:
                import json
                meta = json.loads(metadata_path.read_text())
                if meta.get("description"):
                    desc = meta["description"]
                    if len(desc) > 60:
                        desc = desc[:57] + "..."
                    lines.append(f"project: {desc}")
            except Exception:
                pass
        
        config_msg = "\n".join(lines)
        pane = self.query_one("#conversation", ConversationPane)
        block = Static(config_msg, markup=False)
        block.styles.color = "#666688"
        block.styles.margin = (0, 0, 1, 0)
        pane.mount(block)

    def _refresh_clock(self) -> None:
        self.query_one(StatusBar).update(self.query_one(StatusBar)._format())

    # ── side panels: dynamic refresh ────────────────────────────────
    def _refresh_panels(self) -> None:
        try:
            self.query_one("#task-panel", TaskPanel).refresh_tasks()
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

    def toggle_right_pane(self, pane_id: str) -> None:
        """Collapse/expand a right-column pane (called from header click)."""
        self._collapsed_panes[pane_id] = not self._collapsed_panes.get(pane_id, False)
        self._apply_pane_collapse(pane_id)
        self._reorder_right_panes()

    def action_toggle_files(self) -> None:
        """Ctrl+B — expand the file tree (if collapsed) and focus it."""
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
        elif self.query_one("#editor", FileEditorPanel).path is not None:
            self._show_view("editor")
        else:
            self.notify("No file open — pick one from the file tree (ctrl+b)", timeout=2.0)

    def action_find_file(self) -> None:
        """Ctrl+P — pop the fuzzy file finder; open the chosen file."""
        def _opened(path: Path | None) -> None:
            if path is not None:
                self._open_file_path(path)
        self.push_screen(FileFinderScreen(Path.cwd()), _opened)

    def _open_file_path(self, path: Path) -> None:
        """Open a file in the (multi-document) editor and reveal it."""
        editor = self.query_one("#editor", FileEditorPanel)
        editor.load(path)
        self._show_view("editor")

    def _apply_right_width(self, *, announce: bool = False) -> None:
        """Push ``self._right_width`` onto the right column and force a relayout."""
        try:
            panel = self.query_one("#right-panels", Vertical)
        except Exception:
            return
        # Set both width and min/max so the explicit value wins over the CSS
        # bounds, then refresh layout so the change is visible immediately.
        panel.styles.width = self._right_width
        panel.styles.min_width = self._right_width
        panel.styles.max_width = self._right_width
        self.refresh(layout=True)
        # Textual only fires Resize on widgets whose size actually changed, and
        # the panes cache their rendered rows -- so explicitly invalidate them
        # here.  Without this the labels keep their old truncation width and
        # widening the pane appears to do nothing to the text.
        self.call_after_refresh(self._relayout_right_panes)
        if announce:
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
    }

    # alt+<letter> as it may surface on terminals that report the raw char
    # plus the meta flag rather than the canonical "alt+x" key name.
    _ALT_CHAR_ACTIONS: dict[str, str] = {
        "h": "narrow_right", "l": "widen_right",
        "j": "page_editor_prev", "k": "page_editor_next",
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
        self._right_width = min(self._RIGHT_MAX_WIDTH, self._right_width + self._RIGHT_STEP)
        self._apply_right_width(announce=True)
        self._persist_right_width()

    def action_narrow_right(self) -> None:
        self._right_width = max(self._RIGHT_MIN_WIDTH, self._right_width - self._RIGHT_STEP)
        self._apply_right_width(announce=True)
        self._persist_right_width()

    def _persist_right_width(self) -> None:
        """Remember the pane width so it survives a restart."""
        self._tui_settings["right_width"] = self._right_width
        _save_tui_settings(self._tui_settings)

    # ── Settings modal ────────────────────────────────────────────────────────

    def action_open_settings(self) -> None:
        """Ctrl+, — open the settings modal."""
        def _on_settings_saved(result: dict | None) -> None:
            if result is None:
                return  # cancelled
            self._tui_settings.update(result)
            self._font_size = result.get("font_size", self._font_size)
            _save_tui_settings(self._tui_settings)
            self._apply_font_size(self._font_size)

        self.push_screen(SettingsScreen(self._tui_settings), _on_settings_saved)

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
        # Esc also dismisses the task description pane if it is open.
        try:
            self.query_one("#task-panel", TaskPanel).close_detail()
        except Exception:
            pass
        if self.query_one("#center", ContentSwitcher).current != "conversation":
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

    def _update_status(self) -> None:
        self.query_one(StatusBar).update_status(
            cwd=Path.cwd().name,
            tokens=self._get_token_count(),
            sys_mode=self.ryu.get_system_mode_display(),
            backend=self.ryu.api.backend_name,
            model=self.ryu.config.model,
            cost=self.ryu.session_cost,
            active_package=self.ryu.active_package or "",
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
            cmd = text.split(None, 1)[0].lower()
            if cmd in ("/session", "/sessions"):
                self._add_message(text, "user")
                self._handle_session_command(text)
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

    def _handle_session_command(self, text: str) -> None:
        """Front-end `/session` handler: list / new / switch / close / rename.

        For mutating ops that change focus (new/switch) we drive the UI swap
        directly. List/close/rename delegate to core and echo the result.
        """
        parts = text.split(None, 2)
        sub = parts[1].lower() if len(parts) > 1 else "list"
        rest = parts[2].strip() if len(parts) > 2 else ""
        mgr = self.ryu.sessions
        if sub in ("list", "ls"):
            self._add_message(self.ryu._cmd_session("list"), "assistant")
            return
        if sub == "new":
            self._spawn_session(name=rest or None)
            return
        if sub in ("switch", "go"):
            if not mgr.exists(rest):
                self._add_message(f"No such session '{rest}'.", "assistant")
                return
            self._switch_session(rest)
            return
        if sub in ("close", "rm"):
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
        if sub == "rename":
            self._add_message(self.ryu._cmd_session(f"rename {rest}"), "assistant")
            self._refresh_panels()
            return
        self._add_message(
            "Usage: /session [list | new [name] | switch <id> | close [id] | rename <id> <name>]",
            "assistant",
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
                augmented_system = self.ryu._build_system_prompt()
                resp = await asyncio.to_thread(
                    self.ryu.api.send_message, self.ryu.messages, augmented_system
                )
                self.ryu._record_cost(resp)
            except Exception as e:
                self._add_message(f"API error: {str(e)}", "assistant")
                self._set_processing(False)
                return

            await self._handle_response(resp)
        except Exception as e:
            self._add_message(f"Internal error: {str(e)}", "assistant")
        finally:
            self._set_processing(False)

    async def _handle_response(self, resp: dict[str, Any]) -> None:
        while True:
            assistant_content = resp.get("content", [])
            self.ryu.messages.append({"role": "assistant", "content": assistant_content})

            tool_uses = []
            for block in assistant_content:
                btype = block.get("type")
                if btype == "text":
                    text_block = block.get("text", "")
                    if text_block:
                        self._add_message(text_block, "assistant")
                elif btype == "tool_use":
                    tool_uses.append(block)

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
                augmented_system = self.ryu._build_system_prompt()
                resp = await asyncio.to_thread(
                    self.ryu.api.send_message, self.ryu.messages, augmented_system
                )
                self.ryu._record_cost(resp)
            except Exception as e:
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
        self._input_event = asyncio.Event()
        self._input_response = ""

        await self._input_event.wait()

        self._waiting_for_input = False
        self._input_event = None

        # Restore processing style now that explicit input is done
        input_widget.remove_class("awaiting-input")
        if self._processing:
            input_widget.add_class("processing")

        return self._input_response if self._input_response else "(empty response)"

def main() -> None:
    import argparse

    from ryu_ai import Ryu as RyuCLI
    
    parser = argparse.ArgumentParser(description="Ryu AI agent")
    parser.add_argument("-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER,
                        help="Execute a command non-interactively and exit")
    args = parser.parse_args()

    if args.exec_cmd:
        prompt = " ".join(args.exec_cmd)
        r = RyuCLI(allow_user_input=False)
        r.send_user_message(prompt)
    else:
        app = RyuTUI()
        app.run()


if __name__ == "__main__":
    main()
