"""Editor behaviour: tabs, dirty tracking, save/close prompts, find, encodings.

These lock in the fixes for the editing pass. The bugs that motivated each
test are named in the assertions, because every one of them was a silent
data-loss or data-corruption path:

  * esc closed the file outright (the most reflexive key in the UI was
    destructive, and it discarded unsaved edits without asking);
  * closing/quitting never asked to save;
  * the modified marker was flag-based, so undoing back to the original text
    still claimed the buffer was dirty;
  * TextArea normalises stray control bytes, so hashing the pre-load string
    marked untouched files dirty the moment they opened;
  * find_prev re-selected the match it was already on;
  * saving rewrote CRLF files as LF;
  * a non-atomic write could truncate the file on failure.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("textual")
tui = pytest.importorskip("tui")

from textual.app import App
from textual.widgets import ContentSwitcher


class _Harness(App):
    """Minimal host for FileEditorPanel — no Ryu backend required."""

    CSS = tui.RyuTUI.CSS

    def compose(self):
        with ContentSwitcher(initial="editor", id="center"):
            yield tui.FileEditorPanel(id="editor")

    def _show_view(self, view: str) -> None:
        pass

    def action_show_conversation(self) -> None:
        pass

    def dispatch_hotkey(self, event) -> bool:
        return False


def _run(coro_fn):
    """Run an async pilot test body (avoids a pytest-asyncio dependency)."""

    async def _main():
        app = _Harness()
        async with app.run_test() as pilot:
            await coro_fn(app, app.query_one("#editor", tui.FileEditorPanel), pilot)

    asyncio.run(_main())


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    (tmp_path / "b.md").write_text("# Title\n")
    return tmp_path


# ── opening ──────────────────────────────────────────────────────────────


def test_open_detects_language_and_dedupes(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        assert ed.open_count == 1
        assert ed._area(ed.current_doc).language == "python"

        ed.load(proj / "b.md")
        await pilot.pause()
        assert ed._area(ed.current_doc).language == "markdown"
        assert ed.open_count == 2

        # Re-opening focuses the existing tab instead of duplicating it.
        ed.load(proj / "a.py")
        await pilot.pause()
        assert ed.open_count == 2
        assert ed.current_doc.path.name == "a.py"

    _run(body)


def test_current_doc_resolves_immediately_after_load(proj):
    """ContentSwitcher.current updates asynchronously; the panel must not
    depend on it, or focus/save/close all resolve to None right after open."""

    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        assert ed.current_doc is not None, "active doc must resolve before refresh"
        assert ed.current_doc.path.name == "a.py"

    _run(body)


def test_unknown_extension_opens_as_plain_text(proj):
    async def body(app, ed, pilot):
        odd = proj / "notes.zzz"
        odd.write_text("hello\n")
        ed.load(odd)
        await pilot.pause()
        assert ed.open_count == 1
        assert ed._area(ed.current_doc).language is None

    _run(body)


def test_binary_file_opens_read_only_and_refuses_save(proj):
    async def body(app, ed, pilot):
        blob = proj / "blob.bin"
        blob.write_bytes(bytes(range(32)) * 40)
        ed.load(blob)
        await pilot.pause()
        doc = ed.current_doc
        assert doc.read_only
        assert ed._area(doc).read_only
        assert ed.save(doc) is False
        # A file nobody touched must never look modified.
        assert not ed.is_dirty(doc)

    _run(body)


def test_missing_file_does_not_crash(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "does-not-exist.py")
        await pilot.pause()
        assert ed.open_count == 1
        assert ed.current_doc.read_only

    _run(body)


# ── dirty tracking ───────────────────────────────────────────────────────


def test_dirty_is_content_based_so_undo_clears_it(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        doc, area = ed.current_doc, ed._area(ed.current_doc)
        assert not ed.is_dirty(doc)

        area.insert("# x\n", (0, 0))
        await pilot.pause()
        assert ed.is_dirty(doc)
        assert ed.dirty_docs() == [doc]

        area.undo()
        await pilot.pause()
        assert not ed.is_dirty(doc), "undo back to original must clear the marker"

        area.redo()
        await pilot.pause()
        assert ed.is_dirty(doc)

    _run(body)


def test_tab_strip_marks_active_and_dirty(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        ed.load(proj / "b.md")
        await pilot.pause()

        tabs = list(app.query(".editor-tab"))
        assert len(tabs) == 2
        active = [t for t in tabs if t.has_class("active")]
        assert len(active) == 1 and active[0].doc_id == ed.current_doc.eid

        ed._area(ed.current_doc).insert("x", (0, 0))
        await pilot.pause()
        tab = next(t for t in app.query(".editor-tab") if t.doc_id == ed.current_doc.eid)
        assert tab.has_class("dirty")
        assert "●" in str(tab.content)

    _run(body)


# ── saving ───────────────────────────────────────────────────────────────


def test_save_writes_atomically_and_clears_dirty(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        ed._area(ed.current_doc).insert("# header\n", (0, 0))
        await pilot.pause()

        assert ed.save() is True
        assert (proj / "a.py").read_text().startswith("# header")
        assert not ed.is_dirty(ed.current_doc)
        # No temp file left behind by the atomic replace.
        assert not list(proj.glob("*.ryu-tmp"))

    _run(body)


def test_save_preserves_crlf_line_endings(proj):
    async def body(app, ed, pilot):
        crlf = proj / "crlf.txt"
        crlf.write_bytes(b"one\r\ntwo\r\n")
        ed.load(crlf)
        await pilot.pause()
        ed._area(ed.current_doc).insert("zero\r\n", (0, 0))
        await pilot.pause()
        ed.save()
        assert crlf.read_bytes() == b"zero\r\none\r\ntwo\r\n"

    _run(body)


def test_save_all_saves_only_dirty_writable_docs(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        ed.load(proj / "b.md")
        await pilot.pause()
        ed._area(ed.current_doc).insert("x", (0, 0))
        await pilot.pause()
        assert ed.save_all() == 1
        assert not ed.dirty_docs()

    _run(body)


# ── closing: never lose edits silently ───────────────────────────────────


def test_close_clean_doc_needs_no_prompt(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        ed.load(proj / "b.md")
        await pilot.pause()
        ed.request_close()
        await pilot.pause()
        assert ed.open_count == 1

    _run(body)


def test_close_dirty_doc_prompts_and_cancel_keeps_it(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        ed._area(ed.current_doc).insert("x", (0, 0))
        await pilot.pause()

        ed.request_close()
        await pilot.pause()
        assert isinstance(app.screen, tui.ConfirmScreen)
        assert ed.open_count == 1, "must not close while the prompt is up"

        app.screen.dismiss("cancel")
        await pilot.pause()
        assert ed.open_count == 1
        assert ed.is_dirty(ed.current_doc)

    _run(body)


def test_close_dirty_discard_does_not_write(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        before = (proj / "a.py").read_text()
        ed._area(ed.current_doc).insert("NOPE", (0, 0))
        await pilot.pause()

        ed.request_close()
        await pilot.pause()
        app.screen.dismiss("discard")
        await pilot.pause()
        assert ed.open_count == 0
        assert (proj / "a.py").read_text() == before

    _run(body)


def test_close_dirty_save_writes_then_closes(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        ed._area(ed.current_doc).insert("KEEP\n", (0, 0))
        await pilot.pause()

        ed.request_close()
        await pilot.pause()
        app.screen.dismiss("save")
        await pilot.pause()
        assert ed.open_count == 0
        assert (proj / "a.py").read_text().startswith("KEEP")

    _run(body)


# ── external (agent) writes ──────────────────────────────────────────────


def test_clean_buffer_auto_reloads_after_agent_write(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        doc = ed.current_doc
        assert not doc.changed_on_disk()

        doc.path.write_text("AGENT WROTE THIS\n")
        assert doc.changed_on_disk()

        ed.reload_if_unmodified(doc.path)
        await pilot.pause()
        assert ed._area(doc).text.startswith("AGENT WROTE")
        assert not ed.is_dirty(doc)

    _run(body)


def test_dirty_buffer_survives_agent_write_and_prompts_on_save(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        doc = ed.current_doc
        ed._area(doc).insert("MINE\n", (0, 0))
        await pilot.pause()

        # The agent rewrites it underneath us; our edits must not be clobbered.
        doc.path.write_text("THEIRS\n")
        ed.reload_if_unmodified(doc.path)
        await pilot.pause()
        assert ed._area(doc).text.startswith("MINE")

        assert ed.save() is False, "conflicting save must defer to a prompt"
        assert isinstance(app.screen, tui.ConfirmScreen)
        app.screen.dismiss("cancel")
        await pilot.pause()
        assert doc.path.read_text() == "THEIRS\n", "cancel must not write"

        ed.save()
        await pilot.pause()
        app.screen.dismiss("overwrite")
        await pilot.pause()
        assert doc.path.read_text().startswith("MINE")

    _run(body)


# ── find / go to line ────────────────────────────────────────────────────


@pytest.fixture
def findable(tmp_path: Path) -> Path:
    p = tmp_path / "find.txt"
    p.write_text("alpha beta\ngamma ALPHA delta\nepsilon\nalpha end\n")
    return p


def test_find_next_is_case_insensitive_and_wraps(findable):
    async def body(app, ed, pilot):
        ed.load(findable)
        await pilot.pause()
        area = ed._area(ed.current_doc)
        ed._last_query = "alpha"

        ed.find_next()
        await pilot.pause()
        assert area.selection.start == (1, 6)  # matches "ALPHA"
        ed.find_next()
        await pilot.pause()
        assert area.selection.start == (3, 0)
        ed.find_next()
        await pilot.pause()
        assert area.selection.start == (0, 0), "search must wrap to the top"

    _run(body)


def test_find_prev_moves_backwards(findable):
    """It used to re-select the current match: the cursor sits at the END of
    the selection, so a backward search anchored there found itself."""

    async def body(app, ed, pilot):
        ed.load(findable)
        await pilot.pause()
        area = ed._area(ed.current_doc)
        ed._last_query = "alpha"

        ed.find_next()
        await pilot.pause()
        first = area.selection.start
        ed.find_prev()
        await pilot.pause()
        assert area.selection.start != first, "find_prev must not stay put"

    _run(body)


def test_failed_search_leaves_cursor_alone(findable):
    async def body(app, ed, pilot):
        ed.load(findable)
        await pilot.pause()
        area = ed._area(ed.current_doc)
        ed._last_query = "no-such-string"
        before = area.selection
        ed.find_next()
        await pilot.pause()
        assert area.selection == before

    _run(body)


def test_goto_line_is_one_indexed_and_clamps(findable):
    async def body(app, ed, pilot):
        ed.load(findable)
        await pilot.pause()
        area = ed._area(ed.current_doc)

        ed.goto_line("3")
        assert area.cursor_location == (2, 0)
        ed.goto_line("99999")
        assert area.cursor_location[0] == area.document.line_count - 1
        ed.goto_line("0")
        assert area.cursor_location == (0, 0)
        ed.goto_line("not-a-number")  # must not raise

    _run(body)


def test_prompt_opens_and_closes(findable):
    async def body(app, ed, pilot):
        ed.load(findable)
        await pilot.pause()
        prompt = app.query_one("#editor-prompt", tui.EditorPrompt)
        assert not prompt.display

        ed.open_find()
        await pilot.pause()
        assert prompt.display and ed._prompt_mode == "find"

        ed.close_prompt()
        await pilot.pause()
        assert not prompt.display and ed._prompt_mode == ""

        ed.open_goto()
        await pilot.pause()
        assert ed._prompt_mode == "goto"
        prompt.value = "2"
        await prompt.action_submit()
        await pilot.pause()
        assert ed._area(ed.current_doc).cursor_location == (1, 0)
        assert not prompt.display

    _run(body)


# ── paging ───────────────────────────────────────────────────────────────


def test_paging_wraps_both_ways(proj):
    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        ed.load(proj / "b.md")
        await pilot.pause()
        start = ed.current_doc.path.name

        ed.page(1)
        await pilot.pause()
        assert ed.current_doc.path.name != start
        ed.page(-1)
        await pilot.pause()
        assert ed.current_doc.path.name == start

    _run(body)


def test_language_detection_by_name_and_suffix():
    assert tui._detect_language(Path("x.py")) == "python"
    assert tui._detect_language(Path("x.md")) == "markdown"
    assert tui._detect_language(Path("x.tsx")) == "javascript"
    assert tui._detect_language(Path("Dockerfile")) == "bash"
    assert tui._detect_language(Path("x.unknown")) is None


def test_binary_sniff():
    assert tui.FileEditorPanel._looks_binary(b"\x00\x01\x02")
    assert tui.FileEditorPanel._looks_binary(bytes(range(32)) * 40)
    assert not tui.FileEditorPanel._looks_binary(b"def f():\n    return 1\n")
    assert not tui.FileEditorPanel._looks_binary(b"")
    assert not tui.FileEditorPanel._looks_binary("héllo wörld\n".encode())


# ── app-level integration: keys must do what the help says ───────────────


def _run_app(coro_fn, cwd: Path, size: tuple[int, int] = (120, 32)):
    """Boot the real RyuTUI in *cwd* and drive it via the pilot."""
    import os

    async def _main():
        app = tui.RyuTUI()
        async with app.run_test(size=size) as pilot:
            if app._startup_error:
                pytest.skip(f"Ryu backend unavailable: {app._startup_error}")
            await coro_fn(app, app.query_one("#editor", tui.FileEditorPanel), pilot)

    prev = Path.cwd()
    os.chdir(cwd)
    try:
        asyncio.run(_main())
    finally:
        os.chdir(prev)


def test_escape_does_not_close_the_file(proj):
    """The regression that mattered most: esc was bound to 'close document',
    so the most reflexive key in the UI silently discarded unsaved edits."""

    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        assert ed.open_count == 1

        await pilot.press("escape")
        await pilot.pause()
        assert ed.open_count == 1, "ESC MUST NOT CLOSE THE DOCUMENT"
        assert app.query_one("#center", ContentSwitcher).current == "conversation"

    _run_app(body, proj)


def test_editor_takes_focus_on_open(proj):
    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        assert app.focused is ed._area(ed.current_doc)

    _run_app(body, proj)


def test_ctrl_e_toggles_editor_even_from_the_chat_input(proj):
    """TextArea binds ctrl+e to 'end of line', so the documented
    'ctrl+e = editor' did nothing whenever the chat input had focus."""

    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        center = app.query_one("#center", ContentSwitcher)

        await pilot.press("escape")
        await pilot.pause()
        assert center.current == "conversation"
        assert isinstance(app.focused, tui.ChatInput)

        await pilot.press("ctrl+e")
        await pilot.pause()
        assert center.current == "editor"

    _run_app(body, proj)


def test_ctrl_s_and_ctrl_w_work_as_keystrokes(proj):
    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        ed._area(ed.current_doc).insert("# hdr\n", (0, 0))
        await pilot.pause()

        await pilot.press("ctrl+s")
        await pilot.pause()
        assert not ed.is_dirty(ed.current_doc)
        assert (proj / "a.py").read_text().startswith("# hdr")

        await pilot.press("ctrl+w")
        await pilot.pause()
        assert ed.open_count == 0

    _run_app(body, proj)


def test_quit_prompts_when_buffers_are_dirty(proj):
    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        ed._area(ed.current_doc).insert("x", (0, 0))
        await pilot.pause()

        await pilot.press("ctrl+q")
        await pilot.pause()
        assert isinstance(app.screen, tui.ConfirmScreen), "quit must not drop edits"
        app.screen.dismiss("cancel")
        await pilot.pause()
        assert app.is_running

        for doc in list(ed._docs):
            ed._close_doc(doc)

    _run_app(body, proj)


def test_ctrl_d_no_longer_quits(proj):
    """ctrl+d sat one key from ctrl+s and is EOF/delete muscle memory."""

    async def body(app, ed, pilot):
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert app.is_running

    _run_app(body, proj)


def test_document_body_is_actually_visible(proj):
    """ContentSwitcher.watch_current raises NoMatches if the child has not
    finished mounting — and it raises *after* storing the reactive, so the
    watcher never re-runs and the document keeps display=False. The editor
    then renders as an empty box with a perfectly correct tab strip and
    status line above it, which is a maddening way to lose a whole pane."""

    async def body(app, ed, pilot):
        ed.load(proj / "a.py")
        await pilot.pause()
        area = ed._area(ed.current_doc)
        assert area.display, "the active document must be displayed"
        assert area.size.height > 0 and area.size.width > 0, "document has no area"

        # And it stays true when switching tabs.
        ed.load(proj / "b.md")
        await pilot.pause()
        second = ed._area(ed.current_doc)
        assert second.display and second.size.height > 0
        assert not area.display, "the inactive document must be hidden"

        ed.page(-1)
        await pilot.pause()
        assert area.display and area.size.height > 0
        assert not second.display

    _run(body)


def test_status_line_never_overflows_its_pane(proj):
    """It reports path + language + Ln/Col + newline + state + hints, which
    does not fit a narrow centre column — so it sheds fields instead of
    clipping mid-word."""

    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        await pilot.pause()
        status = app.query_one("#editor-status", tui.Static)
        text = str(status.content)
        assert len(text) <= status.size.width, f"{len(text)} > {status.size.width}: {text!r}"
        # The most important field survives the trimming at a usable width.
        assert "Ln 1, Col 1" in text

    _run_app(body, proj, size=(160, 32))


def test_status_line_fits_even_an_absurdly_narrow_pane(proj):
    """The centre column really can shrink to a handful of cells."""

    async def body(app, ed, pilot):
        app._open_file_path(proj / "a.py")
        await pilot.pause()
        await pilot.pause()
        status = app.query_one("#editor-status", tui.Static)
        text = str(status.content)
        assert len(text) <= status.size.width, f"{len(text)} > {status.size.width}: {text!r}"

    _run_app(body, proj, size=(80, 24))
