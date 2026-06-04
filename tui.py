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
from textual.containers import ScrollableContainer, Vertical
from textual.markup import escape
from textual.message import Message
from textual.widgets import Collapsible, Static, TextArea

from ryu_ai import Ryu
from ryu_ai.core import ToolAction, interpret_tool_result


def _copy_to_system_clipboard(text: str) -> None:
    """Write *text* to the system clipboard via pyperclip (xclip/xsel/pbcopy)."""
    try:
        import pyperclip  # type: ignore[import]
        pyperclip.copy(text)
    except Exception:
        pass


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

    def __init__(self, content: str, role: str = "user") -> None:
        super().__init__(content, read_only=True, show_line_numbers=False, soft_wrap=True, language=None)
        self.role = role

    def get_content_height(self, container, viewport, width: int) -> int:
        """Return wrapped line count so height:auto expands correctly."""
        # After the first layout the wrapped_document is populated and reliable.
        wh = self.wrapped_document.height
        if wh > 1:
            return wh
        # Before layout (width unknown / 0) fall back to a conservative estimate:
        # count raw newlines in the document so we're never smaller than needed.
        raw_lines = self.document.line_count
        if width > 1:
            # Estimate wrapped lines by dividing each source line by the available
            # width (minus 1 for the cursor column TextArea reserves).
            usable = max(1, width - 1)
            estimated = 0
            for i in range(raw_lines):
                line_len = len(self.document.get_line(i))
                estimated += max(1, -(-line_len // usable))  # ceiling division
            return max(estimated, raw_lines)
        return max(raw_lines, 1)

    def on_resize(self, event) -> None:  # type: ignore[override]
        """Re-wrap on resize so the height stays accurate as the terminal resizes."""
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
    def __init__(self, tool_name: str, output: str | None = None) -> None:
        self.tool_name = tool_name
        self.output = output
        self._collapsible: Collapsible | None = None
        super().__init__()
        self.border_title = escape(tool_name.split("(")[0])

    def compose(self) -> ComposeResult:
        summary = self._get_summary()
        content = self.output or "..."
        self._collapsible = Collapsible(
            ToolOutput(content),
            title=summary,
            collapsed=True
        )
        yield self._collapsible

    def _get_summary(self) -> str:
        if self.output is None:
            return "running..."
        if not self.output:
            return "completed (no output)"
        lines = self.output.split("\n")
        first_line = lines[0][:80]
        if len(lines[0]) > 80 or len(lines) > 1:
            first_line += "..."
        return escape(first_line)

    def update_output(self, output: str) -> None:
        self.output = output
        if self._collapsible:
            self._collapsible.title = self._get_summary()
            output_widget = self._collapsible.query_one(ToolOutput)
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
        wh = self.wrapped_document.height
        if wh > 1:
            return wh
        raw_lines = self.document.line_count
        if width > 1:
            usable = max(1, width - 1)
            estimated = 0
            for i in range(raw_lines):
                line_len = len(self.document.get_line(i))
                estimated += max(1, -(-line_len // usable))
            return max(estimated, raw_lines)
        return max(raw_lines, 1)

    def on_resize(self, event) -> None:  # type: ignore[override]
        self._rewrap_and_refresh_virtual_size()
        self.refresh(layout=True)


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
        await super()._on_key(event)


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
        padding: 1 2;
        scrollbar-size: 1 1;
        background: #0a0a12;
        scrollbar-color: #333355;
        scrollbar-background: #0a0a12;
    }
    
    MessageBlock {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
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
        margin: 1 0 0 0;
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
    
    SummaryCard {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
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
        padding: 0 1;
    }
    
    #input-container {
        height: auto;
        max-height: 12;
        dock: bottom;
        padding: 0 1 1 1;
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
    """

    BINDINGS = [
        Binding("ctrl+d", "quit", "Quit"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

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
        yield ConversationPane(id="conversation")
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
        self.query_one("#user-input", ChatInput).focus()
        self.set_interval(30, self._refresh_clock)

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

    def _add_message(self, content: str, role: str) -> None:
        pane = self.query_one("#conversation", ConversationPane)
        block = MessageBlock(content, role)
        block.add_class(role)
        block.border_title = "user" if role == "user" else "assistant"
        pane.mount(block)
        pane.scroll_end(animate=False)
        # Don't steal focus from the input while the agent is running
        if not self._processing:
            self.query_one("#user-input", ChatInput).focus()

    def _add_summary_card(self, content: str, title: str = "complete") -> None:
        """Mount a green summary card — used for task_complete and finish."""
        pane = self.query_one("#conversation", ConversationPane)
        card = SummaryCard(content)
        card.border_title = title
        pane.mount(card)
        pane.scroll_end(animate=False)

    def _add_tool(self, tool_name: str, output: str | None = None) -> ToolBlock:
        pane = self.query_one("#conversation", ConversationPane)
        block = ToolBlock(tool_name, output)
        pane.mount(block)
        pane.scroll_end(animate=False)
        return block

    def _update_tool(self, block: ToolBlock, output: str) -> None:
        block.update_output(output)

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
                if result.startswith("__ROLLBACK__:"):
                    body = result[len("__ROLLBACK__:"):]
                    self._add_summary_card(body, title="rollback")
                    self._update_status()
                    self.set_timer(0.4, self._do_restart)
                    return
                self._add_message(result, "assistant")
                self._update_status()
        except Exception as e:
            self._add_message(f"Command error: {str(e)}", "assistant")
        finally:
            self._set_processing(False)

    @work(exclusive=True)
    async def _process_message(self, text: str) -> None:
        self._set_processing(True)
        try:
            self.ryu.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})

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

            for tool_use in tool_uses:
                tool_id = tool_use.get("id")
                tool_name = tool_use.get("name")
                tool_input = tool_use.get("input", {}) or {}

                if tool_name == "clear_context":
                    tool_desc = self.ryu.tool_executor.format_tool_call(tool_name, tool_input)
                    self._add_tool(tool_desc, "Context cleared")
                    self.ryu.tool_executor.exec_tool(tool_use)
                    context_cleared = True
                    break

                if tool_name == "compact":
                    tool_desc = self.ryu.tool_executor.format_tool_call(tool_name, tool_input)
                    tb = self._add_tool(tool_desc)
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
                    tool_desc = self.ryu.tool_executor.format_tool_call(tool_name, tool_input)
                    tb = self._add_tool(tool_desc)
                    prompt = tool_input.get("prompt", "Input required:")
                    self._update_tool(tb, f"Waiting for input: {prompt}")
                    user_response = await self._get_user_input_async(prompt)
                    self._update_tool(tb, f"User: {user_response[:100]}")
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": user_response})
                    continue

                tool_desc = self.ryu.tool_executor.format_tool_call(tool_name, tool_input)
                tb = self._add_tool(tool_desc)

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
                    pane = self.query_one("#conversation", ConversationPane)
                    pane.remove_children()
                    self._add_message("Context focused on task.", "assistant")
                    self._update_status()
                    self._process_message("Focused on task. Begin work.")
                    return

                if sig.action is ToolAction.FINISH:
                    self._update_tool(tb, "Finished ✓")
                    self._add_summary_card(sig.payload, title="finish")
                    self._update_status()
                    # Context preserved — just stop the loop
                    return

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
                # clear_context was explicitly called — wipe the screen
                pane = self.query_one("#conversation", ConversationPane)
                pane.remove_children()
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
