# Changelog
- **[67]** (2026-02-26 21:08) fix: handle None tool arguments in OpenRouter/Google backends

Some models return None for tool call arguments, causing json.loads(None)
to raise TypeError. Added null check and TypeError to exception handling.
- **[65]** (2026-02-23 23:12) Save and install latest changes
- **[64]** (2026-02-23 23:12) Fix focus_task 400 error: tool_result without prior tool_use after context clear. Changed _focus_on_task to _build_focus_message (returns message text only, no side effects). focus_task now returns __FOCUS_TASK__ sentinel handled in main loop, which properly clears messages and starts fresh API call - same pattern as compact and clear_context. Also added sentinel passthrough in sequence tool.
- **[62]** (2026-02-19 01:09) Fix MarkupError in TUI by escaping markup characters in all displayed content

Textual's markup parser was interpreting `[`, `]`, and `?` characters in tool output
as markup syntax. Added `from textual.markup import escape` and applied it to:
- MessageBlock content
- ToolOutput content
- ToolBlock summary text
- Startup config display
- API error messages

This prevents SQL queries and other text containing special characters from causing
MarkupError exceptions.
- **[61]** (2026-02-17 10:36) Implement collapsible tool output (ENHANCEMENTS 3.3)

- Add ToolOutput widget for scrollable content with max-height
- Refactor ToolBlock to use Textual's Collapsible widget
- Show one-line summary when collapsed, full output when expanded
- Extract tool name (before parentheses) for border title
- Add update_output method for dynamic updates after tool execution
