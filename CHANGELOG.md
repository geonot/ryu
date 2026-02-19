# Changelog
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
