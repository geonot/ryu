# Changelog
- **[61]** (2026-02-17 10:36) Implement collapsible tool output (ENHANCEMENTS 3.3)

- Add ToolOutput widget for scrollable content with max-height
- Refactor ToolBlock to use Textual's Collapsible widget
- Show one-line summary when collapsed, full output when expanded
- Extract tool name (before parentheses) for border title
- Add update_output method for dynamic updates after tool execution
