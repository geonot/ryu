# Changelog
- **[78]** (2026-04-04 06:35) status bar: keep version at start, remove cwd, format: v77 │ bedrock:sonnet-4-6 │ sys:code │ ctx:1,234 │ $0.0012 │ 4/3/26 22:47
- **[77]** (2026-04-04 06:28) add cost tracking to core.py send_message calls + inline REPL cost display
- **[76]** (2026-04-04 06:23) status bar: remove RYU label, shorten date M/D/YY, add cost display; track cost in TUI message loop
- **[75]** (2026-04-04 05:45) fix BedrockBackend bearer token auth and alias resolution - use self._model_id instead of self.config.model
- **[74]** (2026-04-04 05:07) bedrock backend: all integration tests pass, ryu CLI compatible
- **[73]** (2026-04-04 05:06) implement AWS Bedrock backend with boto3 Converse API support - complete test suite passing
- **[72]** (2026-04-04 05:04) implement AWS Bedrock backend with boto3 Converse API support
- **[71]** (2026-04-04 04:39) set qwen/qwen3.6-plus:free as default model for OpenRouter backend
- **[70]** (2026-02-27 18:21) Add 429 retry with key rotation for Google backend
- **[69]** (2026-02-27 18:09) Add key rotation to GoogleBackend: fallback to ~/.gemini/valid.keys, rotate on auth errors

- Load keys from GOOGLE_API_KEY / GEMINI_API_KEY env, config.google_api_key, or ~/.gemini/valid.keys
- Rotate through keys on any API error, tracking failed keys
- Print feedback to stderr on each key failure and when all keys exhausted
- Skip failed keys when rotating, re-initialize client with new key
- **[68]** (2026-02-27 06:42) Fix slot validation and ledger entry errors

1. Fix LedgerEntry autoincrement: Add autoincrement=True to id column
   - Without this, SQLite doesn't auto-generate primary keys
   
2. Fix slot grid validation: Change from column-major to row-major
   - Grid is generated as grid[row][col] but validation expected grid[col][row]
   - Now validates 5x3 grid correctly
   
3. Fix LedgerEntry metadata column name in enhanced_spin_endpoint.py
   - Changed metadata= to meta= to match model column name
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
