# Ryu — Suggested Features & Development Enhancements

Organized by category, with effort estimates and impact ratings.

---

## 1. Core Intelligence Enhancements

### 1.1 Streaming API Responses
**Description:** Currently the entire API response is buffered before display. Stream tokens as they arrive for a significantly better user experience.  
**Implementation:** Switch from `httpx.Client.post()` to streaming with `httpx.Client.stream()`. Parse SSE events, yield text deltas to the TUI in real-time. Tool use blocks would still be processed after stream completes.  
**Impact:** HIGH — dramatically improves perceived responsiveness  
**Effort:** 6-8 hours  

### 1.2 Conversation Branching / Retry
**Description:** Allow the user to go back to a previous point in the conversation and try a different path. "Undo" at the conversation level.  
**Implementation:** Maintain a conversation tree (not just a list). Store branch points. Allow `retry` command that pops the last assistant response and re-sends.  
**Impact:** MEDIUM — useful when the model goes down a wrong path  
**Effort:** 4-6 hours  

### 1.3 Multi-Model Support
**Description:** Support switching between models mid-conversation (e.g., use a fast model for simple tasks, a powerful model for complex ones).  
**Implementation:** Add `model` parameter to config that supports a list. Add a `/model` command or auto-select based on task complexity. The system prompt and tool schemas remain the same.  
**Impact:** MEDIUM — cost optimization and speed  
**Effort:** 3-4 hours  

### 1.4 Reasoning / Extended Thinking Support
**Description:** Enable Claude's extended thinking feature for complex problems. The model can "think" before responding with tool calls.  
**Implementation:** Add `thinking` budget to API payload. Surface thinking blocks in the TUI (collapsible). Already partially supported — `_handle_response` has a `thinking` block handler.  
**Impact:** HIGH — better solutions for complex tasks  
**Effort:** 2-3 hours  

### 1.5 Automatic Context Summarization
**Description:** Instead of requiring the model to call `compact`, automatically detect when context is approaching limits and trigger compaction proactively.  
**Implementation:** Before each API call, check `count_tokens_estimate`. If approaching threshold, inject a "please compact" user message or auto-trigger the compaction flow.  
**Impact:** MEDIUM — prevents context overflow failures  
**Effort:** 2 hours  

---

## 2. Tool System Enhancements

### 2.1 Web Search / URL Fetch Tool
**Description:** Allow the model to fetch web pages, documentation, or search results.  
**Implementation:** Add a `web_fetch` tool that uses `httpx` to GET a URL and returns the text content (stripped HTML → markdown). Optionally integrate a search API (DuckDuckGo, Brave Search).  
**Impact:** HIGH — enables research, documentation lookup, and staying current  
**Effort:** 4-6 hours  

### 2.2 File Tree / Project Structure Tool  
**Description:** A `tree` tool that returns the project's file structure, respecting `.gitignore`.  
**Implementation:** Walk the directory tree, filter by `.gitignore` patterns, return a formatted tree. Include file sizes and last-modified times optionally.  
**Impact:** MEDIUM — saves the model from running `find` or `tree` via bash  
**Effort:** 2 hours  

### 2.3 Grep / Code Search Tool
**Description:** Semantic-aware code search that's more efficient than `bash: grep -r`.  
**Implementation:** A `search` tool with options for regex, literal, file type filtering, and context lines. Returns results with file paths and line numbers. Could use `ripgrep` as backend.  
**Impact:** MEDIUM — faster and more focused than bash grep  
**Effort:** 2-3 hours  

### 2.4 Git Diff / Status Tool
**Description:** Dedicated tool for viewing git status, diffs, and log without bash.  
**Implementation:** `git_status`, `git_diff`, `git_log` tools that return formatted output. Could include semantic diff (function-level changes).  
**Impact:** LOW — achievable through bash, but cleaner  
**Effort:** 2 hours  

### 2.5 Image / Screenshot Tool
**Description:** Allow the model to view images (screenshots, diagrams, UI mockups) via Claude's vision capability.  
**Implementation:** Accept image file paths or URLs, encode as base64, send as image content blocks in the message. Add an `image_view` tool.  
**Impact:** MEDIUM — enables UI development, diagram analysis  
**Effort:** 3-4 hours  

### 2.6 Interactive Process Tool
**Description:** Support long-running or interactive processes (dev servers, REPLs, debuggers).  
**Implementation:** A `process_start` / `process_send` / `process_read` / `process_stop` tool set. Use `pexpect` or `asyncio.subprocess` for interaction. Manage a pool of running processes.  
**Impact:** HIGH — enables debugging, testing, and development server management  
**Effort:** 8-12 hours  

### 2.7 Diff-Based File Editing
**Description:** Instead of `str_replace` (which requires exact string matches), support unified diff format for edits.  
**Implementation:** A `patch` tool that accepts unified diff format and applies it to a file. More natural for the model and handles multi-site edits better.  
**Impact:** MEDIUM — reduces "string not found" errors  
**Effort:** 4 hours  

---

## 3. TUI Enhancements

### 3.1 Markdown Rendering
**Description:** Render assistant responses with proper markdown formatting (bold, italic, code blocks, lists, headers).  
**Implementation:** Use Textual's `Markdown` widget or `rich` markdown rendering. Parse assistant text blocks as markdown before display.  
**Impact:** HIGH — dramatically improves readability  
**Effort:** 3-4 hours  

### 3.2 Syntax-Highlighted Code Blocks
**Description:** Code blocks in responses should have syntax highlighting.  
**Implementation:** Detect fenced code blocks in assistant output, extract language hint, render with `rich.syntax` or Textual's syntax highlighting.  
**Impact:** HIGH — essential for a coding assistant  
**Effort:** 3-4 hours  

### 3.3 Collapsible Tool Output
**Description:** Tool blocks should be collapsible/expandable. Most tool outputs are verbose and clutter the conversation.  
**Implementation:** Use Textual's `Collapsible` widget. Show tool name and a one-line summary; expand to see full output.  
**Impact:** MEDIUM — cleaner conversation view  
**Effort:** 2-3 hours  

### 3.4 Split Pane / File Viewer
**Description:** A side panel that shows the current file being edited, updating in real-time as edits are applied.  
**Implementation:** Add a toggleable side panel with file content, syntax highlighted. Update on each `str_replace` / `multi_file_edit` tool execution.  
**Impact:** MEDIUM — provides visual feedback on changes  
**Effort:** 6-8 hours  

### 3.5 Command Palette
**Description:** A searchable command palette (like VS Code's Ctrl+Shift+P) for quick access to actions.  
**Implementation:** Use Textual's built-in command palette support. Register actions like "clear context", "list tasks", "show config", "change model", "toggle side panel".  
**Impact:** LOW — nice to have  
**Effort:** 2-3 hours  

### 3.6 Multi-Line Input with Shift+Enter
**Description:** Currently Enter submits. Support Shift+Enter for newlines in the input.  
**Implementation:** Already partially there with `TextArea`. Modify `_on_key` to only submit on plain Enter, allow Shift+Enter for newlines.  
**Impact:** MEDIUM — enables pasting multi-line code snippets  
**Effort:** 30 min  

### 3.7 Input History (Up/Down Arrow)
**Description:** Navigate through previous inputs with up/down arrows.  
**Implementation:** Maintain a list of previous inputs. Override up/down key handlers in `ChatInput` when cursor is at top/bottom of the text area.  
**Impact:** MEDIUM — standard terminal UX expectation  
**Effort:** 1-2 hours  

### 3.8 Progress Indicators
**Description:** Show a spinner or progress bar while waiting for API responses and during long tool executions.  
**Implementation:** Use Textual's `LoadingIndicator` or a custom spinner widget. Show during API calls and tool execution.  
**Impact:** MEDIUM — better UX feedback  
**Effort:** 1-2 hours  

### 3.9 Notification System
**Description:** Desktop notifications when a long-running task completes (especially useful when the user switches to another window).  
**Implementation:** Use `plyer` or system-native notification APIs. Trigger on task completion or when the model finishes a long tool chain.  
**Impact:** LOW — quality of life  
**Effort:** 1-2 hours  

---

## 4. Context & Memory Enhancements

### 4.1 Codebase Indexing / Semantic Search
**Description:** Index the project's codebase for semantic search. The model can ask "find all functions that handle authentication" instead of grepping.  
**Implementation:** On project init or on-demand, walk the codebase, extract symbols (functions, classes, imports), store in a lightweight index (SQLite or JSON). Optionally use embeddings for semantic similarity.  
**Impact:** HIGH — game-changer for large codebases  
**Effort:** 12-16 hours  

### 4.2 Persistent Session Memory
**Description:** Remember key facts across sessions — user preferences, project architecture decisions, common patterns, error histories.  
**Implementation:** Extend `metadata.json` or add a `memory.json` that stores structured facts. Include relevant memories in the system prompt. Allow the model to write memories via a `remember` tool.  
**Impact:** HIGH — continuity across sessions  
**Effort:** 4-6 hours  

### 4.3 Smart Context Loading
**Description:** When focusing on a task or starting a conversation, automatically load relevant files based on the topic.  
**Implementation:** Analyze the user's message for file references, function names, or topics. Cross-reference with the codebase index (4.1) to pre-load relevant context.  
**Impact:** MEDIUM — reduces back-and-forth file reading  
**Effort:** 4-6 hours  

### 4.4 Conversation Export / Import
**Description:** Export the current conversation to a file (markdown, JSON) and import it later.  
**Implementation:** Add `export_conversation` and `import_conversation` tools. Export as markdown with tool calls inline. Import parses back into message format.  
**Impact:** LOW — useful for documentation and review  
**Effort:** 2-3 hours  

---

## 5. Workflow Enhancements

### 5.1 Project Templates / Init
**Description:** A `ryu init` command that sets up a new project with `.ryu/` directory, default config, and optionally analyzes the existing codebase to populate metadata.  
**Implementation:** Interactive setup wizard or `ryu init --auto` that scans the project. Detect language, framework, build system. Populate metadata.json automatically.  
**Impact:** MEDIUM — smoother onboarding  
**Effort:** 3-4 hours  

### 5.2 Task Templates
**Description:** Pre-built task templates for common workflows (bug fix, feature implementation, refactor, code review, migration).  
**Implementation:** Template YAML files that expand into task hierarchies. `task_template apply bug-fix` creates a standard set of subtasks.  
**Impact:** LOW — saves time on repetitive workflows  
**Effort:** 3-4 hours  

### 5.3 Automated Test Running
**Description:** After code modifications, automatically run relevant tests and report results.  
**Implementation:** Detect the project's test framework (`pytest`, `jest`, `go test`, etc.). After file edits, offer to run affected tests. A `test` tool that intelligently selects and runs tests.  
**Impact:** HIGH — catches bugs before claiming done  
**Effort:** 4-6 hours  

### 5.4 PR/MR Generation
**Description:** Generate a pull request description from the work done in a session.  
**Implementation:** After a series of changes, summarize what was done (from task history and git diff), generate a PR description in markdown, and optionally create the PR via GitHub/GitLab CLI.  
**Impact:** MEDIUM — saves manual PR writing  
**Effort:** 3-4 hours  

### 5.5 Daemon / Watch Mode
**Description:** Run Ryu as a background daemon that watches for file changes and provides automatic suggestions, linting, or test running.  
**Implementation:** Use `watchdog` to monitor the project directory. On file changes, run configured checks (lint, type check, tests). Surface results via TUI notification or a separate log.  
**Impact:** LOW — nice for continuous development  
**Effort:** 8-12 hours  

---

## 6. Collaboration & Integration

### 6.1 MCP (Model Context Protocol) Server
**Description:** Expose Ryu's capabilities as an MCP server so it can be used by other AI tools and IDEs.  
**Implementation:** Implement the MCP server spec. Expose tools as MCP resources. Allow external clients to connect and use Ryu's tool execution engine.  
**Impact:** HIGH — interoperability with the broader AI tooling ecosystem  
**Effort:** 12-16 hours  

### 6.2 MCP Client Support
**Description:** Allow Ryu to connect to MCP servers to gain additional tools (database access, browser automation, etc.).  
**Implementation:** Add MCP client capability. Discover available tools from connected servers. Merge external tool schemas with Ryu's built-in tools.  
**Impact:** HIGH — extensibility without code changes  
**Effort:** 8-12 hours  

### 6.3 VS Code Extension
**Description:** A VS Code extension that communicates with Ryu for inline code suggestions, refactoring, and chat.  
**Implementation:** Extension that launches Ryu as a subprocess or connects via MCP. Provides a chat panel, inline code actions, and context from the editor.  
**Impact:** HIGH — meets developers where they are  
**Effort:** 20-40 hours  

### 6.4 Git Hooks Integration
**Description:** Install git hooks that run Ryu for pre-commit checks, commit message generation, or pre-push validation.  
**Implementation:** `ryu hooks install` command that sets up `.git/hooks/`. Pre-commit: lint + type check. Commit-msg: auto-generate from diff. Pre-push: run tests.  
**Impact:** LOW — nice automation  
**Effort:** 4-6 hours  

---

## 7. Multi-Agent & Advanced

### 7.1 Sub-Agent Spawning
**Description:** Allow the main agent to spawn sub-agents for parallel work. Each sub-agent gets its own context and tool access.  
**Implementation:** A `spawn_agent` tool that creates a new `Ryu` instance with a focused prompt and limited tools. Results are collected and returned to the parent agent.  
**Impact:** HIGH — enables parallel exploration and divide-and-conquer  
**Effort:** 12-16 hours  

### 7.2 Critic / Review Agent
**Description:** Automatically run a second agent pass that reviews the first agent's work.  
**Implementation:** After a task is marked complete, spawn a review agent with a critic prompt. The reviewer checks code quality, correctness, edge cases, and security. Results are surfaced before final completion.  
**Impact:** HIGH — catches mistakes  
**Effort:** 6-8 hours  

### 7.3 Plugin System
**Description:** Allow third-party plugins that add tools, modify prompts, or extend the TUI.  
**Implementation:** Define a plugin interface (`register_tool`, `modify_system_prompt`, `add_widget`). Discover plugins from a `plugins/` directory or pip-installed packages.  
**Impact:** MEDIUM — extensibility for the community  
**Effort:** 12-16 hours  

### 7.4 Cost Tracking
**Description:** Track API usage costs per session, per project, and over time.  
**Implementation:** Parse token counts from API responses. Calculate costs based on model pricing (configurable). Store in `.ryu/usage.json`. Display in status bar. Add daily/weekly/monthly summaries.  
**Impact:** MEDIUM — budget awareness  
**Effort:** 3-4 hours  

---

## Priority Matrix

### Do First (High Impact, Low Effort)
| Feature | Impact | Effort |
|---------|--------|--------|
| 3.6 Multi-line input | MEDIUM | 30 min |
| 1.4 Extended thinking | HIGH | 2-3 hrs |
| 1.5 Auto context summarization | MEDIUM | 2 hrs |
| 3.8 Progress indicators | MEDIUM | 1-2 hrs |
| 3.7 Input history | MEDIUM | 1-2 hrs |
| 7.4 Cost tracking | MEDIUM | 3-4 hrs |

### Do Next (High Impact, Medium Effort)
| Feature | Impact | Effort |
|---------|--------|--------|
| 1.1 Streaming responses | HIGH | 6-8 hrs |
| 3.1 Markdown rendering | HIGH | 3-4 hrs |
| 3.2 Syntax highlighting | HIGH | 3-4 hrs |
| 2.1 Web search/fetch | HIGH | 4-6 hrs |
| 4.2 Persistent memory | HIGH | 4-6 hrs |
| 5.3 Auto test running | HIGH | 4-6 hrs |

### Strategic Investments (High Impact, High Effort)
| Feature | Impact | Effort |
|---------|--------|--------|
| 4.1 Codebase indexing | HIGH | 12-16 hrs |
| 6.1 MCP server | HIGH | 12-16 hrs |
| 6.2 MCP client | HIGH | 8-12 hrs |
| 7.1 Sub-agent spawning | HIGH | 12-16 hrs |
| 7.2 Critic agent | HIGH | 6-8 hrs |
| 2.6 Interactive processes | HIGH | 8-12 hrs |
