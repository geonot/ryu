# Ryu — Comprehensive Code Review & System Analysis

**Version:** 56  
**Date:** 2025-02-16  
**Codebase:** 2,239 LOC across 2 Python modules (`ryu_ai.py`: 1,751, `tui.py`: 488)

---

## 1. Architecture Overview

Ryu is a minimal AI agent built on Anthropic's Claude API, delivered through a custom proxy layer. It provides:

- **CLI mode** (`ryu-cli`): Standard REPL + non-interactive `-x` execution
- **TUI mode** (`ryu` / `ryu-ai`): Textual-based terminal UI
- **Tool system**: 22 tools exposed to the model for file I/O, shell execution, task management, context management, and self-upgrade
- **Task decomposition**: Hierarchical task system with YAML-backed persistence in `.ryu/tasks/`
- **Proxy rotation**: Load balancing across multiple proxy subdomains with retry logic for 429/503/connection errors
- **Context management**: Compaction and crashover mechanisms for long conversations

### Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| `ryu_ai.py` | Core engine: Config, APIClient, Ryu class (tool execution, conversation loop, task system) |
| `tui.py` | Textual TUI: Chat interface, message rendering, async tool execution wrapper |
| `tools.json` | Tool schema definitions sent to the API |
| `templates/system_prompt.jinja` | Default coding system prompt (manual template substitution, not Jinja2) |
| `templates/planner_prompt.jinja` | First-message planner prompt for task decomposition |

---

## 2. Strengths

### What Works Well
1. **Proxy rotation with retry logic** — Robust handling of 429/503/connection errors with backoff
2. **Hierarchical task system** — Clean decomposition model with automatic parent completion
3. **Dual interface** — CLI for scripting, TUI for interactive use
4. **Context management** — Compaction, crashover, and focus_task for long sessions
5. **Self-upgrade capability** — The `finish`/`upgrade` tools with lint and smoke tests
6. **Tool formatting** — Clean, concise tool call display in `_format_tool_call`
7. **Composed tool support** — Extensible pattern for building higher-level tools from primitives

---

## 3. Bugs & Issues

### 3.1 CRITICAL

#### B1: `str_replace_based_edit_tool` `create` refuses to overwrite existing files
**Location:** `ryu_ai.py`, `_exec_tool_do`, `str_replace_based_edit_tool` create handler  
**Issue:** Returns error if file exists. The model frequently uses `create` to write files that may already exist. This forces the model to use `str_replace` or `bash` workarounds.  
**Impact:** The model regularly encounters "Error: File already exists" and must use fallbacks.  
**Fix:** Add an `overwrite` option or simply allow create to overwrite (matching typical editor behavior).

#### B2: Undo history uses fragile `getattr` pattern
**Location:** `ryu_ai.py`, `str_replace` and `insert` handlers  
**Issue:** `_undo_history` is initialized via `getattr(self, "_undo_history", {})` which is inconsistent — sometimes re-creates an empty dict, losing history. The `multi_file_edit` handler also has its own initialization: `if not hasattr(self, "_undo_history"): self._undo_history = {}`  
**Impact:** Undo can silently fail or lose history between operations.  
**Fix:** Initialize `_undo_history` in `__init__`.

#### B3: TUI `_execute_compaction` runs in thread but calls `send_user_message` (CLI method)
**Location:** `tui.py`, line in `_handle_response` where compaction is triggered  
**Issue:** `await asyncio.to_thread(self.ryu._execute_compaction, compaction_summary)` — this calls `_execute_compaction` which internally calls `self.send_user_message()`, the synchronous CLI method. In the TUI, this bypasses the async message flow and won't render correctly.  
**Impact:** Compaction in TUI may hang, produce invisible output, or fail silently.  
**Fix:** Implement TUI-native compaction handling.

### 3.2 HIGH

#### B4: Token count estimation is naive
**Location:** `ryu_ai.py`, `count_tokens_estimate`  
**Issue:** `len(json.dumps(messages)) // 3` — this is a very rough estimate. JSON serialization overhead (keys, braces, escaping) inflates the count. Real token count can be 30-50% different.  
**Impact:** Compaction may trigger too early or too late. Context overflow is possible.  
**Fix:** Use `tiktoken` or the API's token counting endpoint for accurate counts.

#### B5: `save` tool uses `Path.cwd()` but `upgrade` uses `Path(__file__).parent`
**Location:** `ryu_ai.py`, `save` vs `upgrade` handlers  
**Issue:** `save` commits in the current working directory. `upgrade` commits in the ryu package directory. But `finish` uses `Path.cwd()` for the commit but `Path(__file__).parent` for pip install. If the user is working in a different project, `finish` will commit there but try to pip install ryu.  
**Impact:** Confusing behavior when working outside the ryu directory.  
**Fix:** Make the intent explicit — `save` always uses cwd, `upgrade`/`finish` always use ryu's own directory.

#### B6: `file_read` and `file_write` methods inject tool_use/tool_result into messages
**Location:** `ryu_ai.py`, `file_read` and `file_write` methods  
**Issue:** These methods manually construct and append tool_use/tool_result pairs to `self.messages`, but they're only used by the CLI REPL (the `! ` command and potentially unused). The fabricated tool_use blocks have no corresponding model request, which can confuse the conversation flow.  
**Impact:** Potential message format corruption. Also, `file_read`/`file_write` appear to be legacy code not used by the current tool execution path.  
**Fix:** Remove these methods or refactor them to not inject into the conversation.

#### B7: `shell_exec` also injects fake tool_use/result blocks
**Location:** `ryu_ai.py`, `shell_exec` method  
**Issue:** Same as B6 — used only by the CLI `! ` shortcut but pollutes the message history.  
**Impact:** Conversation corruption when using shell shortcuts in CLI mode.  
**Fix:** Remove the message injection or separate the REPL convenience methods from the core tool system.

#### B8: No input sanitization for shell commands
**Location:** `ryu_ai.py`, bash tool handler  
**Issue:** `subprocess.run(cmd, shell=True, ...)` — commands are passed directly to the shell with no sanitization. While the model is trusted in this context, there's no protection against accidental destructive commands.  
**Impact:** Risk of data loss from `rm -rf /` style mistakes.  
**Fix:** Add a configurable allowlist/denylist for dangerous commands, or at least a confirmation prompt for destructive operations.

### 3.3 MEDIUM

#### B9: `__init__.py` exports don't match actual module structure
**Location:** `__init__.py`  
**Issue:** `__all__ = ["Config", "APIClient"]` but `Ryu` class is the primary public interface. Also, since modules are `ryu_ai` and `tui` (top-level), the `__init__.py` in the package root may not be correctly importable as a package.  
**Fix:** Update `__all__` or remove `__init__.py` since `ryu_ai.py` and `tui.py` are standalone modules.

#### B10: Template "Jinja" files aren't actually processed by Jinja2
**Location:** `templates/*.jinja`  
**Issue:** The templates use `{{ variable }}` syntax but are processed by simple `str.replace()` calls, not Jinja2. This is misleading naming. Any Jinja2 features (conditionals, loops, filters) won't work.  
**Fix:** Either rename to `.txt`/`.template` or actually use Jinja2. The current approach is fine functionally but the naming is deceptive.

#### B11: `_detect_initial_mode` and `_build_system_prompt` have competing logic
**Location:** `ryu_ai.py`  
**Issue:** `_detect_initial_mode` checks for `system_mode.txt` and `system_prompt.txt`. `_build_system_prompt` also checks `system_prompt.txt` and separately sets `self.system_mode`. The mode detection is duplicated and can get out of sync.  
**Fix:** Centralize mode detection in one place.

#### B12: `request_crashover` sends entire message history as a second user message
**Location:** `ryu_ai.py`, `request_crashover`  
**Issue:** `json.dumps(self.messages)` is sent as a user message to the API. For long conversations, this can easily exceed context limits, causing the crashover itself to fail.  
**Impact:** Crashover fails precisely when it's most needed (large contexts).  
**Fix:** Truncate or summarize the messages before sending for crashover.

#### B13: Race condition potential in TUI user input
**Location:** `tui.py`, `_get_user_input_async`  
**Issue:** The `_waiting_for_input` flag and `_input_event` are managed across different async contexts. If two tools request user input in the same batch, the second will overwrite the first's event.  
**Fix:** Use a queue-based input mechanism.

#### B14: `str_replace_based_edit_tool` `insert` loses trailing newlines
**Location:** `ryu_ai.py`, insert handler  
**Issue:** `splitlines()` drops trailing newlines, then `"\n".join(lines) + "\n"` always adds exactly one. Files with different line ending patterns may be corrupted.  
**Fix:** Preserve original file's trailing whitespace pattern.

#### B15: Version file uses plain integer, no semver
**Location:** `VERSION`  
**Issue:** The VERSION file contains a plain integer (currently 56). This is unconventional and provides no semantic versioning information.  
**Impact:** No way to indicate breaking changes, features, or patches.  
**Fix:** Consider `major.minor.patch` or at minimum document why a simple counter is preferred.

### 3.4 LOW

#### B16: `requirements.txt` is missing `textual`
**Location:** `requirements.txt`  
**Issue:** Only lists `httpx` and `PyYAML`, but `textual` is needed for the TUI. `pyproject.toml` correctly includes it.  
**Impact:** `pip install -r requirements.txt` won't install all dependencies.  
**Fix:** Add `textual>=0.40.0` to `requirements.txt` or remove `requirements.txt` in favor of `pyproject.toml` only.

#### B17: Typo in system prompt
**Location:** `templates/system_prompt.jinja`  
**Issue:** "consise" should be "concise".  
**Fix:** Correct the typo.

#### B18: `_format_tool_call` is a massive if/elif chain
**Location:** `ryu_ai.py`  
**Issue:** ~100 lines of if/elif for tool formatting. Not a bug but a maintenance burden.  
**Fix:** Use a dispatch table pattern.

#### B19: `tools.json` is duplicated in the system prompt
**Location:** `_build_system_prompt`  
**Issue:** Tool schemas are appended to the system prompt AND sent via the API's `tools` parameter. This doubles the context token usage for tool definitions.  
**Fix:** The system prompt manually documents tools for instruction-following quality, which is valid. But consider reducing the system prompt tool docs since the API already injects them.

---

## 4. Code Quality Issues

### 4.1 God Object
`Ryu` class is ~1,200 lines with ~40 methods handling:
- Configuration
- API communication  
- Tool execution (all 22 tools inline)
- Task management
- File I/O
- Context management
- Conversation flow
- System prompt construction

**Recommendation:** Extract into focused modules:
- `tools/` package with individual tool implementations
- `tasks.py` for the task management system
- `context.py` for compaction/crashover/focus
- `conversation.py` for the message loop

### 4.2 No Tests
Zero test files exist. For an agent that modifies files and executes shell commands, this is a significant risk.

### 4.3 No Type Checking
No `mypy` configuration or `py.typed` marker. The code uses type hints but they're never validated.

### 4.4 No Logging
All output goes through `print()`. No structured logging, no log levels, no ability to debug issues after the fact.

### 4.5 Hardcoded Timeouts
Shell command timeout (120s) and various retry sleeps are hardcoded. Should be configurable.

### 4.6 No Error Recovery in Multi-Tool Execution
When the model requests multiple tools in parallel and one fails, the remaining tools still execute. There's no rollback mechanism.

---

## 5. Security Concerns

| Issue | Severity | Description |
|-------|----------|-------------|
| Unrestricted shell access | HIGH | `shell=True` with no sandboxing or command filtering |
| No file path restrictions | MEDIUM | Can read/write any file the user has access to |
| No secrets protection | MEDIUM | API keys, tokens, etc. in files can be read and potentially leaked in context |
| Proxy URLs in cleartext | LOW | Proxy subdomains visible in config files |
| No audit logging | MEDIUM | No record of what commands were executed or files modified |

---

## 6. Performance Concerns

| Issue | Impact | Description |
|-------|--------|-------------|
| Synchronous API calls in CLI | LOW | CLI blocks on each API call; fine for single-user |
| Full file reads for every edit | MEDIUM | Large files are read entirely even for small edits |
| Token estimation inaccuracy | MEDIUM | Can lead to unnecessary API calls or context overflow |
| No caching | LOW | Same files re-read on every tool call |
| System prompt rebuilt every turn | LOW | Template substitution on every API call |

---

## 7. Summary

Ryu is a functional, capable AI agent in active development (56 versions in ~2 weeks). The core architecture is sound — proxy rotation, hierarchical tasks, context management, and dual CLI/TUI interfaces demonstrate thoughtful design. The primary concerns are:

1. **The `Ryu` class is a monolith** that needs decomposition
2. **No test coverage** for a tool that modifies files and runs commands
3. **Several bugs** in the TUI compaction flow, undo history, and file creation
4. **Security** is implicit (trusted user model) with no guardrails

The codebase is at a natural inflection point where the rapid prototyping phase should transition to engineering rigor — extracting modules, adding tests, and hardening the tool execution pipeline.
