# Ryu + Harness Code Review
**Date:** 2025  
**Version:** 101  
**Reviewer:** Technical Architecture Review  
**Scope:** Full codebase — `ryu_ai/` package + `tui.py` harness

---

## Executive Summary

Ryu is a well-structured, production-quality AI agent harness. The architecture is clean: a thin orchestration core (`core.py`) delegates to extracted modules for config, backends, context management, task management, and tool execution. The TUI harness (`tui.py`) is a competent Textual application. The system works, is extensible, and shows clear design discipline.

The review identifies **no blocking issues**. There are meaningful improvements available in three areas: (1) TUI/core code duplication, (2) context management accuracy, and (3) several minor robustness gaps. One architectural concern about the `finish` tool warrants discussion.

---

## 1. Architecture Assessment

### 1.1 Module Structure

```
ryu_ai/
  core.py         — Ryu class: orchestrator, REPL, slash commands, compaction
  tools.py        — ToolExecutor: dispatches all tool_use calls
  tasks.py        — TaskManager: YAML-based hierarchical task files
  config.py       — Config dataclass, model aliases, project presets, constants
  context.py      — ContextManager: priority-based turn eviction
  backends.py     — Backend ABC + ExeDev, OpenRouter, Google, Bedrock impls
  models.py       — OpenRouterModelRegistry: live catalogue, alias generation
  file_overview.py — AST-based structural overview (Python/JS/Rust/data)
tui.py            — Textual TUI (async wrapper around Ryu)
```

**Verdict: Good.** The separation of concerns is logical and the modules are cohesive. `core.py` at 470 lines is the heaviest module but remains comprehensible. Dependencies flow correctly: `tools.py` → `core.py` (TYPE_CHECKING only), everything else is unidirectional.

### 1.2 Backend Abstraction

The `Backend` ABC with concrete `ExeDevBackend`, `OpenRouterBackend`, `GoogleBackend`, and `BedrockBackend` is clean. The `_openai_format_*` helper functions are correctly extracted and shared between OpenRouter and Google backends rather than duplicated. Message format conversion (Anthropic ↔ OpenAI ↔ Bedrock Converse) is handled in dedicated methods.

**Issue:** `ExeDevBackend` and `BedrockBackend` retry loops share similar but not identical logic (different error conditions, different backoff strategies). This is reasonable given the protocols differ, but the retry infrastructure (backoff lists, loop structure) could be a shared `_RetryPolicy` dataclass to reduce ~60 lines of structural duplication.

### 1.3 Context Management

`ContextManager` is the most algorithmically interesting module. Turn indexing, priority scoring, and selective eviction are well-designed. The `PROTECTED_TAIL = 4` sentinel that prevents eviction of recent turns is a correct safety mechanism.

**Issue (significant):** Token counting uses a character-based heuristic (`len(json.dumps(messages)) / 4 * 1.1`) throughout. This is acceptable for thresholding but can diverge substantially from actual token counts, especially for non-ASCII content, tool result blobs, or structured JSON payloads with many keys. The 10% buffer helps but is not guaranteed sufficient. Consider:
- Documenting the approximation explicitly as "character-based estimate"
- Exposing an optional backend-specific accurate counter (e.g., the Anthropic token count API, or tiktoken for OpenAI-family models)
- Widening the threshold buffer to 15–20%

**Issue (minor):** `index_turns()` is called inside `auto_evict()`, `evict_specific()`, `evict_auto_target()`, `evict_file()`, and `get_context_report()`. Each call rebuilds the turn index from scratch. For conversations with many turns (50+), this is `O(n)` work repeated many times per message cycle. Cache the index and invalidate on message list mutation.

---

## 2. Ryu Core (`core.py`)

### 2.1 `send_user_message` — Tool Loop

The main `send_user_message` method handles the agent loop: send message → process tool calls → handle special signals → continue. The structure is correct and all special return values (`__CLEAR_CONTEXT__`, `__FOCUS_TASK__:`, `__FINISH__:`, `__COMPACT__:`) are handled before normal tool results.

**Issue (robustness):** When a model returns multiple `tool_use` blocks in a single turn, the current code breaks out of the tool loop on the first `clear_context` or `compact` signal, without appending `tool_result` entries for the remaining tool uses. Some models (particularly those accessed via OpenAI-compatible APIs) can return errors if a `tool_use` block has no corresponding `tool_result` in the next user message. The loop should either:
- Collect stub results for all pending tool_uses before clearing context, or
- Only allow `clear_context`/`compact` as the sole tool_use in a turn (enforce via tool description)

### 2.2 `_build_system_prompt`

Called on every `send_user_message` invocation. Reads `system_prompt.txt` from disk every call. For a long session with 200+ turns, this is ~200 disk reads of a file that rarely changes. Cache the file read; invalidate when `set_system` is called.

### 2.3 Slash Command Dispatch

The `handle_slash_command` method is a large if/elif chain. Functional and readable at current scale (12 commands), but would benefit from a dispatch dict for extensibility. Low priority.

### 2.4 `_cmd_models` — OpenRouter Subcommand Logic

This method is 75 lines. It contains substantial business logic (search, free models, by price, top-by) that properly belongs in `OpenRouterModelRegistry`. The command handler should delegate rather than orchestrate. Consider moving the display formatting logic to registry methods.

---

## 3. Tool Executor (`tools.py`)

### 3.1 Dispatch

The `exec_tool` dispatch is a long if/elif chain (~40 branches). This is functional but fragile to extend — every new tool requires a branch here AND a definition in `tools.json`. A registry pattern (`{"tool_name": handler_method}`) would make extension trivial and reduce the chance of forgetting a case.

### 3.2 `_exec_finish` — Architectural Concern

`_exec_finish` has surprising coupling: it detects whether `cwd` is inside the ryu repo directory and, if so, runs lint + smoke test + pip install. This means a tool named `finish` behaves differently depending on where it's run. The check `cwd.is_relative_to(repo_dir)` will be `True` for any project inside the ryu source tree, not just ryu itself.

**Recommendation:** Split this into two tools — `finish` (generic: git commit + context clear) and the existing `upgrade` (ryu-specific: lint + smoke + pip install). The `finish` tool description in the system prompt already correctly describes it as generic; the implementation should match.

### 3.3 `_exec_bash` — Dangerous Command Detection

The `DANGEROUS_COMMAND_PATTERNS` list in `config.py` catches `rm -rf` variants but not subtler risks: `chmod 777 /`, `truncate -s 0 /etc/passwd`, pipe bombs, etc. The `warn` default is appropriate, but the pattern list is quite short. This is a known tradeoff (security vs. usability) that should be documented as intentionally minimal.

**Issue (minor):** The regex `r"\brm\s+-[^\s]*r[^\s]*f"` matches `rm -rf` but also `rm -random-flag` if it happens to contain `r` and `f`. More precise: `r"\brm\b.*\s-[^\s]*r[^\s]*f"` (word boundary before rm).

### 3.4 `_exec_multi_file_edit` — JSON String Fallback

The code handles the case where `edits` is a JSON string (models sometimes stringify nested objects). This is a good defensive measure. The same defense is applied per-edit-item. This is correct and worth keeping, but it should be mentioned in the tool description so the model understands it's a supported encoding.

### 3.5 `_auto_commit_task`

Called on every `task_complete`. If `git status` returns nothing (no staged changes), it returns early correctly. But `git add --all` runs unconditionally before the commit attempt. If unrelated dirty files exist, they get bundled into a task completion commit. Consider using `git add -p` or limiting to the tasks directory: `git add .ryu/tasks/`.

### 3.6 `_exec_save` / `_exec_upgrade`

Both increment `VERSION`, commit, and differ only in whether `pip install -e .` is run. Consider extracting a shared `_git_save(cwd, version_file, msg)` helper to reduce ~25 lines of duplication.

---

## 4. TUI Harness (`tui.py`)

### 4.1 Core Duplication — Critical

`tui.py::_handle_response` is a near-copy of `core.py::send_user_message`'s tool loop. Both:
- Append assistant content to messages
- Iterate tool_use blocks
- Handle `__CLEAR_CONTEXT__`, `__FOCUS_TASK__:`, `__FINISH__:`, `__COMPACT__:` signals
- Build tool results and continue the loop
- Auto-evict context
- Retry on API errors

The TUI version adds UI side effects (mounting ToolBlock widgets) but the control flow logic is duplicated in ~200 lines. Any bug fix or new tool signal must be applied in both places. This is already causing divergence: the TUI handles `__FOCUS_TASK__` by clearing the pane and re-spawning a worker; `core.py` simply breaks the loop after clearing messages.

**Recommendation:** Extract the tool loop into a generator or callback-based design in `core.py`:

```python
def _run_tool_loop(self, resp, on_text=None, on_tool_start=None, on_tool_result=None):
    """Core tool loop with optional callbacks for UI integration."""
    ...
```

The TUI would provide callbacks that mount widgets; the CLI would provide callbacks that print. This is the most impactful refactor available.

### 4.2 `_get_user_input_async`

The async user input flow (`asyncio.Event` + polling) is correct. However, the `_waiting_for_input` flag is set before the event is created, and `handle_submit` checks `_waiting_for_input` to decide whether to route input to the event or the normal message handler. A race between submission and the flag being set is unlikely in practice (Textual's message queue is async), but the ordering is fragile. Prefer a dedicated `asyncio.Queue` for pending input requests.

### 4.3 `_show_startup_config`

Reads `~/.ryu/config.yml` indirectly via `self.ryu.config`. Correctly shows the custom prompt path if it exists. Minor: `json.loads` is imported inside the function; it should be at the top of the file. (Python caches imports so this is a style issue, not a performance one.)

### 4.4 CSS / Styling

The inline CSS in `RyuTUI.CSS` is functional. The color palette (`#0a0a12`, `#00ff88`) is consistent. No issues.

### 4.5 Worker Management

The `@work(exclusive=True)` decorator on `_process_message` correctly prevents concurrent message processing. The worker is triggered with `self._process_message(...)` in the `__FOCUS_TASK__` and compaction paths — this creates a new worker while still inside the existing one's continuation. This is safe because `exclusive=True` will queue the second call, but the resulting double-worker invocation is non-obvious. A comment explaining the intent would help.

---

## 5. Config & Constants (`config.py`)

### 5.1 Config Loading

`Config.load()` loads user config from `~/.ryu/config.yml` and project config from `./.ryu/config.yml`. Project config overrides user config. This is the correct layering for a per-project tool.

**Issue:** If `~/.ryu/config.yml` does not exist, a `FileNotFoundError` is raised with a helpful message. Good. But the error is raised in `Config.load()`, which is called in `Ryu.__init__()`, which is called at TUI startup. The TUI has no error handler around `Ryu()` construction, so a missing config will crash the Textual app before the UI is visible. Catch the error and display it in the TUI before exiting.

### 5.2 Model Alias Architecture

The `MODEL_ALIASES` dict is mutated at runtime when OpenRouter loads its live registry (`MODEL_ALIASES["openrouter"] = dict(self.registry.aliases)`). This is a module-level global mutation. It works, but creates a subtle state dependency: if two Ryu instances are created with different configs, they share the same alias table. For a CLI tool this is harmless, but worth documenting.

### 5.3 Bedrock Pricing Table

`BEDROCK_PRICING` hardcodes prices for three models. These prices will drift from actual AWS pricing. Consider adding a comment with the date last verified and a link to the AWS pricing page.

---

## 6. Task Manager (`tasks.py`)

Clean, simple, and correct. YAML-based task files with hierarchical IDs (`1`, `1-2`, `1-2-3`) are a pragmatic choice. The `validate_task_id` regex is correct. `find_next_atomic_task` correctly respects priority order and blocked status.

**Issue (minor):** `get_next_task_id` scans the tasks directory on every call via `glob`. For projects with thousands of tasks (unlikely but possible), this could be slow. A simple in-memory counter would suffice for most use cases.

**Issue (minor):** `parse_task_file` silently returns a default-filled dict on YAML parse error. The `task_id` is set to `path.stem`. If the file is corrupted, this is the right fallback, but the caller has no way to know the parse failed. Log a warning.

---

## 7. Backends (`backends.py`)

### 7.1 Bedrock Message Conversion

`_to_bedrock_messages` correctly converts Anthropic format to Bedrock Converse format. The `toolResult` wrapping is correct. One edge case: if `tool_result.content` is a list (which is valid in Anthropic's API for multi-content tool results), it is stringified directly into the `text` field. Bedrock's Converse API supports multi-content `toolResult` — consider passing through lists when the content is already a list.

### 7.2 OpenAI Format Conversion

`_openai_format_messages` has a subtle ordering issue: `tool_result` blocks (which become `{"role": "tool", ...}` messages) can appear in the same user content block as text blocks. The function emits the `tool` messages before the `user` message. This is correct for OpenAI's API (tool results must precede the user message that follows them in the conversation), but the comment should explain why.

### 7.3 Google API Key Rotation

`GoogleBackend` loads keys from three sources: config, env var, and `~/.gemini/valid.keys`. This is a nice quality-of-life feature. The rotation logic is correct. The `~/.gemini/valid.keys` format (one key per line) is undocumented — add a note in config.

### 7.4 ExeDevBackend Retry Logic

The proxy rotation on 429/402 is correct. The `retries_timeout` counter resets `retries_connect` to 0 via `retries_connect = 0` after a successful response. However, `retries_timeout` is never reset after a successful response. If a session has many timeouts interspersed with successes, `retries_timeout` accumulates until it reaches `MAX_TIMEOUT_RETRIES` and the session terminates. Reset `retries_timeout = 0` alongside `retries_connect = 0` after a 200 response.

---

## 8. File Overview (`file_overview.py`)

Solid utility module. The Python AST-based overview is the most useful and correctly handles classes with nested methods. The Rust and JS overviews are regex-based and adequate for navigation purposes.

**Issue (minor):** `dir_overview` skips entries whose names start with `.` except `.env`. This means `.ryu/` is never shown in a project directory listing, which could confuse users who want to inspect the task directory. Consider making the skip list configurable or adding `.ryu` explicitly to the shown-but-skipped explanation.

**Issue (minor):** `python_overview` shows globals (module-level assignments) separately from classes and functions. But global `TypeVar`, `Protocol`, and `Literal` definitions (common in typing-heavy modules) are not distinguished from plain data assignments. This is a cosmetic limitation, not a bug.

---

## 9. Tools JSON (`tools.json`)

The tool schemas are well-written. Descriptions are accurate and agent-oriented. The `composed` field (used by `finish` and `upgrade` in the JSON but handled specially in `tools.py`) is a clean extension point.

**Issue:** Tool descriptions reference specific behaviors (e.g., `finish` "runs ruff lint + smoke test, then saves, commits, pip install -e ., and clears context") that are only true when run inside the ryu project. See §3.2.

---

## 10. Summary of Issues by Severity

### High (architectural / correctness risk)

| # | Location | Issue |
|---|----------|-------|
| H1 | `tui.py` + `core.py` | Tool loop duplicated ~200 lines; divergence already present |
| H2 | `tools.py::_exec_finish` | Behavior differs based on cwd; misleading description |
| H3 | `backends.py::ExeDevBackend` | `retries_timeout` never resets on success; session may terminate prematurely |

### Medium (reliability / accuracy)

| # | Location | Issue |
|---|----------|-------|
| M1 | `context.py` | Token estimate is character-based; buffer may be insufficient for non-ASCII/JSON-heavy content |
| M2 | `context.py` | `index_turns()` called redundantly; consider caching |
| M3 | `core.py::send_user_message` | Multi-tool-use block with `clear_context` leaves other tool_uses without results |
| M4 | `core.py::_build_system_prompt` | Disk read on every call; cache the template |
| M5 | `tui.py` | Missing error handler for `Ryu()` construction failure; TUI crashes silently |
| M6 | `tools.py::_auto_commit_task` | `git add --all` bundles unrelated dirty files into task commit |

### Low (style / minor robustness)

| # | Location | Issue |
|---|----------|-------|
| L1 | `config.py::MODEL_ALIASES` | Module-level global mutated at runtime by registry load |
| L2 | `tools.py` | if/elif dispatch; consider registry dict |
| L3 | `core.py::_cmd_models` | Business logic belongs in registry, not command handler |
| L4 | `tasks.py::parse_task_file` | Silent YAML parse failure; should log warning |
| L5 | `tools.py::_exec_save`/`_exec_upgrade` | ~25 lines duplicated; extract helper |
| L6 | `config.py::BEDROCK_PRICING` | Hardcoded prices undated; add verification date |
| L7 | `tui.py::_get_user_input_async` | Flag-based input routing; prefer `asyncio.Queue` |
| L8 | `config.py::DANGEROUS_COMMAND_PATTERNS` | Pattern list is intentionally minimal; document the tradeoff |
| L9 | `tasks.py::get_next_task_id` | Directory scan per call; in-memory counter would suffice |

---

## 11. Specific Recommendations

### Priority 1: Fix `retries_timeout` reset (H3)
```python
# backends.py, ExeDevBackend.send_message, after `if resp.status_code == 200:`
retries_429 = 0
retries_402 = 0
retries_connect = 0
retries_timeout = 0  # ← add this
return resp.json()
```

### Priority 2: TUI startup error handling (M5)
```python
# tui.py, RyuTUI.__init__
try:
    self.ryu = Ryu()
except FileNotFoundError as e:
    # Store the error; display it in on_mount before exiting
    self._startup_error = str(e)
    self.ryu = None
```

### Priority 3: Cache system prompt template (M4)
```python
# core.py, Ryu.__init__
self._system_prompt_cache: str | None = None
self._system_prompt_mtime: float = 0.0

def _get_system_prompt_template(self) -> str:
    p = Path.cwd() / ".ryu" / "system_prompt.txt"
    if p.exists():
        mtime = p.stat().st_mtime
        if mtime != self._system_prompt_mtime:
            self._system_prompt_cache = p.read_text()
            self._system_prompt_mtime = mtime
        return self._system_prompt_cache
    ...
```

### Priority 4: Extract shared tool loop (H1)
The core loop in `send_user_message` and `_handle_response` should share an implementation. The minimal approach is to extract the signal-handling logic into a shared function and have both callers provide UI callbacks. This is a ~150 line refactor but eliminates the highest-risk maintenance surface in the codebase.

---

## 12. What's Working Well

- **Backend abstraction** is genuinely clean. Adding a new LLM provider requires one class implementing `send_message()`.
- **Context eviction** logic is sophisticated without being over-engineered. The priority scoring, category classification, and turn indexing are all correct.
- **Task management** is simple and right-sized. YAML files with hierarchical IDs is a pragmatic choice that avoids database dependencies.
- **File overview** using Python AST is a meaningful value-add. The output is compact and useful for agent navigation without full source reads.
- **Model alias system** with live OpenRouter registry + fallback table is a good UX pattern.
- **Bedrock geo/region rotation on throttle** is a production-quality resilience mechanism.
- **Audit logging** in `ToolExecutor._audit_log` is unobtrusively present and useful.
- **`finish` tool gate** (lint + smoke test before commit) for the ryu project itself is a nice self-hosting quality control mechanism, even if the scoping is imprecise (see H2).

---

*Review complete. No blocking issues. Recommend addressing H1–H3 before the next significant feature addition.*
