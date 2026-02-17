# Ryu — Remediation Plan

Prioritized fixes and improvements based on the code review. Organized into phases for incremental delivery.

---

## Phase 1: Critical Bug Fixes (Immediate)

### 1.1 Fix `_undo_history` initialization
**Bug:** B2  
**File:** `ryu_ai.py`  
**Change:** Initialize `self._undo_history = {}` in `Ryu.__init__`. Remove all `getattr(self, "_undo_history", {})` and `hasattr(self, "_undo_history")` patterns.  
**Effort:** 15 min  

### 1.2 Fix `create` command to support overwriting
**Bug:** B1  
**File:** `ryu_ai.py`  
**Change:** Remove the `if p.exists(): return Error` check in the `create` handler. Back up the existing file to undo history before overwriting, same as `str_replace`.  
**Effort:** 15 min  

### 1.3 Fix TUI compaction flow
**Bug:** B3  
**File:** `tui.py`  
**Change:** Replace `await asyncio.to_thread(self.ryu._execute_compaction, compaction_summary)` with a TUI-native implementation:
1. Save the compaction summary to disk (same as now)
2. Reset `self.ryu.messages` directly
3. Inject the compaction context messages
4. Call `_process_message("Compaction complete. Continue.")` to continue in the TUI loop  
**Effort:** 30 min  

### 1.4 Fix typo in system prompt
**Bug:** B17  
**File:** `templates/system_prompt.jinja`  
**Change:** "consise" → "concise"  
**Effort:** 1 min  

---

## Phase 2: High Priority Fixes (This Week)

### 2.1 Remove legacy `file_read`, `file_write`, `shell_exec` methods
**Bug:** B6, B7  
**File:** `ryu_ai.py`  
**Change:** These methods inject fake tool_use/result blocks into the message history and are only used by the CLI `! ` shortcut. Replace the `! ` shortcut in `repl()` with a simple `subprocess.run` that prints output without touching `self.messages`. Remove `file_read` and `file_write` entirely.  
**Effort:** 30 min  

### 2.2 Fix `insert` handler to preserve trailing newlines
**Bug:** B14  
**File:** `ryu_ai.py`  
**Change:** Use `content.splitlines(keepends=True)` or track the original trailing content to preserve the file's line ending pattern.  
**Effort:** 20 min  

### 2.3 Sync `requirements.txt` with `pyproject.toml`
**Bug:** B16  
**File:** `requirements.txt`  
**Change:** Add `textual>=0.40.0` or delete `requirements.txt` entirely (prefer `pyproject.toml` as single source of truth).  
**Effort:** 5 min  

### 2.4 Fix `__init__.py` exports  
**Bug:** B9  
**File:** `__init__.py`  
**Change:** Update `__all__` to include `Ryu` or remove `__init__.py` since the package uses top-level modules.  
**Effort:** 5 min  

### 2.5 Centralize system mode detection
**Bug:** B11  
**File:** `ryu_ai.py`  
**Change:** Remove `_detect_initial_mode`. Have `_build_system_prompt` be the single source of truth for mode. Cache the mode after each `_build_system_prompt` call.  
**Effort:** 20 min  

---

## Phase 3: Architecture Improvements (This Sprint)

### 3.1 Extract tool implementations into a `tools/` package
**Issue:** God Object (4.1)  
**Change:** Create a `tools/` directory with:
```
tools/
  __init__.py      # Registry and dispatch
  file_ops.py      # str_replace_based_edit_tool, multi_file_read, multi_file_edit
  shell.py         # bash
  tasks.py         # task_create, task_list, task_get, task_update, task_delete, task_complete, task_next, task_expand
  context.py       # clear_context, compact, focus_task
  vcs.py           # save, upgrade, finish
  metadata.py      # update_metadata
  system.py        # set_system
  sequence.py      # sequence (meta-tool)
```
Each tool module exports a `execute(ryu, inp) -> str` function. The dispatch in `_exec_tool_do` becomes a registry lookup.  
**Effort:** 4-6 hours  

### 3.2 Add a tool dispatch table for `_format_tool_call`
**Issue:** B18  
**Change:** Replace the 100-line if/elif with a dict mapping tool names to formatter functions or format strings.  
**Effort:** 1 hour  

### 3.3 Improve token estimation
**Issue:** B4  
**Change:** Options (in order of preference):
1. Use Anthropic's `count_tokens` API endpoint if available
2. Use `tiktoken` with cl100k_base encoding (reasonable approximation)
3. Improve the heuristic: `len(text) // 4` is closer for English text; add a multiplier for JSON overhead  
**Effort:** 1-2 hours  

### 3.4 Add structured logging
**Issue:** 4.4  
**Change:** Replace `print()` calls with Python's `logging` module. Add log levels:
- `DEBUG`: Tool inputs/outputs, message flow
- `INFO`: Tool execution summaries, API calls  
- `WARNING`: Retries, fallbacks
- `ERROR`: Failures  
Configure via `~/.ryu/config.yml` with a `log_level` field.  
**Effort:** 2-3 hours  

---

## Phase 4: Safety & Reliability (Next Sprint)

### 4.1 Add basic shell command guardrails
**Issue:** Security concern  
**Change:** Add a configurable deny-list of dangerous command patterns (e.g., `rm -rf /`, `mkfs`, `dd if=`). Display a warning in the tool output but still execute (the model will see the warning). Add a `dangerous_commands: warn|block|allow` config option.  
**Effort:** 2 hours  

### 4.2 Add audit logging
**Issue:** Security concern  
**Change:** Log all tool executions (tool name, inputs, outputs, timestamps) to `.ryu/audit.log` in JSONL format. This is separate from conversation logging — it's a security/debugging trail.  
**Effort:** 2 hours  

### 4.3 Fix crashover for large contexts
**Bug:** B12  
**File:** `ryu_ai.py`  
**Change:** Instead of sending `json.dumps(self.messages)`, send only:
1. The last 5 user messages (text only, no tool_results)
2. The last assistant text response
3. A summary of tools executed  
Cap the crashover input to ~50k tokens.  
**Effort:** 1 hour  

### 4.4 Add timeout configuration
**Issue:** 4.5  
**Change:** Add `shell_timeout`, `api_read_timeout`, and `api_connect_timeout` to config.yml. Pass through to the relevant handlers.  
**Effort:** 1 hour  

---

## Phase 5: Testing (Ongoing)

### 5.1 Add unit tests for tool execution
**Priority:** All tool handlers should have tests  
**Change:** Create `tests/` directory with:
```
tests/
  conftest.py          # Fixtures: mock Ryu instance, temp directories
  test_file_ops.py     # str_replace, create, insert, undo, view, multi_file_*
  test_tasks.py        # Task CRUD, hierarchy, blocking, auto-complete
  test_shell.py        # bash execution, timeout handling
  test_context.py      # compact, clear, focus
  test_vcs.py          # save, upgrade (with mock git)
  test_config.py       # Config loading, proxy rotation
  test_api_client.py   # Retry logic, error handling (with httpx mocking)
```
**Effort:** 8-12 hours  

### 5.2 Add integration tests
**Change:** End-to-end tests that simulate a full conversation flow with mocked API responses. Verify that tool_use → execution → tool_result → next API call works correctly.  
**Effort:** 4-6 hours  

### 5.3 Add CI pipeline
**Change:** GitHub Actions or similar:
1. `ruff check .` (already done in `finish`)
2. `mypy --strict ryu_ai.py tui.py`  
3. `pytest tests/`
4. Import smoke test  
**Effort:** 2 hours  

---

## Phase 6: Cleanup & Polish

### 6.1 Rename template files from `.jinja` to `.txt`
**Bug:** B10  
**Change:** Since Jinja2 is not actually used, rename to `.template` or `.txt` to avoid confusion.  
**Effort:** 10 min  

### 6.2 Reduce system prompt tool documentation duplication
**Bug:** B19  
**Change:** Since the API already receives tool schemas via the `tools` parameter, consider reducing the manual tool documentation in the system prompt to just usage guidance (when to use each tool, preferences) rather than full input specs.  
**Effort:** 30 min  

### 6.3 Clean up VERSION handling
**Bug:** B15  
**Change:** Either adopt semver (`0.x.y`) or document the rationale for the simple counter. If keeping the counter, add a changelog mechanism.  
**Effort:** 30 min  

### 6.4 Remove `.quinn/` directory remnants
**Observation:** `.quinn/` directory exists with old data from a predecessor project.  
**Change:** Add to `.gitignore` or delete if no longer needed.  
**Effort:** 5 min  

---

## Priority Summary

| Phase | Items | Effort | Impact |
|-------|-------|--------|--------|
| 1. Critical Fixes | 4 | ~1 hour | Fix broken functionality |
| 2. High Priority | 5 | ~1.5 hours | Eliminate foot-guns and inconsistencies |
| 3. Architecture | 4 | ~8-12 hours | Enable sustainable development |
| 4. Safety | 4 | ~6 hours | Prevent data loss and aid debugging |
| 5. Testing | 3 | ~14-20 hours | Confidence in changes |
| 6. Cleanup | 4 | ~1.5 hours | Polish and consistency |

**Recommended order:** Phase 1 → Phase 2 → Phase 5.1 (tests for existing tools) → Phase 3 (refactor with test safety net) → Phase 4 → Phase 6
