# Ryu Remediation & Improvement Roadmap

**Based on:** Technical review of v223 (June 2026)  
**Task root:** Task 30 — all items tracked in `.ryu/tasks/30-*.task`  
**Total items:** 24 atomic tasks across 5 priority tiers

---

## How to Read This Document

Each item maps to a task in the Ryu task system (`task_get 30-X-Y` for full spec). Priorities reflect **risk to the operator**, not engineering effort. An item marked P0 can cause data loss or silent incorrect behavior today. P4 items are net-positive improvements with no current failure mode.

**Execution order rule:** Complete all P0 tasks before starting P1; all P1 before P2; etc. Within a tier, tasks are independent unless explicitly marked with a dependency (`blocked_by`). Two tasks within the same tier can be worked in parallel.

---

## P0 — Correctness Bugs & Silent Failures

*These have no workaround and can cause data loss, broken agent state, or silently wrong output. Fix immediately.*

### 30-1-1 · Fix `datetime.utcnow()` deprecation in changelog writer
**File:** `tools.py: _append_changelog` (~line 332)  
**Problem:** `datetime.utcnow()` is deprecated since Python 3.12 and raises `DeprecationWarning` in ryu_ai.* code (which pytest escalates to an error). Changelog timestamps are technically wrong (naive UTC, not timezone-aware). This was fixed everywhere else in v143/v145 but missed here.  
**Fix:** Replace with `datetime.now(timezone.utc)`. Audit entire codebase for remaining `.utcnow()` calls.  
**Effort:** 15 minutes.

---

### 30-1-2 · Guard compaction cascade
**File:** `core.py: _execute_compaction`  
**Problem:** After compaction, `_execute_compaction` calls `send_user_message("Compaction complete. Continue.")`. If the compaction summary was large, this new message can immediately re-trigger `auto_evict` → compact → another `_execute_compaction` → infinite recursion (bounded only by `max_compaction_token_count`, but not explicitly guarded).  
**Fix:** Before calling `send_user_message`, verify the reset message list is well below `AUTO_EVICT_TRIGGER`. If not, log an error and return without sending.  
**Effort:** 1 hour (including test).

---

### 30-1-3 · Cap leader-tier agent recursion depth
**File:** `agents.py: AgentOrchestrator._t_create`  
**Problem:** `max_depth=3` applies to workers. The bypass condition `can_recurse = leader or depth < self.max_depth` means a leader-tier agent can create another leader-tier agent without limit. An unbounded leader chain produces unbounded API calls and resource consumption.  
**Fix:** Add `max_leader_depth=2` to `AgentOrchestrator.__init__`. Enforce in `_t_create` for leader agents.  
**Effort:** 1 hour (including test).

---

### 30-1-4 · Detect non-unique `old_str` in `str_replace_based_edit_tool`
**File:** `tools.py: _exec_edit_tool`  
**Problem:** When the model provides an `old_str` that appears more than once in a file, Python's `str.replace(old, new, 1)` silently edits the first occurrence. The model receives no error and believes the correct location was edited. This is the most common silent edit corruption failure in tool-calling harnesses.  
**Fix:** Count occurrences before replacing. If `count > 1`, return: `"Error: old_str matches N locations in <path>. Provide a more specific string that matches exactly one."`. If `count == 0`, existing behavior (not found). If `count == 1`, proceed.  
**Effort:** 1 hour (including test).

---

### 30-1-5 · Provide safe defaults for critical numeric config fields
**File:** `config.py: Config.load()`  
**Problem:** `max_tokens`, `max_context_token_count`, `max_response_token_count`, `max_compaction_token_count` all default to `0`. If a user omits them from `~/.ryu/config.yml`, every API call fails with a cryptic error. The current warning (`log.warning(...)`) is silently swallowed unless log level is set. This is the #1 onboarding failure mode.  
**Fix:** Add per-backend default tables. Apply defaults in `Config.load()` post-normalization with a visible warning. A minimal config with only `backend` and API key should produce a working session.  
**Effort:** 2 hours (per-backend defaults research + test).

---

## P1 — Reliability & Safety Hardening

*These prevent the most likely production incidents: broken self-modification, lost compaction state, hung agent dispatches, and concurrent write conflicts.*

### 30-2-1 · Add pre-upgrade git tag and rollback path
**Files:** `tools.py: _exec_upgrade`, `core.py`  
**Problem:** When the agent edits its own source and calls `upgrade`, a failed `pip install -e .` leaves the source tree in an inconsistent state with no recovery path short of `git checkout` by hand. Self-modification without rollback is unacceptable for a system that modifies itself routinely.  
**Fix:** Before the install, create a git tag `ryu-pre-<VERSION>`. If install fails, return an error and surface the tag name. Add a `/rollback` command that runs `git checkout ryu-pre-<N>` and reinstalls.  
**Effort:** 2 hours (including test for failure path).

---

### 30-2-2 · Auto-checkpoint messages before compaction
**Files:** `core.py: _execute_compaction`  
**Problem:** Compaction irreversibly replaces `self.messages` with a model-generated summary. If the summary is inadequate (too short, wrong focus, or a network error causes an empty summary), the session state is unrecoverable. The `checkpoint` tool exists but is never called automatically before compaction.  
**Fix:** At the top of `_execute_compaction`, write the full message list to `.ryu/context/pre_compact_<ts>.json`. Add `/restore-compact` to load it back. Keep at most 3 checkpoints.  
**Effort:** 2 hours (including test for write and prune).

---

### 30-2-3 · Add per-dispatch timeout to `agent_dispatch`
**Files:** `agents.py: _t_dispatch`, `tools.json`  
**Problem:** If a subagent hangs (slow bash command, infinite tool loop hitting `max_iterations=30`), the leader waits indefinitely. With `max_iterations=30` and a 300-second `api_read_timeout`, a single stuck subagent can block the leader for up to ~2.5 hours.  
**Fix:** Add optional `timeout_seconds` per dispatch entry. Wrap `future.result()` with `timeout=timeout_seconds`. Catch `TimeoutError` and return a descriptive partial result to the leader.  
**Effort:** 2 hours (including test for timeout path).

---

### 30-2-4 · Harden dangerous command detection
**File:** `config.py: DANGEROUS_COMMAND_PATTERNS`, `tools.py: _exec_bash`  
**Problem:** Current 8 patterns miss common variant forms: `rm --recursive --force`, `rm -r -f`, `rm -f -r`, `find . -delete`, `find . -exec rm`. A model using long-form flags bypasses all protection.  
**Fix:** Expand patterns and add a flag-normalization step (long → short flags) before pattern matching.  
**Effort:** 2 hours (expansion + normalization + one test per new pattern).

---

### 30-2-5 · Auto-notify leader when a drive unit reaches terminal state
**File:** `agents.py: _t_drive_start`, `DriveUnit`  
**Problem:** A drive unit that fails sets `unit.status = "failed"` but posts no notification. A leader that fires `drive_start` and continues working will miss the failure unless it explicitly polls `drive_status`. Silent failure of long-running background work is a loss condition.  
**Fix:** Wire an `on_complete` callback in the drive thread's `_runner` function to post an advisory: `[drive:dN] <status>: <one-line summary>`. This makes failures visible on the leader's next turn without polling.  
**Effort:** 1.5 hours (including test).

---

### 30-2-6 · File-claim registry for concurrent subagent writes
**Files:** `agents.py: AgentOrchestrator`, `tools.py: _exec_multi_file_edit, _exec_edit_tool, _exec_apply_patch`  
**Problem:** Two parallel subagents writing to the same file produce silent data loss (last writer wins). The advisory board is the only mitigation and it's voluntary. This is the most dangerous pattern in multi-agent self-modification sessions.  
**Fix:** Add a `FileAccessRegistry` (thread-safe `dict[path → agent_id]`) to `AgentOrchestrator`. Before any write, claim the file. Return an error if already claimed by another agent. Release claims when the agent's dispatch completes.  
**Effort:** 3 hours (registry design + write-path hooks + test for conflict scenario).

---

### 30-2-7 · Automatic Bedrock region rotation on 429
**File:** `backends.py: BedrockBackend._send_message_impl`  
**Problem:** On throttling, the backend retries with backoff on the same region. The infrastructure for multi-region rotation (`_rotate_on_throttle`) exists but is never called automatically. Users in high-throughput sessions must manually run `/region rotate`.  
**Fix:** In the retry loop, on a 429 exception, call `self._rotate_on_throttle()` before sleeping. Add `bedrock_auto_rotate: bool = True` config toggle.  
**Effort:** 1.5 hours (including test with mocked 429).

---

## P2 — Observability & Debuggability

*These make failures visible and sessions diagnosable. None of these block daily use, but all reduce mean-time-to-diagnosis significantly.*

### 30-3-1 · Add `duration_ms` to audit log entries
**File:** `tools.py: exec_tool, _audit_log`  
**Problem:** The audit log records every tool call but not how long it took. Slow tools (large file reads, agent dispatches, bash commands) are invisible. Without timing, it's impossible to identify performance bottlenecks from the audit trail.  
**Fix:** Wrap `handler(inp)` with `time.perf_counter()`. Add `"duration_ms"` and `"seq"` (call sequence number) to each audit entry. Surface top-3 slowest tools in `/status`.  
**Effort:** 1 hour.

---

### 30-3-2 · Add trace IDs for agent dispatch correlation
**Files:** `agents.py: _t_dispatch, _run`, `tools.py: _audit_log`  
**Problem:** The audit log shows subagent tool calls but there is no way to link them back to the leader's `agent_dispatch` call that triggered them. Debugging a multi-agent failure requires manually correlating timestamps.  
**Fix:** Generate a UUID `trace_id` per dispatch. Propagate it to all subagent audit entries. Add `/trace <id>` to grep the audit log by trace. Show `trace_id` in `agent_get` transcript header.  
**Effort:** 2 hours.

---

### 30-3-3 · Persist TUI scrollback across process restarts
**Files:** `tui.py`, `sessions.py`  
**Problem:** `Session.scrollback` is in-memory only. Restarting the TUI loses all conversation history rendering. Users must rely on the message list (which is also in-memory and lost on restart) for context.  
**Fix:** Serialize the last 500 scrollback entries to `.ryu/scrollback/<session_id>.json` on TUI exit. Load on TUI start. Limit file size to 500 entries.  
**Effort:** 3 hours (serialization format design + Textual lifecycle hooks + test).

---

### 30-3-4 · Add `/stats` session health command
**File:** `core.py: _cmd_stats`  
**Problem:** Session health information is scattered across `/status` (basic config), `/context` (turns), and `agent_list` (agents). There is no single command that gives a full picture: total API calls, cost, error rate, memory writes, agents run, drive units completed.  
**Fix:** Implement `/stats` aggregating all session-level metrics in one readable output.  
**Effort:** 1 hour.

---

## P3 — Documentation, Onboarding & Developer Experience

*These reduce time-to-first-useful-agent and maintenance burden for adopters.*

### 30-4-1 · Update README to reflect v223 accurately
**File:** `README.md`, `pyproject.toml`  
**Problem:** README says "Version: 177" and "39 built-in tools" — both wrong by significant margins (v223, 46 tools). Seven tools are undocumented. No per-backend credential documentation. pyproject description says "Minimal Quinn-derived AI agent" which is no longer accurate.  
**Fix:** Accurate version, tool count, full tool list, per-backend credential tables, recommended token limit defaults per model, updated description.  
**Effort:** 2 hours.

---

### 30-4-2 · Add `ryu-setup` interactive config wizard
**File:** new `ryu_ai/setup.py`, `pyproject.toml`  
**Problem:** First-time setup requires manually creating `~/.ryu/config.yml` with the correct credential fields, model names, and four numeric token limit fields. A missing or zero `max_tokens` produces a cryptic API error. There is no guided path.  
**Fix:** Interactive CLI wizard that (a) selects backend, (b) prompts for credentials, (c) selects model, (d) sets sane numeric defaults, (e) writes config, (f) verifies with a test API call.  
**Effort:** 4 hours.

---

### 30-4-3 · Integration tests for TUI `_process_message` loop
**File:** new `tests/test_tui_loop.py`  
**Problem:** `tui.py` at 2,746 lines is the largest file and least tested. The core async loop — signal handling (FINISH, COMPACT, CLEAR_CONTEXT, FOCUS_TASK), parallel tool_use dispatch, session switching — has zero test coverage in CI. Any regression in this path is invisible until manual testing.  
**Fix:** 7 targeted integration tests using `FakeBackend` (already in conftest) to exercise each signal path and multi-tool-use scenario.  
**Effort:** 4 hours.

---

### 30-4-4 · Tests for compaction and crashover paths *(blocked by 30-1-2, 30-2-2)*
**File:** new `tests/test_compaction.py`  
**Problem:** Compaction and crashover are high-risk paths (data loss on failure) with no dedicated test coverage. These paths involve file I/O, memory capture, and message list mutation — all of which are testable without a running model.  
**Fix:** 6 tests covering: checkpoint write on compaction, message reset, memory capture, cascade guard, crashover file write, crashover message reset.  
**Effort:** 3 hours.  
**Blocked by:** 30-1-2 (cascade guard must exist before the guard test can be written), 30-2-2 (checkpoint must exist before checkpoint test can be written).

---

## P4 — Strategic Improvements & New Capabilities

*These are net-positive architectural improvements. None are blocking. Each can be delivered independently.*

### 30-5-1 · tiktoken-based token counting for OpenRouter / Google
**File:** `backends.py`, `pyproject.toml`  
**Problem:** OpenRouter and Google use `len(json.dumps(messages)) / 4 * 1.18` — a character-based heuristic that over-counts by 15–30% on JSON-heavy tool output, causing premature eviction. Only `AnthropicAWSBackend` uses the real token counting API.  
**Fix:** Add `tiktoken` as an optional dependency. Override `count_tokens` in `OpenRouterBackend` and `GoogleBackend` to use `tiktoken.encoding_for_model("gpt-4o")` (cl100k_base, a good approximation for all modern chat models). Fall back to the heuristic if tiktoken is unavailable. Cache with the same adler32 signature pattern.  
**Install:** `pip install -e ".[tokenizers]"`  
**Effort:** 3 hours.

---

### 30-5-2 · Streaming response support
**Files:** `backends.py: Backend`, `tui.py: _process_message`, `pyproject.toml`  
**Problem:** All backends block until the full response is received before rendering. The TUI shows a spinner during generation. Streaming would render tokens in real time, significantly improving perceived responsiveness for long responses.  
**Fix:** Add `stream_message(messages, system, tools, on_token)` to the `Backend` ABC with a default non-streaming implementation. Override in `AnthropicAWSBackend` and `OpenRouterBackend`. Wire into `tui.py` with an `on_token` callback that appends to the active `MessageBlock`. Add `streaming: bool = True` config toggle.  
**Effort:** 6 hours (backend changes + TUI integration + streaming/non-streaming parity tests).

---

### 30-5-3 · Minimal regression eval harness (`ryu-eval`)
**Files:** new `tests/eval/`, `pyproject.toml`  
**Problem:** No benchmark exists to verify that a self-modification didn't regress core capabilities. After `upgrade`, the only check is "does `ryu-cli` start". A broken `_exec_bash` or `_exec_task_create` would be discovered only during use.  
**Fix:** 5 deterministic scenarios in `tests/eval/` (bash capture, file read, task round-trip, memory round-trip, agent dispatch) running via `FakeBackend`. Add `ryu-eval` entry point. Suggest running before marking any upgrade complete.  
**Effort:** 4 hours.

---

### 30-5-4 · External tool plugin API
**Files:** new `ryu_ai/plugins.py`, `config.py`, `tools.py`  
**Problem:** Adding a custom tool requires editing `tools.json` and `tools.py` in the package source. There is no extension point for user-defined tools without modifying core files. This limits adoption for organizations with internal tool needs.  
**Fix:** Define a `ToolPlugin` protocol. Load plugins from a `plugins:` list in `.ryu/config.yml`. Inject their definitions into `config.tools` and handlers into `_handlers`. Validate with `validate_tool_registry()`. Ship a minimal example in `examples/`.  
**Effort:** 5 hours.

---

## Summary Table

| ID | Title | Priority | Tier | Effort | Blocked by |
|---|---|---|---|---|---|
| 30-1-1 | Fix `datetime.utcnow()` deprecation | P0 | Correctness | 15 min | — |
| 30-1-2 | Guard compaction cascade | P0 | Correctness | 1 hr | — |
| 30-1-3 | Cap leader-tier agent depth | P0 | Correctness | 1 hr | — |
| 30-1-4 | Detect non-unique `old_str` | P0 | Correctness | 1 hr | — |
| 30-1-5 | Safe defaults for numeric config | P0 | Correctness | 2 hr | — |
| 30-2-1 | Pre-upgrade git tag + rollback | P1 | Reliability | 2 hr | — |
| 30-2-2 | Auto-checkpoint before compaction | P1 | Reliability | 2 hr | — |
| 30-2-3 | Per-dispatch timeout | P1 | Reliability | 2 hr | — |
| 30-2-4 | Harden dangerous command patterns | P1 | Reliability | 2 hr | — |
| 30-2-5 | Drive unit terminal-state advisory | P1 | Reliability | 1.5 hr | — |
| 30-2-6 | File-claim registry | P1 | Reliability | 3 hr | — |
| 30-2-7 | Auto Bedrock region rotation | P1 | Reliability | 1.5 hr | — |
| 30-3-1 | Audit log timing (`duration_ms`) | P2 | Observability | 1 hr | — |
| 30-3-2 | Trace IDs for agent dispatch | P2 | Observability | 2 hr | — |
| 30-3-3 | Persist TUI scrollback | P2 | Observability | 3 hr | — |
| 30-3-4 | `/stats` session health command | P2 | Observability | 1 hr | — |
| 30-4-1 | Update README (v223 accurate) | P3 | DX | 2 hr | — |
| 30-4-2 | `ryu-setup` config wizard | P3 | DX | 4 hr | — |
| 30-4-3 | TUI `_process_message` tests | P3 | DX | 4 hr | — |
| 30-4-4 | Compaction/crashover tests | P3 | DX | 3 hr | 30-1-2, 30-2-2 |
| 30-5-1 | tiktoken token counting | P4 | Strategic | 3 hr | — |
| 30-5-2 | Streaming response support | P4 | Strategic | 6 hr | — |
| 30-5-3 | `ryu-eval` regression harness | P4 | Strategic | 4 hr | — |
| 30-5-4 | External tool plugin API | P4 | Strategic | 5 hr | — |

**Total estimated effort:** ~57 hours of focused engineering work across 24 tasks.  
**P0 alone:** ~5 hours — a single focused session clears all correctness bugs.  
**P0 + P1:** ~22 hours — makes the system safe for sustained daily use.  
**P0 + P1 + P2 + P3:** ~42 hours — production-quality for a single-team deployment.

---

## Execution Guidance

**Start here:** Run `task_next` — the system will return `30-1-1` (highest priority, unblocked, atomic). Complete P0 tasks in order; they are all independent and can be verified with `pytest` after each.

**After P0:** The compaction cascade guard (30-1-2) and the pre-compaction checkpoint (30-2-2) unlock the P3 test tasks (30-4-4). Complete these P1 items early to unblock the test work.

**Parallelizable:** Within each tier, all tasks except 30-4-4 are independent. A two-agent dispatch could work P1 items in parallel (e.g., 30-2-1 + 30-2-4 simultaneously, taking care not to edit the same files — use the file-claim advisory pattern described in 30-2-6 even before that task is complete).

**Verification gate:** After each task, run `pytest -q` and `ruff check ryu_ai tests`. No task is complete if either fails.
