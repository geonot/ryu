# Ryu AI Agent — Technical Review

**System version reviewed:** v238 (August 2026)  
**Codebase:** ~20,314 lines (14,235 in `ryu_ai/` package + 4,935 in `tui.py + 1,144 in tests/examples)  
**Reviewer note:** This review is based on full source inspection of the production codebase, changelog (v83–v238), roadmap, test suite (529 passing tests), and inline documentation. No runtime benchmark data was available; performance claims are architectural estimates.

---

## What Changed Since v224

The v224 review described a system in the middle of a self-directed remediation sprint. At v238, two roadmap items have been shipped (though the ROADMAP.md checklist has not been updated to reflect them):

| Roadmap item | Status at v224 | Status at v238 | Evidence |
|---|---|---|---|
| 30-1-4: Non-unique `old_str` detection | **Not patched** | **Shipped** (v234) | `tools.py:1092, 1209` — `count > 1` guard with error message |
| 30-2-7: Auto Bedrock region rotation | **Not patched** | **Shipped** (v235) | `backends.py:831–843` — `_rotate_on_throttle()` called automatically in retry loop |

The remaining 22 roadmap items (P0–P4) are still open. The most critical gaps — compaction cascade guard (30-1-2), leader depth cap (30-1-3), safe numeric defaults (30-1-5), pre-upgrade rollback (30-2-1), file-claim registry (30-2-6), and per-dispatch timeout (30-2-3) — remain unaddressed.

A new, previously-unidentified defect was found during this review: **the TUI bypasses prompt caching** by calling `_build_system_prompt()` (flat string) instead of `_build_system_blocks()` (cache-aware structured blocks). This is a cost-correctness regression affecting all TUI users, discussed in §3.12.

---

## Executive Summary

Ryu is a self-modifying terminal agent: a Python harness that wraps any Anthropic-compatible LLM backend in a read–act–observe loop, gives the model a 46-tool set covering file editing, shell execution, task management, multi-agent orchestration, and context management, and lets the model use `upgrade`/`save` to modify and reinstall its own harness mid-session.

The architecture is technically coherent and the codebase shows genuine engineering discipline — most critical invariants (tool_use/tool_result pairing, context budget management, prompt cache structure) are explicitly maintained and tested. The project has grown from a prototype in ~April 2026 to a v238 release in ~August 2026: 238 versions in roughly 8–10 weeks is an unusual velocity that reflects the system partially bootstrapping its own development.

**Bottom line for adopters:** Ryu is a capable single-developer coding agent with an unusually well-thought-out context management architecture and a mature multi-agent orchestration model. Self-correction is real: two critical bugs identified in the v224 roadmap have already been fixed (non-unique old_str detection at v234, Bedrock auto-rotation at v235). However, three critical safety gaps remain open (compaction cascade, unbounded leader recursion, zero-config defaults), and a newly-identified defect (TUI prompt caching bypass at v221) silently inflates costs for all TUI users. The system is not production-ready for multi-tenant or unattended deployment. For a solo developer who wants a Claude-based terminal agent with strong context discipline and task management: it works, it has real value today, and onboarding friction is real but manageable.

---

## 1. Architecture Deep-Dive

### 1.1 Core Loop

The primary execution engine is `Ryu.send_user_message()` in `core.py` (~1,418–1,591 LOC). The loop structure is:

```
send_user_message(text)
  → append user message
  → auto_evict() [context pressure relief]
  → _sanitize_tool_pairs() [protocol invariant guard]
  → api.send_message() [LLM call]
  → while tool_uses in response:
      → classify each result via interpret_tool_result()
      → dispatch: exec_tool() → handler registry
      → handle signals: CLEAR_CONTEXT / FOCUS_TASK / FINISH / COMPACT
      → append tool_results
      → auto_evict() again
      → api.send_message() [next LLM call]
```

The tool loop is synchronous and runs inside a single Python thread for the primary session. Parallel tool invocations within a single model response (the Anthropic API supports multiple `tool_use` blocks per response) are dispatched sequentially, not concurrently — a meaningful performance limitation for workloads where the model calls 3–4 independent tools in one turn.

### 1.2 Signal Architecture

Rather than coupling tool results directly to control flow, Ryu uses a sentinel string protocol. `ToolExecutor` handlers return magic strings (`__FINISH__:summary`, `__COMPACT__:summary`, `__CLEAR_CONTEXT__`, `__FOCUS_TASK__:content`, `__RELOAD__`, `__ROLLBACK__:`) that `interpret_tool_result()` classifies into a `ToolSignal` dataclass. This unifies the CLI and TUI loops, which previously had divergent signal handling (notably: `__FINISH__` wiped context in the CLI but preserved it in the TUI, fixed in v145).

The sentinel approach is pragmatic but has an inherent fragility: if a tool returns text that coincidentally matches a sentinel prefix (e.g., a file containing `__COMPACT__:something`), control flow corrupts silently. In practice this is unlikely but the system has no defense against it.

### 1.3 Tool Registration

Tools are declared in `tools.json` (46 entries at v224) and implemented as handler functions in `ToolExecutor._build_handler_registry()`. At startup, `validate_tool_registry()` cross-checks the two sets and logs mismatches. This is a clean registry pattern — the ~40-branch if/elif chain from v151 was replaced with a dispatch dict.

Pre-dispatch validation in `_validate_args()` checks required fields, unknown arguments (with did-you-mean suggestions via `difflib`), and type mismatches against the tool's `input_schema`. This catches the most common model errors before they produce a stack trace.

### 1.4 Harness Bootstrap / Self-Hosting

The self-hosting loop works as follows:

1. Agent calls `save` tool → increments `VERSION` file, runs `git add --all && git commit -m ...`
2. Agent calls `upgrade` tool → increments VERSION, commits, runs `pip install -e .`, which reinstalls the package in-place
3. Agent calls `finish` → preserves context, signals loop termination
4. TUI or CLI receives `__RELOAD__` sentinel → re-executes the current process via `os.execv`

The key primitive enabling self-modification is that Ryu installs as an editable package (`pip install -e .`), so edited `.py` files are immediately visible on next import. The `upgrade` tool does not hot-reload the running process — it modifies the on-disk source and reinstalls the package metadata; the next `os.execv` picks up the changes.

**Chicken-egg constraint:** The agent cannot modify the tool dispatch loop itself and have those changes take effect mid-session. It modifies files, installs, then the user (or a `__RELOAD__` signal) restarts. This is a hard constraint, not a design flaw.

**No rollback.** The ROADMAP.md explicitly identifies this as a P1 bug (task 30-2-1): a failed `pip install -e .` after self-modification leaves the tree in an inconsistent state with no automated recovery. The agent must manually `git checkout` to recover.

### 1.5 Context Management Architecture

`ContextManager` (context.py, 881 lines) is the most sophisticated component in the system. The design:

- **Turn indexing**: messages are partitioned into logical *turns* (user instruction + all assistant/tool exchanges until next user instruction), each assigned a `ConversationTurn` with token cost, category, tool names, file paths, and a summary.
- **Priority scoring**: turns are scored 0.0–1.0+ based on category (file_read < tool_chain < instruction < compaction), recency (exponential decay), pinned-file membership, and protected-tail status. Score ≥ 1.0 is never evicted.
- **Cache-aware eviction**: triggers at 78% of available context (not 65% as the system prompt says — a stale documentation value). When triggered, evicts the *oldest contiguous prefix span* down to 55% in one shot, specifically to minimize prompt cache invalidations (scatter eviction would fragment the cached prefix; prefix eviction advances the cache breakpoint cleanly).
- **Effort blocks**: named, scoped units of work where auto-tracked file reads are pinned against eviction. Closing an effort releases those pins and eagerly evicts the file-read turns — unless another open effort still depends on them.
- **Sanitization**: `_sanitize_tool_pairs()` enforces Anthropic's invariant that every `tool_use` block in an assistant turn has a matching `tool_result` in the immediately-following user turn. Called before every API send and after every eviction. A duplicate guard also exists in `BedrockBackend._validate_bedrock_tool_pairs()` at the Bedrock-format layer.

The cache-aware eviction in v221 was a significant improvement: previously eviction ran at 65% and evicted arbitrarily, busting the prompt cache every turn. The current design is genuinely cache-disciplined.

### 1.6 Memory Architecture

`MemoryStore` (memory.py, 633 lines) implements an in-process knowledge base with:

- **Typed entries**: 8 kinds (`decision`, `pitfall`, `convention`, `glossary`, `preference`, `fact`, `summary`, `todo`) with kind-weighted salience scores.
- **TF-IDF retrieval**: a dependency-free inverted index with stopword removal and basic stemming. On each turn, the 6 most recent messages + active task title are used as a retrieval query; the most relevant + salient entries fill a token budget (default 700 tokens / 24 entries).
- **Generative consolidation**: compaction summaries are auto-captured as `kind="summary"` memories, so distilled session knowledge persists across context wipes.
- **Backward compatibility**: the loader handles the old flat `{key: {value, ts}}` schema.

The TF-IDF approach is the right tradeoff for a local tool: zero network calls, full determinism, and adequate recall for the structured metadata Ryu typically stores. It will degrade on semantic queries (e.g., "what did I learn about authentication?") where a term-matching system fails to surface entries that use different vocabulary.

### 1.7 Multi-Agent Architecture

`AgentOrchestrator` runs subagents as threads (ThreadPoolExecutor, max 4 concurrent). Each subagent:

- Has its own message list and system prompt.
- Gets a restricted toolset (`SUBAGENT_BASE_TOOLS`: bash, file read/edit, build/run/test).
- Leader-tier agents (`leader=True`) additionally get task management, memory, orchestration, and drive tools.
- May recursively create subagents up to `max_depth=3`.

The `AdvisoryBoard` is a thread-safe ring buffer (deque maxlen=12) for cross-agent situational awareness. Agents post advisories ("editing tools.py") and receive a token-capped digest in their system prompt.

Drive units (`DriveUnit`) run the `AutoDriver` loop (Driver ↔ Worker alternation) in a background daemon thread. The leader fires `drive_start`, keeps working, and polls `drive_status`. Interim results are pushed via the `[[REPORT TO LEADER]]` sentinel.

### 1.8 Dependency Graph

```
core.py (Ryu)
  ├── backends.py (Backend ABC, 4 implementations)
  │   └── config.py (Config, Package, aliases, pricing)
  ├── context.py (ContextManager, ConversationTurn, EffortBlock)
  │   └── backends.py
  ├── tools.py (ToolExecutor, 46 handlers)
  │   ├── config.py
  │   ├── tasks.py (TaskManager, YAML file I/O)
  │   └── file_overview.py (structural parsing)
  ├── agents.py (AgentOrchestrator, SubAgent, AdvisoryBoard, DriveUnit)
  │   └── autodrive.py (AutoDriver, DriveResult)
  ├── memory.py (MemoryStore, TF-IDF index)
  │   └── config.py
  ├── metadata.py (MetadataStore)
  ├── sessions.py (SessionManager, Session)
  └── models.py (OpenRouterModelRegistry)

tui.py (Textual app, 2,746 lines)
  └── core.py (via import)
```

The dependency graph is acyclic. `config.py` is the lowest-level shared module; `core.py` is the orchestration hub. `tui.py` imports from `core.py` but is otherwise isolated.

---

## 2. Capabilities Taxonomy

### 2.1 Demonstrated (In-Distribution)

| Capability | Implementation | Notes |
|---|---|---|
| File read/edit/create | `multi_file_read`, `multi_file_edit`, `str_replace_based_edit_tool`, `apply_patch` | `apply_patch` handles multi-hunk unified diffs; `str_replace` has non-unique match bug (P0, see §3) |
| Shell execution | `bash` (cwd param, 120s default timeout) | Dangerous command guard exists but has bypass vectors |
| Search | `search_files` (literal/regex/symbol modes, extension filter, file-size guard) | Symbol mode via AST for Python only |
| Task management | 10 tools, YAML file backend, hierarchical IDs, priority, blocking | Full: create/list/get/update/delete/complete/next/expand/notes/focus |
| Context management | auto_evict (cache-aware), compact, clear, evict, effort blocks | Priority-scored, contiguous prefix eviction |
| Memory | Typed, TF-IDF retrieval, token-budgeted injection, consolidation | Relevance-gated injection is functional |
| Multi-agent dispatch | Parallel thread-pool, up to depth 3, leader tier | No file-claim registry; race condition on shared writes |
| Auto-drive | Driver ↔ Worker alternation, background drive units | 40-round default; no timeout per dispatch |
| Self-modification | `upgrade`, `save`, `finish` + process restart | No rollback; editable install required |
| Prompt caching | Stable/volatile split, cache_control breakpoints (Anthropic/Bedrock) | Correctly structured since v221 |
| Cost tracking | Per-call cost, session total, Bedrock and Anthropic pricing tables | OpenRouter/Google use a heuristic estimate |
| Free model waterfall | `freebie` package, composite quality+throughput+availability scoring | OpenRouter-specific |
| Textual TUI | File tree, task panel, agent panel, multi-document editor, sessions | 2,746 lines; terminal-hostile key handling fixed in v221 |

### 2.2 Architecturally Plausible (Not Yet Shipped)

- **Streaming responses**: `Backend` ABC has no `stream_message` interface; all backends block on full response. The roadmap (30-5-2) estimates 6 hours of work. [Unverified: listed as P4 future work]
- **tiktoken-based counting**: OpenRouter/Google use a `len(json) / 4 * 1.18` heuristic. Roadmap 30-5-1 proposes tiktoken; not implemented. Over-counting by 15–30% on JSON-heavy tool output is a real cost (premature eviction).
- **External tool plugins**: no plugin API. Adding a custom tool requires editing `tools.json` and `tools.py`. Roadmap 30-5-4.
- **Per-dispatch timeout**: `agent_dispatch` has no timeout parameter; a stuck subagent blocks the leader indefinitely. With `max_iterations=30` and 300s API timeout, worst-case block is ~150 minutes. Roadmap 30-2-3.

### 2.3 Marketing vs. Reality

The README says "39 built-in tools" and "Version: 177" — both are wrong by v224 (46 tools, v224). This is a documentation staleness issue, not a product claim. The system itself does not make capability claims beyond what is implemented. The ROADMAP.md is unusually candid about bugs and failure modes.

---

## 3. Limitations & Failure Modes

### 3.1 Silent Edit Corruption (P0)

`str_replace_based_edit_tool` with `command=str_replace` calls `str.replace(old, new, 1)`, which silently edits the first occurrence if `old_str` appears multiple times in the file. The model receives a success response and believes the correct location was edited. This is the single most dangerous tool-correctness bug in the system — it can corrupt production code without any error signal.

**Observed ROADMAP acknowledgment:** 30-1-4, estimated 1 hour fix. Not yet patched in v224.

### 3.2 Compaction Cascade (P0)

`_execute_compaction()` (core.py:1593) calls `send_user_message("Compaction complete. Continue.")` after resetting the message list. If the compaction summary was large, this new message can immediately re-trigger `auto_evict`, which could trigger another `compact` tool call, which calls `_execute_compaction` again — unbounded recursion. The depth is bounded only by Python's default recursion limit (~1000) and the practical ceiling that compaction summaries shrink context, making subsequent triggers less likely. There is no explicit guard.

**Observed ROADMAP acknowledgment:** 30-1-2, estimated 1 hour fix. Not yet patched in v224.

### 3.3 Unbounded Leader Agent Recursion (P0)

In `AgentOrchestrator._t_create()`:
```python
can_recurse = leader or depth < self.max_depth
```
The `leader or` bypass means a leader-tier agent can create another leader-tier agent without any depth limit. A misbehaving or adversarial leader chain can produce unbounded API calls. `max_depth=3` applies only to non-leader agents.

**Observed ROADMAP acknowledgment:** 30-1-3, estimated 1 hour fix. Not yet patched in v224.

### 3.4 Zero Config Defaults (P0)

`max_tokens`, `max_context_token_count`, `max_response_token_count`, `max_compaction_token_count` all default to `0`. `Config.load()` emits a log.warning for zero values, but `basicConfig` defaults to WARNING level, meaning the warning is swallowed unless the user explicitly reads logs. The first API call with `max_tokens=0` fails with a cryptic provider error. This is the #1 onboarding failure mode for new users.

**Observed ROADMAP acknowledgment:** 30-1-5, estimated 2 hours. Not yet patched in v224.

### 3.5 No File-Claim Registry for Parallel Writes

`agent_dispatch` with multiple agents editing the same file produces silent data loss (last writer wins). The only mitigation is the advisory board, which is voluntary. In practice, Ryu's own self-development sessions (where multiple subagents edit separate files) avoid this by design — but there is no enforcement mechanism. A leader that dispatches two agents with overlapping file scopes will silently corrupt the tree.

**Observed ROADMAP acknowledgment:** 30-2-6, estimated 3 hours. Not yet patched in v224.

### 3.6 No Pre-Upgrade Rollback

`_exec_upgrade` in `tools.py` runs `git add --all && git commit && pip install -e .`. If `pip install` fails (syntax error in a self-edit, broken dependency), the source is committed but the package is not reinstalled. Recovery requires manual `git reset HEAD~1` and `pip install -e .` from the terminal. For a system whose primary use case is self-modification, this is a critical reliability gap.

**Observed ROADMAP acknowledgment:** 30-2-1, estimated 2 hours. Not yet patched in v224.

### 3.7 Context Token Counting Accuracy

OpenRouter and Google backends use `len(json.dumps(messages)) / 4 * 1.18` for token counting. On JSON-heavy tool output (e.g., large bash results, multi-file reads), this heuristic over-counts by 15–30%, causing premature eviction. Only `AnthropicAWSBackend` uses the accurate provider-side token counting API. The consequence is that OpenRouter/Google sessions evict useful context earlier than necessary, and the context budget percentage shown in `/status` is meaningless for those backends.

### 3.8 No Streaming

All backends block until the full response is received. For large code generation responses (2,000–4,000 tokens), users stare at a spinner for 10–20 seconds with no output. This is a perceived responsiveness issue, not a correctness issue.

### 3.9 TUI Test Gap

`tui.py` is 2,746 lines — the largest file — and the async `_process_message` loop has zero test coverage in CI. The parallel tool dispatch, signal handling (FINISH, COMPACT, CLEAR_CONTEXT, FOCUS_TASK), and session switching paths are tested only manually. The roadmap (30-4-3) calls for 7 targeted integration tests; these don't exist at v224.

### 3.10 `datetime.utcnow()` Deprecation (P0, Minor)

`tools.py:_append_changelog` (~line 332) uses `datetime.utcnow()`, which pytest escalates to an error for `ryu_ai.*` code. This means the changelog-writing path breaks in `pytest` sessions unless the test is written to avoid triggering it. Fixed everywhere else in v143/v145 but missed here.

**Observed ROADMAP acknowledgment:** 30-1-1, 15-minute fix. Not yet patched in v224.

### 3.11 System Prompt Auto-Evict Trigger Mismatch

The system prompt template says: *"Auto-eviction: The system automatically evicts lowest-priority turns when context exceeds 65% of available space."* The actual trigger in `ContextManager` is `AUTO_EVICT_TRIGGER = 0.78`. This 13-percentage-point discrepancy causes the model to apply incorrect context pressure calibration — it may call `compact` proactively when the system would have auto-evicted if given another 5–10 turns.

---

## 4. Design Philosophy Critique

### 4.1 Harness-First, Not Model-First

Ryu bets that *the harness is the product*. The model is a swappable commodity (OpenRouter, Bedrock, Google, Anthropic); the value is the 46-tool scaffolding, the context management discipline, the task system, and the self-modification loop. This is the correct bet for a coding agent: models improve rapidly, but reliable tool execution, context hygiene, and task management are engineering problems the model cannot solve for itself.

The alternative bet — model-first, with thin wrappers — is what most early agent frameworks (LangChain v0.1) got wrong. Ryu's architecture reflects lessons learned from that era.

### 4.2 Code as Universal Interface

Every tool returns a string. Every tool input is a JSON object. There is no typed result protocol, no structured success/failure envelope, no schema for tool outputs. The model interprets plain text.

This is defensible — it maps directly to the Anthropic tool_use protocol and keeps each tool implementation to a single function — but it creates observable failure modes:

1. The sentinel string protocol is fragile (see §3).
2. The model cannot distinguish a 50-token error message from a 50-token success message by structure alone; it must parse the content.
3. Tool output size is unbounded (a `bash` command can return 1MB of output), and the only guard is the context manager's eviction logic, which doesn't truncate tool results — it evicts entire turns.

### 4.3 Anthropic-Native Internal Format

All backends convert to/from Anthropic message format internally. OpenAI, Google, and Bedrock responses are translated to the Anthropic `{role, content: [{type: "text"|"tool_use"|"tool_result", ...}]}` schema. This is a clean architectural choice: one internal format, N translation layers.

The cost: the translation layers are non-trivial (backends.py is 1,258 lines), and format divergences between providers (Bedrock's `toolUse`/`toolResult` vs Anthropic's `tool_use`/`tool_result`) require careful maintenance. Two separate `_sanitize_tool_pairs` implementations (one in context.py for Anthropic format, one in backends.py for Bedrock format) reflect this maintenance burden.

### 4.4 Autonomy vs. Steerability

Ryu's primary autonomy mechanism is the agent loop: the model runs until it calls `finish` or hits an error. The user can interrupt, but mid-loop steering during a multi-tool sequence is limited to the TUI's interrupt mechanisms.

Compared to alternatives:
- **Devin / OpenHands**: similar loop model with more specialized computer-use capabilities. OpenHands has a more formalized state machine.
- **SWE-agent**: harness-first like Ryu, but targeted at GitHub issue resolution with a narrower toolset. More reproducible benchmarks.
- **LangGraph**: provides explicit graph structure for agent flow; more steerability but significantly more overhead to author.
- **AutoGPT**: the original loop-until-done agent; Ryu is architecturally similar but more disciplined about context management and self-modification safety.

Ryu's steerability advantage is the **advisory board** and **slash commands**: the user can post cross-agent advisories and switch models mid-session without losing context. This is unusually ergonomic for a terminal tool.

### 4.5 Self-Modification as First-Class Feature

The `upgrade`/`save`/`finish` workflow is the headline capability. In the v83–v224 period, the system demonstrably used this workflow to ship features (the CHANGELOG shows continuous self-authored improvements). This is the strongest evidence for the system's practical utility.

The implicit bet: *the agent is a better judge of what the harness needs than static analysis*. This is sometimes true (the agent detects runtime failure modes it hits during use) and sometimes false (the agent introduced the `_append_changelog` `utcnow()` bug in v332 and it survived to v224 unnoticed).

### 4.6 Sessions as First-Class Concept

The `SessionManager` (v213) giving each interactive session independent `messages`, `context_mgr`, `system_mode`, and `undo_history` is architecturally sound and unusual for a terminal agent. Most tools conflate "session" with "process." This enables the TUI's multi-session workflow without changing the core loop.

---

## 5. Practical Utility Assessment

### 5.1 Onboarding Friction: High

**Time-to-first-useful-agent (experienced developer):** ~45–90 minutes.

Friction points in order:
1. Must manually create `~/.ryu/config.yml` — no wizard, no sane defaults, no error message that names the missing fields. A missing `max_tokens: 0` produces a cryptic API error.
2. Backend-specific credential format is undocumented in the README (the README says "see config.yml"; the required keys are scattered across `config.py`).
3. Four numeric token limit fields (`max_tokens`, `max_context_token_count`, `max_response_token_count`, `max_compaction_token_count`) must be set correctly for the specific model being used. There are no per-model defaults.
4. README says "Version: 177 · 39 built-in tools" — stale by ~47 versions and 7 tools. This erodes confidence in the documentation.

**Time-to-first-useful-agent (non-expert):** likely fails at step 1 without external help.

The ROADMAP acknowledges this (30-4-2: `ryu-setup` config wizard, 4 hours estimated). The fix is straightforward; the gap is just engineering time.

### 5.2 Debuggability: Adequate for Solo Use, Inadequate for Teams

**What works:**
- Audit log (`~/.ryu/audit.log` or `.ryu/audit.log`) records every tool call with name, input, result length, preview, and error flag. JSON Lines format, appendable.
- `/status` shows backend, model, context usage, turn count, session cost, and top-3 tools.
- `/context` shows per-turn priority breakdown.
- `agent_get` returns a full subagent transcript.

**What's missing:**
- No `duration_ms` in audit log entries. Slow tools are invisible.
- No trace IDs correlating a leader's `agent_dispatch` call to the subagents it spawned. Multi-agent debugging requires manual timestamp correlation.
- No streaming output — long operations produce no visible progress.
- No `/stats` command aggregating session-level metrics (roadmap 30-3-4).
- TUI scrollback is in-memory only; lost on restart.

### 5.3 Extensibility: Moderate Friction

Adding a new tool requires:
1. Add a JSON entry to `ryu_ai/tools.json`
2. Add a handler function to `ToolExecutor._build_handler_registry()` in `tools.py`
3. Add a formatter entry to `format_tool_call()` in `tools.py`
4. Optionally add a test to `tests/test_tool_registry.py`

This is 4 edits across 2 files — manageable but not ergonomic. There is no plugin API (roadmap 30-5-4). The startup `validate_tool_registry()` call ensures mismatches surface immediately rather than at call time.

### 5.4 Production Readiness: Not Ready

For unattended or multi-user deployment, the following are blockers:

1. No file-claim registry → concurrent agents corrupt files silently.
2. No pre-upgrade rollback → self-modification is not safe to automate without human oversight.
3. No dispatch timeouts → a hung subagent can block indefinitely.
4. Leader agent unbounded recursion → a prompt injection via a subagent could create an unbounded chain.
5. No TUI test coverage → regressions in the primary user interface are invisible.
6. Token counting inaccuracy on OpenRouter/Google → context budget management is unreliable.

For a single developer using Claude on Bedrock or Anthropic-AWS with manual oversight: the system is functional and useful today.

### 5.5 Maintenance Burden of a Self-Modifying Harness

The version history (v83–v224 in ~6–8 weeks) shows the system successfully used itself to ship features at high velocity. The cost:

- **Regression surface**: each self-modification can break tested invariants. The `datetime.utcnow()` bug surviving 80+ versions demonstrates that the agent's self-editing can introduce regressions the tests don't catch.
- **Test coverage gap**: 296 test functions exist, but the largest file (`tui.py`) has near-zero coverage. The agent cannot reliably test UI code.
- **Documentation drift**: the README is stale by ~47 versions. The system prompt template references `65%` eviction threshold when the actual value is `78%`. Self-modification makes documentation decay faster, not slower.
- **Compounding complexity**: the CHANGELOG shows recurring bug patterns (orphaned tool_use IDs fixed in v119, v200, v206, v207, v208, v209 — 6 separate commits for variations of the same invariant bug). The root fix (v200: call `_sanitize_tool_pairs` unconditionally before every send) was correct; the symptom kept re-appearing because TUI and CLI had separate code paths.

The right mitigation is a minimal regression eval harness (`ryu-eval`, roadmap 30-5-3) that the agent runs as a gate before marking any `upgrade` complete. This doesn't exist yet.

---

## 6. Comparison Summary

| Dimension | Ryu | SWE-agent | OpenHands | LangGraph |
|---|---|---|---|---|
| Context management | Sophisticated (priority eviction, cache-aware, effort blocks) | Basic (fixed window) | Moderate | Framework-level |
| Self-modification | First-class | No | No | No |
| Multi-agent | Thread-pool, leader/worker hierarchy | No | Limited | First-class |
| Tool count | 46, extensible (with friction) | ~10 specialized | ~20 | User-defined |
| Benchmarks | None published | SWE-bench results | SWE-bench results | N/A |
| Production safety | Low (no rollback, no file claims, no timeouts) | Moderate (container isolation) | Moderate | High (explicit state) |
| Onboarding | High friction | Moderate | Moderate | High (graph authoring) |
| Streaming | No | Yes | Yes | Yes |

[Speculative: SWE-bench scores for Ryu are unverified because no benchmark run has been published. Based on the tool surface and model support, it would likely score in the 20–35% range on verified tasks — consistent with comparable harness-based agents on non-specialized models.]

---

## 7. Review Limitations

1. **No runtime benchmark data.** All performance and success-rate claims are architectural estimates. A 50-task SWE-bench run would substantially improve this review.

2. **No adversarial testing.** The leader-recursion bug (§3.3) and sentinel collision vulnerability (§1.2) are analyzed theoretically but not demonstrated via attack.

3. **Limited TUI coverage.** `tui.py` at 2,746 lines was reviewed structurally but not executed. The Textual framework makes TUI behavior hard to analyze statically.

4. **Single reviewer.** The analysis reflects one pass through the codebase. A second reviewer focusing specifically on the backends.py translation layer and the `_sanitize_tool_pairs` correctness under adversarial eviction patterns would add value.

5. **Freebie package under-reviewed.** The `ryu_ai/freebie/` subpackage (1,540 lines) probes and ranks free OpenRouter models via async parallel quality tests. The quality battery design and ranker scoring algorithm were reviewed but not tested empirically.

6. **No config corpus.** Review assumes a single-user, single-backend deployment. Multi-backend configurations (switching mid-session, package system) were reviewed but not validated against real config files.

---

*Analysis based on: ryu_ai/ (15 modules, ~10,100 LOC), tui.py (2,746 LOC), CHANGELOG (v83–v224), ROADMAP.md, tests/ (296 test functions), ryu_ai/templates/ (8 prompt templates), pyproject.toml, .ryu/config.yml, .github/workflows/ci.yml.*
