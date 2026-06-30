# Ryu: A Technical Review of a Self-Hosted AI Agent Harness

**Version reviewed:** 223 (June 2026)  
**Codebase size:** ~12,500 lines Python across 16 modules + 2,746-line TUI  
**Reviewer scope:** Full source audit — core loop, backends, context engine, memory, agents, TUI, tests, changelog (v83–v223)

---

## Executive Summary

Ryu is a terminal-native, tool-calling LLM agent harness with genuine architectural ambition. It provides a 46-tool execution surface, a priority-based context eviction engine, a multi-tier agent orchestration system, a structured memory store with TF-IDF retrieval, and a Textual TUI — all packaged as an editable Python project that the agent itself can modify and reinstall. This last point is the self-hosting claim: the `upgrade` and `finish` tools execute `pip install -e .` against the live source tree, and the primary use case is Ryu improving its own tooling.

The architecture is coherent and the code is well-organized. The context management system is the strongest component: it correctly handles the fragile tool_use/tool_result pairing invariant that breaks many naive harnesses, implements cache-aware eviction, and provides both automatic and surgical eviction paths. The multi-agent system is genuinely functional — parallel dispatch, recursive delegation up to a depth cap, leader-tier coordinators, and supervised background drive units all work and are tested.

The system falls short of production readiness on several measurable axes: test coverage is incomplete for the most critical paths (TUI loop, compaction cascade), context arithmetic depends on a character-based token estimator that can over-count by 18% relative to real API counts, the "self-hosting" claim is real but fragile (no rollback, no checkpoint-before-self-edit pattern), and the freebie/model-ranking subsystem introduces significant accidental complexity for what is essentially a model-picker. 

**Bottom line for a team evaluating adoption today:** Ryu is a capable, well-engineered coding assistant harness that a small team could adopt for day-to-day engineering tasks in 2–4 hours. It is not a framework for building multi-tenant AI products, nor is it a benchmark-grade eval platform. Its self-modification capability is its most distinctive feature and its most dangerous one.

---

## 1. Architecture Deep-Dive

### 1.1 The Core Loop

The fundamental execution unit lives in `ryu_ai/core.py: Ryu.send_user_message()` (lines 1418–1590). It implements a standard read-act-observe loop:

```
user_message → append to messages → auto_evict → sanitize_tool_pairs
    → api.send_message(messages, system=build_system_blocks())
    → parse response content blocks
    → for each tool_use block:
          exec_tool(tool_use) → ToolSignal
          switch on signal action (NORMAL | CLEAR_CONTEXT | FOCUS_TASK | FINISH | COMPACT | ...)
          accumulate tool_results
    → append tool_results as user message
    → loop back to api.send_message
    → break on end_turn or no tool_uses
```

The loop is explicitly `while True` with break conditions, making it clear but also making interruption fragile. A network error mid-loop (`except Exception: return`) silently drops any accumulated tool_results, potentially leaving the message list in a state that requires `_sanitize_tool_pairs` on the next call to fix.

The `interpret_tool_result()` function (lines 75–90) is the signal dispatch mechanism: magic sentinel strings emitted by tool handlers (`__CLEAR_CONTEXT__`, `__FINISH__:`, `__COMPACT__:`, etc.) are classified into a `ToolSignal` dataclass. This is a deliberate design choice — tool results are strings, so the out-of-band signaling is done via prefixed sentinels. It works, but it means the model could theoretically trigger a compaction by producing a sentinel-shaped string in its response (the sentinel check happens on tool results, not model text, so this is not actually exploitable; the model would have to call a tool that returns the exact sentinel).

### 1.2 Tool Registration Architecture

Tools are defined in `ryu_ai/tools.json` (46 entries) as JSON schema objects with `name`, `description`, and `input_schema`. The `ToolExecutor.__init__` builds two structures at startup:

1. `_tool_def_index`: a `dict[str, dict]` mapping name → schema for O(1) lookup and pre-dispatch validation.
2. `_handlers`: a `dict[str, Callable]` mapping name → handler function.

`validate_tool_registry()` cross-checks these two against each other at startup, logging warnings on mismatch. This is a good practice that prevents silent tool-call failures — the test suite (`test_tool_registry.py`) enforces that every tools.json entry has a handler and vice versa.

The pre-dispatch validation in `_validate_args()` catches missing required fields, unknown arguments (with difflib "did-you-mean" suggestions), and type mismatches before any tool actually executes. This catches a common class of model errors (wrong argument names) and returns an actionable error message rather than a stack trace.

**Composed tools** (defined in tools.json with a `"composed"` key) are executed by `_exec_composed_tool` as sequences of built-in tools, with step output templating via `{{stepN}}` / `{{stepN.field}}` interpolation. This allows tools like `save` (which chains `bash git add`, `bash VERSION increment`, `bash git commit`) to be defined declaratively. [Verified: the `sequence` tool and `save`/`upgrade`/`finish` are all built this way.]

### 1.3 Context Management Engine

`ryu_ai/context.py` is the most sophisticated component. It maintains a `turns` index — logical user→assistant exchanges with token cost estimates, category classifications, file path extraction, and priority scores. The priority scorer (`score_turn`) blends:

- **Category base weight**: compaction (0.90) → planning (0.75) → config (0.70) → instruction (0.60) → tool_chain (0.40) → file_read (0.25) → error (0.15)
- **Exponential recency**: `0.30 * exp(-4 * (1 - position))` — drops sharply from recent turns
- **Size penalty**: `min(0.10, token_cost / 50_000)` — penalizes large turns
- **Protection overrides**: turn 0 (first), last 4 turns (PROTECTED_TAIL), and effort-pinned turns always score 1.0

**Cache-aware eviction** (introduced in v221) is the most important recent addition. Rather than greedily evicting at 65% context usage, auto-evict triggers at 78% and frees down to 55% in one shot, selecting the oldest contiguous prefix span. The rationale: prompt cache breakpoints work best when the surviving suffix is byte-identical across turns; fragmenting the middle of the conversation busts the cache on every turn for negligible savings.

**Effort blocks** (`EffortBlock`, `begin_effort`, `complete_effort`) provide scoped, self-cleaning file context: files read within an effort's span are auto-pinned and released only when the effort closes and no other effort still needs them. This is the recommended primitive for multi-file editing tasks.

**The `_sanitize_tool_pairs` method** deserves special mention. Anthropic/Bedrock's API enforces that every `tool_use` block in an assistant turn is immediately followed by a user turn containing matching `tool_result` blocks. Eviction can split these pairs; so can exceptions mid-loop. The sanitizer detects and drops orphaned pairs before every API send. This has been the source of multiple production bugs (v141, v200, v206–v209) — the changelog records at least 5 separate fixes for orphaned tool_use scenarios.

### 1.4 Memory Model

`ryu_ai/memory.py` implements a typed, salience-scored, token-budgeted knowledge store. Entries carry: `kind` (decision/pitfall/convention/glossary/preference/fact/summary/todo), `tags`, `confidence`, `source`, and access statistics.

Retrieval uses a dependency-free in-process inverted index with stemmed TF-IDF scoring. The `build_prompt_section()` method fills a token budget (default 700 tokens) with the most salient + relevant entries, including all pinned items and high-confidence decisions/pitfalls unconditionally. This is the key design: the store is unbounded; what goes into context is bounded by a token budget and relevance gating.

Compaction summaries are captured as `kind="summary"` entries with `confidence=0.75`, so distilled session knowledge survives context resets. This closes the loop on long-running sessions where important insights would otherwise be lost when the context is cleared.

### 1.5 Multi-Agent Architecture

The `AgentOrchestrator` (`agents.py`) supports:

- **Parallel dispatch**: `ThreadPoolExecutor` with `max_concurrency=4` (configurable), blocking until all futures complete
- **Recursive delegation**: subagents can create their own subagents up to `max_depth=3`
- **Leader-tier agents**: `SubAgent.leader=True` gets the full orchestration toolset including `task_*`, `memory`, `drive_*`; workers get only file/shell/search tools
- **Drive units**: `DriveUnit` runs a Driver↔Worker autodrive loop in a daemon thread; the leader polls via `drive_status` while continuing its own work
- **Advisory board**: `AdvisoryBoard` (deque, maxlen=12) provides a token-capped cross-agent bulletin for situational awareness

Each subagent has its own isolated message list and runs against the same backend as the leader. Agent state is thread-safe via `RLock`; the UI hook `on_event` is invoked from worker threads and bridges to Textual's `call_from_thread`.

### 1.6 Backend Abstraction

`ryu_ai/backends.py` defines an abstract `Backend` with `send_message`, `count_tokens_estimate`, and optional `count_tokens`. Concrete backends:

- **OpenRouterBackend**: OpenAI SDK client pointing at `https://openrouter.ai/api/v1`, with Anthropic↔OpenAI format conversion and 3-retry exponential backoff on 429/502/503
- **GoogleBackend**: Gemini via OpenAI-compatible API
- **BedrockBackend**: AWS Bedrock via boto3 with Anthropic native format; supports multi-region/geo rotation for quota management
- **AnthropicAWSBackend**: Direct Anthropic SDK with workspace header; the only backend implementing `count_tokens` (via the native counting API)

The Anthropic wire format is the internal canonical format. OpenAI-compatible backends use `_openai_format_messages` / `_openai_format_tools` / `_openai_format_response` for translation. The prompt caching layer (`_build_system_blocks`, `cache_control` markers, `_with_tools_cache_breakpoint`) is implemented for AnthropicAWS and Bedrock; OpenRouter and Google flatten to plain text.

### 1.7 The Self-Hosting Loop

The "self-hosting" capability is implemented via three tools:

1. **`upgrade`**: increments `VERSION`, runs `git add --all && git commit`, then `pip install -e .`
2. **`finish`**: similar to `upgrade` but also presents a summary card; signals `__FINISH__` to stop the agent loop without clearing context
3. **`/reload`** (slash command): `pip install -e .` + `os.execv` to restart the process

The agent can thus: edit its own source files → call `upgrade` → the new code is installed → the running Python process continues with the old code (no hot-reload). The new code is available for subprocesses and the next process start. This is not true hot-reload; it's a save-and-reinstall pattern. The `/reload` command attempts a true restart via `os.execv`.

**The chicken-egg dynamic:** Ryu is using Ryu to develop Ryu. The project's `.ryu/` directory contains task files, memory, audit logs, and compaction summaries from the development sessions. The auto-drive transcript in `.ryu/autodrive/20260613-112443.md` shows a real session where Ryu attempted to "bring ryu to production quality" as a goal — hitting max_rounds=20 after genuine reconnaissance and bug identification. This is self-bootstrapped development in practice, not just in theory.

---

## 2. Capabilities Taxonomy

### 2.1 Demonstrated In-Distro (Verified in Source)

| Capability | Evidence | Harness Support |
|---|---|---|
| Tool-calling agent loop | `core.py: send_user_message` + 46 tools | Full |
| File editing (multi-file, patch, diff) | `tools.py: _exec_multi_file_edit, _exec_apply_patch, _exec_diff_files` | Full |
| Shell execution with timeout | `tools.py: _exec_bash` with `subprocess.run(timeout=shell_timeout)` | Full |
| Hierarchical task management | `tasks.py`, YAML files in `.ryu/tasks/` | Full |
| Priority-based context eviction | `context.py: auto_evict, evict_specific` | Full |
| Effort-scoped file context | `context.py: begin_effort, complete_effort` | Full |
| Persistent structured memory | `memory.py: MemoryStore` with TF-IDF retrieval | Full |
| Multi-agent parallel dispatch | `agents.py: AgentOrchestrator._t_dispatch` | Full |
| Leader-tier coordinator agents | `SubAgent.leader`, `LEADER_EXTRA_TOOLS` | Full |
| Supervised background drive units | `DriveUnit`, `drive_start/status/close` | Full |
| Advisory board | `AdvisoryBoard`, cross-agent bulletin | Full |
| Prompt cache breakpoints | `_build_system_blocks`, Anthropic/Bedrock | Partial (not OpenRouter/Google) |
| Token-budgeted memory injection | `memory.build_prompt_section` | Full |
| Self-modification + reinstall | `upgrade`/`finish`/`/reload` tools | Full (no rollback) |
| Session management | `sessions.py: SessionManager` | Full |
| Dangerous command policy | `DANGEROUS_COMMAND_PATTERNS`, `warn/block/allow` | Full |
| Audit logging | `_audit_log` → `.ryu/audit.log` | Full |
| Planner → task decomposition flow | First-message planner_prompt → task_expand | Full |
| Custom domain system prompts | `set_system` → generates + saves custom prompt | Full |
| Freebie model ranking | `ryu_ai/freebie/` — async probing, composite scoring | Full |
| Interactive sessions (TUI) | `SessionManager`, Ctrl+N/Ctrl+Tab | Full |

### 2.2 Architecturally Plausible Extensions

- **[Speculative] True hot-reload**: replacing `os.execv` with Python importlib reloading + re-initialization would require careful state migration; currently `/reload` is process restart.
- **[Speculative] Streaming responses**: the backend `send_message` interface returns a complete dict; streaming would require an interface change across all 4 backends.
- **[Speculative] Persistent agent memory across sessions**: agents currently get fresh message lists on each dispatch; memory persistence would need explicit `memory.set` calls inside agent system prompts.
- **[Speculative] Real-time agent collaboration**: the advisory board is turn-based; true concurrent read/write collision prevention would need file locking.

### 2.3 Marketing Claims vs. Reality

| Claim (README) | Reality |
|---|---|
| "39 built-in tools" | tools.json has 46 entries. The README is stale by 7 tools. |
| "Version 177" in README | Actual version is 223. README not kept in sync. |
| Multi-agent orchestration | Genuine, tested, functional. |
| Auto-driver mode | Genuine; autodrive transcript in repo confirms real use. |
| "Minimal" | 12,500 lines of Python is not minimal by common standards; it is lean relative to the feature surface. |

---

## 3. Limitations and Failure Modes

### 3.1 Context Window Management

**Token estimation accuracy:** The baseline estimator is `len(json.dumps(messages)) / 4 * 1.18`. At a 1.18 safety factor this over-counts relative to actual Anthropic token counts. Only `AnthropicAWSBackend` calls the real counting API; all other backends use the estimate. For a 100K-token conversation with heavy tool output (JSON-dense), the JSON-dump-length heuristic can over-count by 15–30% because JSON structural characters tokenize at higher density than prose. Over-counting causes premature eviction; under-counting causes API 400/413 errors. The 1.18 factor errs toward over-counting, which is the safer direction.

**Cache invalidation on eviction:** Even with the v221 cache-aware eviction improvements, any eviction rewrites the message list and busts the provider cache. The system attempts to minimize this by evicting the oldest contiguous prefix span in one shot. But in a session with heavily interleaved file reads and code edits, the "oldest contiguous span" may be small, making evictions more frequent than ideal.

**Compaction is a nuclear option:** When selective eviction can't recover enough tokens, `compact` wipes the entire context and replaces it with a model-generated summary. The model must generate this summary within `max_compaction_token_count` tokens. If the model produces a summary that itself uses too many tokens, or if it fails (network error, model error), the session loses all conversational state without recovery. There is no checkpoint-before-compact pattern; the `checkpoint` tool exists but is not called automatically before compaction.

**Compaction cascade risk:** After compaction, `_execute_compaction` calls `send_user_message("Compaction complete. Continue.")` — a new agent turn that could itself trigger another compaction if the compaction summary was large. This has a natural floor (the summary is bounded by `max_compaction_token_count`) but is not explicitly guarded.

### 3.2 Self-Modification Hazards

**No transactional self-edit:** When the agent edits its own source files and calls `upgrade`, there is no automatic backup, no git stash, and no recovery path if `pip install -e .` fails mid-edit. The agent could leave itself in a broken state (partially-edited source, failed install) with no way to restore except manual `git checkout`.

**No self-edit awareness:** Multiple subagents could edit the same source file concurrently (the only protection is the advisory board, which is voluntary). The `agent_dispatch` → parallel subagents pattern with file scope overlap is an explicit footgun.

**Non-determinism in self-modification:** The agent improving its own prompts, tools, or logic via LLM-generated code cannot be deterministically verified. There is no eval harness — no benchmark the agent runs against itself after self-modification to confirm capability was not regressed.

### 3.3 Agent Orchestration Failure Modes

**Blocking dispatch:** `agent_dispatch` is synchronous from the leader's perspective. If a subagent gets into an infinite tool loop (hitting `max_iterations=30`) or blocks on a slow bash command, the leader waits. The leader has no timeout parameter for individual dispatches.

**Subagent message list isolation is good; filesystem is not:** Subagents share the filesystem. If two subagents receive "refactor this module" tasks and both edit the same file, the last writer wins. The advisory board is the only mitigation, and it requires agents to voluntarily post advisories.

**Drive unit error propagation:** If a `drive_start` unit's thread throws an unhandled exception, `unit.status = "failed"` is set and `unit.error` holds the traceback, but the leader receives no notification. The leader must poll `drive_status` to discover failures. A leader that fires-and-forgets without checking `drive_status` will silently lose the work.

**Recursion depth:** `max_depth=3` is hardcoded in `AgentOrchestrator.__init__`. Leader-tier agents bypass this cap (`can_recurse = leader or depth < self.max_depth`). A leader-tier agent that creates another leader-tier agent that creates another leader-tier agent creates unbounded recursion depth for leaders. [**This is a real gap:** the depth cap applies to workers, not leaders.]

### 3.4 Tool Execution Hazards

**`bash` is fully unrestricted by default:** `dangerous_commands = "warn"` means the agent prints a warning but executes anyway. With `allow`, there is zero safety net. A model that miscalibrates the scope of a cleanup command (`rm -rf` with wrong path) will execute it. The `DANGEROUS_COMMAND_PATTERNS` list is minimal (8 patterns) and easily bypassed (e.g., `rm --recursive --force` vs. `rm -rf`).

**`shell_timeout=120s`:** Long-running build or test commands will succeed within this window, but interactive commands (a server start that never exits) will time out with no signal to the model that the command is still running.

**`str_replace_based_edit_tool` with non-unique `old_str`:** The implementation relies on Python's `str.replace(old, new, 1)` semantics — first occurrence. If the model provides a non-unique `old_str`, the wrong location gets edited with no error. This is a common failure mode in all harnesses that use this editing primitive.

### 3.5 Backend-Specific Failure Modes

**OpenRouter and Google lack prompt caching:** `_build_system_blocks()` returns structured cache-aware blocks for Anthropic/Bedrock; these are flattened to plain text for OpenRouter/Google via `_system_to_text`. The system prompt is rebuilt on every turn, adding latency and cost.

**Bedrock region rotation is manual:** `/region rotate` cycles through regions, but the agent must explicitly call it on throttling. There is no automatic quota rotation on 429 responses — `BedrockBackend._send_message_impl` retries with backoff on 429 but does not rotate regions.

**Freebie waterfall reliability:** `FreebieClient` uses a session blacklist for failed models. If the OpenRouter API for listing free models returns stale data, or if a probed model times out during ranking (15s timeout), it gets blacklisted for the session. The composite score (quality×0.6 + availability×0.2 + throughput×0.2) is a reasonable heuristic but not independently validated against real-world reliability.

### 3.6 Where the System Lies to Itself

**"Minimal" claim in README:** The system is 12,500 lines of Python, a 2,746-line TUI, and a 1,044-line tools.json. This is a substantial codebase with significant complexity in the context engine, memory store, and agent orchestration. It is minimal relative to LangGraph or AutoGPT, but it is not minimal in any absolute sense.

**Token count in system prompt:** The system prompt says "Max context token count: {{ max_context_token_count }}" — but this is the configured value, not the actual model context window. If `max_context_token_count` is set to 100K but the model's real window is 200K, the agent will evict unnecessarily. If it's set too high, API errors will result.

**README version mismatch:** README says "Version: 177" and "39 built-in tools." The actual version is 223 with 46 tools. The README has not been updated in ~46 versions.

**Accuracy of `datetime.utcnow` in `_append_changelog`:** `tools.py: _append_changelog` still uses `datetime.utcnow()` (deprecated since Python 3.12) despite a broad sweep to timezone-aware datetimes in v143 and v145. This is a correctness issue (the changelog timestamps are technically wrong) and a DeprecationWarning.

---

## 4. Design Philosophy Critique

### 4.1 Core Bets

**Bet 1: Code as the universal interface.** Ryu represents all state as files (tasks as YAML, memory as JSON, audit logs as JSONL, compaction context as plain text). There is no database, no in-memory object graph that needs serialization. This is defensible: it makes the state inspectable, diffable, and editable by both humans and the agent. The cost is that concurrent writes from parallel subagents have no transactional semantics.

**Bet 2: Harness-first, not model-first.** Ryu does not include model evaluation, prompt engineering frameworks, or chain-of-thought scaffolding. It provides a rich execution environment and lets the model decide what to do with it. This is the right bet for a coding assistant (models are good at code; the harness should not constrain them) but means capability is entirely model-dependent — with a weak model, the 46 tools become clutter.

**Bet 3: Autonomy with soft guardrails.** The dangerous command policy is `warn` by default — the model sees the warning in its context but can proceed. The philosophy is to inform rather than block, trusting that a capable model will course-correct. This is the right trade-off for a trusted-operator setting (a developer running their own agent on their own machine) and wrong for any multi-tenant or untrusted setting.

**Bet 4: Single-process self-modification.** The agent running the harness is also the agent improving the harness. This creates extremely tight feedback loops — a fixed harness bug is immediately available to the running session after `/reload`. The risk is that a self-modification regression affects the session that caused it, with no rollback path.

### 4.2 Comparison to Alternatives

**vs. LangGraph:** LangGraph provides explicit graph-based workflow orchestration with typed state, checkpointing, and interruption. Ryu's agent loop is a free-form `while True` with tool dispatch — more flexible for open-ended tasks, but no graph-level replay or state visualization. Ryu has a more capable context management system; LangGraph has superior orchestration transparency.

**vs. OpenHands (formerly OpenDevin):** OpenHands runs in a sandboxed container with browser, terminal, and file system access. It has a more production-focused security model. Ryu runs in the host process with direct filesystem access — lower overhead, higher risk. OpenHands has broader tool coverage (browser); Ryu has deeper context management.

**vs. SWE-agent:** SWE-agent uses a custom ACI (Agent-Computer Interface) optimized for repository-level software engineering tasks. It benchmarks well on SWE-bench. Ryu has no SWE-bench evaluation. SWE-agent is narrower in scope; Ryu is broader (writing, research, multi-agent, memory, self-modification).

**vs. Devin/Claude Code:** Commercial products with proprietary context management. Ryu is fully open and auditable. The context eviction and memory systems in Ryu are more sophisticated than what can be inferred from commercial product descriptions, but commercial products have substantially more investment in evaluation.

**vs. AutoGPT:** AutoGPT is architecturally similar (tool-using agent loop with planning) but has much more machinery around goals, sub-goals, and reflection. Ryu is deliberately simpler — no explicit goal hierarchy beyond the task system, no reflection loop. AutoGPT's complexity is its main liability; Ryu's is more disciplined.

### 4.3 Tradeoffs the Authors Made

**Tradeoff accepted: Sentinel-based inter-tool signaling.** Tool results that return magic strings (`__FINISH__:`, `__COMPACT__:`, etc.) for control flow is a pragmatic but fragile interface. It conflates the tool result channel with the control channel. The payoff is that both CLI and TUI consume the same `interpret_tool_result()` classifier without needing a different return type. The risk is that any tool handler could accidentally return a sentinel-shaped string.

**Tradeoff accepted: Character-based token estimation for non-Anthropic backends.** Accurate token counting requires a network call or a local tokenizer. For OpenRouter and Google, `len(json.dumps) / 4 * 1.18` is used. The 1.18 factor makes the system conservatively evict earlier than necessary rather than risk API errors. This is the right direction.

**Tradeoff accepted: No eval framework.** Ryu does not include benchmark tooling, automated regression testing for LLM behavior, or output validators. This is intentional (the focus is the harness, not the model) but means capability claims are anecdotal.

**Tradeoff accepted: Single `tools.json` schema.** All 46 tools are described in a single JSON file read at startup. Adding a new tool requires editing `tools.json`, adding a handler in `tools.py`, and running `validate_tool_registry()` to check consistency. The alternative (code-first tool registration via decorators or metaclasses) would enable dynamic tool registration but would lose the single-file schema view used by the model. The chosen design is more auditable.

---

## 5. Practical Utility Assessment

### 5.1 Onboarding Friction

**Time-to-first-useful-agent:** 30–60 minutes.

Steps: `pip install -e .` → create `~/.ryu/config.yml` with backend credentials → `ryu` or `ryu-cli`. The hard stop is credential configuration: the user config is **required** (raises `FileNotFoundError` if absent). No interactive setup wizard. The README has a minimal config example but does not document which of the four backends' credential fields are needed for each cloud provider.

**Config footgun:** `max_tokens`, `max_context_token_count`, `max_response_token_count`, and `max_compaction_token_count` are all `int = 0` in the dataclass. If not set in `~/.ryu/config.yml`, API calls will fail with cryptic errors (0-token limit → API rejects). The code logs warnings (`log.warning("Config: max_tokens is %d — API calls will fail")`) but does not provide defaults or halt startup.

### 5.2 Debuggability

**Audit log:** Every tool call is logged to `.ryu/audit.log` as JSONL with timestamp, tool name, input, result length, and 500-char result preview. This is excellent for post-hoc debugging.

**Context report:** `context_status` tool and `/context` command render a per-turn breakdown with token cost, priority score, category, file paths, and an ASCII bar chart. This is unusually good observability for a harness.

**Agent transcripts:** `agent_get` returns the last 6000 characters of a subagent's message/tool transcript. For debugging multi-agent failures, this is the primary instrument.

**TUI:** The Textual TUI renders tool calls as collapsible blocks with result previews. Markup-safety bugs were fixed in v214 (ToolBlock now passes literal `Content` to Collapsible titles). The file tree panel, task panel, and agent panel provide live state visibility.

**Weak spots:** No structured trace ID linking agent dispatches to their results. No timing information in the audit log. TUI scrollback is per-session but not persisted to disk — restarting the TUI loses all rendered history.

### 5.3 Production Readiness

**Not production-ready** by standard software engineering criteria:

1. **No test coverage for TUI loop:** The TUI's `_process_message` loop (2,746-line `tui.py`) has test coverage only for hotkey resolution (`test_tui_hotkeys.py`) and markup safety (`test_tui_markup.py`). The core async agent dispatch, tool rendering, and session switching paths are untested in CI.

2. **No authentication layer:** The agent has unrestricted shell access. There is no sandboxing, no user authentication, no rate limiting.

3. **Self-modification with no rollback:** The `upgrade` and `finish` tools commit to git and reinstall. If the new code is broken, recovery requires manual git operations.

4. **Single-user design:** The codebase has no multi-user state management, no access control, and no concept of isolated workspaces.

5. **Missing error telemetry:** Tool errors are logged to audit.log and tracked in `_session_tool_errors`, but there is no structured error reporting, alerting, or aggregation.

### 5.4 Extensibility

Adding a new tool requires three coordinated changes:
1. Add entry to `tools.json` (name, description, input_schema)
2. Add handler to `ToolExecutor._build_handler_registry()` in `tools.py`
3. Add formatter to `format_tool_call()` (optional but needed for readable TUI display)

The `validate_tool_registry()` call at startup will catch mismatches immediately, so this is low-risk mechanically. Conceptually, adding a new backend requires subclassing `Backend` and implementing `send_message` + `backend_name`; the format conversion helpers (`_openai_format_*`) make this straightforward for OpenAI-compatible providers.

### 5.5 Maintenance Burden of a Self-Modifying Harness

The system has been actively developed across 140+ versions (v83→v223) with substantive changes every few days. The changelog records genuine, non-trivial improvements: the prompt caching fix (v221), the orphaned tool_use fixes (v141, v200, v206–v209), the memory upgrade (v197), the leader-tier agent system (v205), drive units (v210), and sessions (v213).

The maintenance pattern is: Ryu develops Ryu. This creates tight feedback — bugs discovered during development are fixed in the same session. But it also means the codebase may have fewer eyes than a community project, and the test suite (296 tests, primarily unit) does not cover the highest-risk paths (TUI loop, self-modification cascade, concurrent agent file conflicts).

**Estimated maintenance burden for an adopter:**
- Keeping the harness working with model updates: **low** (model is configured, not hard-coded)
- Debugging unexpected agent behaviors: **medium** (audit log helps, but no trace IDs)
- Adding organization-specific tools: **low** (well-structured extension points)
- Keeping up with upstream changes: **medium** (active development, no versioned stability guarantees)

---

## 6. Quantitative Observations

- **Codebase size:** 12,500 lines Python, 223 versions, ~3 months of development visible in changelog
- **Tool count:** 46 registered tools (README says 39 — 7 undocumented)
- **Test count:** 296 test functions across 14 test files
- **System prompt size (approximate):** Base template is 95 lines / ~9,740 bytes. With project metadata, memory injection (700-token budget), and live status tail, the full system prompt is approximately 2,000–3,500 tokens per turn before caching
- **Context eviction threshold:** AUTO_EVICT_TRIGGER = 78% of available context; frees to 55%
- **Memory injection budget:** 700 tokens default, max 24 entries
- **Agent limits:** max_depth=3, max_concurrency=4, max_iterations=30
- **Token estimation buffer:** 1.18x character-based estimate (intentionally conservative)
- **Advisory board:** maxlen=12 items, max 240 chars per item, max 600 chars per digest injection
- **Drive unit default:** max_rounds=40 for background drive units; /drive CLI defaults to 1000 (effectively unlimited)

---

## 7. Review Limitations

This review is based on static source analysis, changelog review, and the single available autodrive transcript. The following information was not available:

1. **No benchmark data:** Ryu has not been evaluated on SWE-bench, HumanEval, or any other standardized coding agent benchmark. Capability claims are architectural, not empirical.

2. **No real-session telemetry:** How often does compaction actually trigger? What is the real-world tool error rate? What fraction of multi-agent dispatches succeed on first attempt? The audit log exists but no aggregate analysis was performed.

3. **No adversarial testing:** The dangerous command filter, the sentinel-injection scenario, and the concurrent subagent file conflict scenario were analyzed theoretically but not tested empirically.

4. **TUI code path coverage:** `tui.py` at 2,746 lines is the largest single file and has the least test coverage. The review's conclusions about TUI correctness rely primarily on changelog analysis (bug fixes observed) rather than direct testing.

5. **External validation of freebie ranking:** The quality battery in `ryu_ai/freebie/ranker.py` (25 questions, weighted) is a reasonable quality proxy but its correlation with real-world task performance on the target use cases is unverified.

6. **No user/community feedback:** This review is based entirely on the source code and its own documentation. There is no external community discourse, issue tracker, or user reports to draw on.

---

## Appendix: Architecture Dependency Graph (Textual)

```
Config (config.py)
  └── loads ~/.ryu/config.yml + .ryu/config.yml
  └── provides tools list (tools.json), all templates, all thresholds

Backend (backends.py)
  └── OpenRouter | Google | Bedrock | AnthropicAWS
  └── send_message(messages, system, tools_override) → dict

ContextManager (context.py)
  └── depends: Backend (count_tokens), Config (thresholds)
  └── index_turns → score_turn → evict/pin/effort lifecycle

MemoryStore (memory.py)
  └── persistent: .ryu/memory.json
  └── build_prompt_section(query, budget) → injected into system prompt

MetadataStore (metadata.py)
  └── persistent: .ryu/metadata.json
  └── build_prompt_section() → injected into system prompt

SessionManager (sessions.py)
  └── owns N Session objects (each: messages + ContextManager + system_mode)
  └── active session delegates to Ryu properties

TaskManager (tasks.py)
  └── persistent: .ryu/tasks/*.task (YAML)

ToolExecutor (tools.py)
  └── depends: Ryu (for agent property delegation)
  └── _handlers dict → exec_tool(tool_use) → str signal
  └── _validate_args → pre-dispatch schema check

AgentOrchestrator (agents.py)
  └── depends: Ryu (api, config, tool_executor)
  └── SubAgent registry → ThreadPoolExecutor dispatch
  └── AdvisoryBoard → cross-agent digest
  └── DriveUnit registry → daemon threads

AutoDriver (autodrive.py)
  └── depends: Backend (_Speaker protocol)
  └── Driver↔Worker alternation → DriveResult

Ryu (core.py)  ← central coordinator
  └── owns: Backend, SessionManager, ToolExecutor, AgentOrchestrator,
            MemoryStore, MetadataStore
  └── send_user_message → core tool loop
  └── _build_system_blocks → system prompt assembly
  └── handle_slash_command → /model, /drive, /advisory, etc.

tui.py  ← TUI front-end
  └── depends: Ryu (all state via properties)
  └── Textual app: ConversationPane + FileTreePanel + TaskPanel + AgentPanel
  └── _process_message → async version of core loop

ryu_ai/client.py  ← library client (not used by tui/cli)
  └── RyuClient: thin wrapper for external embedding
```
