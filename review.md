# Ryu: Architecture Review, Competitive Comparison, and Frontier-Augmentation Roadmap

**Reviewed version:** v305 (348 commits, 308 of them agent-versioned)
**Review date:** 2026-08-17
**Supersedes:** the v275 review (same file). Numbers below were re-measured, not carried forward — three v275 claims had gone stale and one was wrong.
**Method:** direct source ingestion, full test-suite execution, static measurement, and analysis of the 5,412-record audit log. Every quantitative claim states how it was obtained. Speculation is tagged `[Speculative]`.

---

## Executive Summary

Ryu is a ~35.6k-line Python agent harness (18.7k `ryu_ai/`, 5.8k `tui.py`, 11.2k tests) that has been substantially written by itself: 308 of 348 commits carry an agent version stamp. It exposes **47 tools** across **6 LLM backends**, with a Textual TUI, hierarchical tasks, salience-scored persistent memory, recursive multi-agent orchestration, and a supervised background auto-drive mode. **956 tests collect; the suite exits 0.**

**Verdict, one line:** Ryu's *context engineering*, *tool-selection telemetry*, and *self-modification guardrail* are genuinely ahead of the open-source field; its *ecosystem integration* is deliberately absent; and its single most defensible differentiator — zero-cost model failover — **is still built but not wired**, two review cycles after that was first flagged.

### What changed since v275

| | v275 | v305 |
|---|---:|---:|
| `ryu_ai/` LOC | 16,400 | 18,657 |
| Tests (collected, all passing) | 713 | 956 |
| Tools | 48 | **47** |
| Comment lines in source | 1,767 | **28** (all functional pragmas) |
| Officially graded SWE-bench instances | 0 | **1 resolved, n=1** |

The tool count went *down* on purpose. That is the most important line in this table, and §2.3 explains why.

### What is actually differentiated (verified, not aspirational)

| Capability | Evidence | Position |
|---|---|---|
| Cache-aware eviction | `context.py:400-471`, `_select_oldest_contiguous` | **Ahead of everyone.** Evicts the oldest *contiguous prefix* so the cache breakpoint moves once instead of the prefix fragmenting. No competitor does this. |
| Effort-scoped file pinning | `context.py:109-254` | **Unique.** The agent declares a unit of work; files read during it are auto-pinned and immune to eviction until it closes. |
| Tool-selection telemetry | `toolstats.py` (551 LOC), `ryu-toolstats`, `/stats` | **Unique.** No other harness measures whether its own tools get used, over a stated window, against the shell. §2.3. |
| Self-modification guardrail | `tools.py` `_exec_finish` | **Unique.** Refuses to commit unless `ruff check` + an import smoke test + 7 scripted tool-loop evals all pass. This is what makes self-hosting survivable. |
| Salience-weighted memory | `memory.py` (601 LOC) | **Ahead of `CLAUDE.md`.** Token-budgeted injection, recency decay, kind-weights favouring decisions/pitfalls/conventions. |
| Backend breadth | `config.py:BACKEND_NAMES` — 6 backends | **Ahead.** Includes reuse of the Claude Code CLI's own OAuth credentials. |

### The blocker that has now survived two reviews

**`freebie` is 1,445 LOC of ranked free-model failover that the agent loop cannot reach.** `free_auto_failover` is defined at `config.py:334`, written by `/free auto on` at `core.py:1497`, and **read by nothing on the send path** — verified again at v305 by grepping every reference. `FreebieClient` is constructed nowhere outside its own docstrings.

This is not a minor gap. The project's stated objective function is "useful autonomous work per dollar," and the component that would deliver the dollar half does not execute. It has been task 12 since v283. **It is now the single highest-leverage item in the repo**, and it should outrank every remaining roadmap task.

---

## 1. Architecture Deep-Dive

### 1.1 The core loop

`Ryu.send_user_message` (`core.py`) is one flat `while True` — deliberately not a graph:

```
append user turn
  → auto_evict(messages)             # cache-aware; may rewrite history
  → _sanitize_tool_pairs(messages)   # UNCONDITIONAL invariant enforcement
  → api.send_message(messages, system=_build_system_blocks())
  → loop:
      append assistant turn
      collect tool_use blocks; break if none
      break if stop_reason ∈ {end_turn, stop_sequence}   # strip orphan tool_use
      for each tool_use:
          exec_tool → interpret_tool_result → ToolSignal
          dispatch on action ∈ {CLEAR_CONTEXT, FOCUS_TASK, FINISH, COMPACT, TASK_DONE, NORMAL}
```

Two properties are load-bearing:

**`_sanitize_tool_pairs` runs unconditionally.** Every provider rejects a `tool_use` without a matching `tool_result`. Because eviction and compaction *rewrite history*, any of them can orphan a pair. Enforcing the invariant at one choke point rather than at each mutation site is why context surgery is safe here at all.

**Control flow is typed, as of v297.** This is the most significant architectural change since v275.

### 1.2 The control-signal substrate (v297) — a real vulnerability, closed

Until v297, loop control travelled as **magic strings**: a tool returned `"__CLEAR_CONTEXT__"` and the loop pattern-matched it. That meant *any tool echoing untrusted bytes could seize the loop*. `bash cat file` where the file contained `__CLEAR_CONTEXT__` made the agent wipe its own context. **Reproduced, not hypothetical.** `agents.py` already carried a defensive `startswith("__")` hack against exactly this — a tell that the design was known-broken.

v297 replaced it with `ControlResult(str)`:

```python
class ControlResult(str):
    __slots__ = ("action", "payload")
```

The signal is a *typed attribute* set only by `ToolExecutor`/`Ryu`. Subclassing `str` means every consumer — message builder, audit log, subagents, `sequence` steps — is unchanged, and the model sees identical text. Plain strings are now always `NORMAL`, so **content cannot forge control flow**. Legacy prefixes survive only for third-party plugin handlers, scoped by name.

This is the correct fix: it removes a capability rather than filtering it, and the `agents.py` hack was deleted in favour of an `isinstance` check.

### 1.3 Context management — the strongest subsystem

`ContextManager` (824 LOC) indexes messages into turns scored on recency, category, and pins.

**Cache-aware eviction** is the standout. Naive eviction drops the lowest-priority turns wherever they sit, which invalidates the provider's cached prefix at the *earliest* removed turn — so freeing 20% of the window can destroy 90% of the cache. `_select_oldest_contiguous` instead evicts an oldest contiguous run, moving the breakpoint exactly once.

**Effort scoping** (`begin_effort`/`complete_effort`) lets the agent declare a unit of work; files read while it's open are auto-pinned and evicted only when it closes. This directly attacks the failure where an agent evicts the file it is mid-edit on.

**Caveat, and it is a real one:** memory `cache_strategy_verified_v226` is flagged **superseded and wrong**, corrected at v295. The cache instrumentation reported hit rates that did not reflect reality. The *mechanism* is sound and well-tested; the *effect* has a history of being mismeasured. Treat eviction wins as architecturally justified but not independently benchmarked.

### 1.4 Tool registration and the self-hosting primitive

Tools are **declarative**: `tools.json` holds 47 schemas; `ToolExecutor` maps name → handler. Adding a tool means touching schema, handler, formatter, capability, and group. That is five places, and the codebase knows it — **three consistency tests enforce the wiring**:

- `test_every_builtin_tool_has_a_capability` (permissions)
- `test_groups_cover_every_tool_exactly_once` (toolsets)
- `test_readme_group_sizes_match_code` / `test_readme_set_sizes_match_code` (docs)

When I added `lint` and deleted two tools during this session, these tests caught **every** omission, including drifted README tables. This is the mechanism that makes a self-editing agent tolerable: *the registry cannot go half-wired without a red test.*

**The self-hosting loop is:**

```
edit source → `finish` → ruff check → import smoke → 7 scripted tool-loop evals
           → version bump → git commit → pip install -e .
```

`finish` **refuses to commit** if any gate fails. The evals replay scripted `tool_use` through the *real* `send_user_message`, so a self-edit that breaks the loop fails in seconds rather than three hours into a benchmark run.

The chicken-and-egg problem is handled by **process replacement, not hot reload**: `pip install -e .` plus a `__RELOAD__` signal. The agent cannot mutate its own running bytecode; it mutates the source its *successor* will run. This is the only correct answer, and it is one of the sharpest design calls in the project.

### 1.5 Dependency graph

```
config ──> toolsets, permissions, providers
  │
core (3,381 LOC) ─┬─> tools (2,238) ──> tasks, memory, redact, file_overview, toolstats
                  ├─> context (824)
                  ├─> agents (1,003) ──> autodrive
                  ├─> backends (1,912) ──> claude_code_auth
                  └─> commands (declarative registry)
tui.py (5,754) ──> core
freebie (1,445) ──> [ORPHANED: nothing on the send path imports it]
```

`core` ↔ `tools` is circular, broken by lazy imports inside functions. That is a code smell that works but signals `core.py` is doing too much (§3.4).

---

## 2. Capabilities Taxonomy

### (a) Demonstrated in-distro

| Capability | Evidence |
|---|---|
| Self-modification with gated commit | 308 agent-versioned commits; `finish` gate |
| Tool loop across 6 backends | `backends.py`; provider-shape tests |
| Cache-aware eviction, effort pinning | `context.py`; dedicated tests |
| Hierarchical tasks with dependency blocking | `tasks.py`; `task_next` skips blocked |
| Salience-weighted memory | `memory.py`; token-budgeted injection |
| Recursive subagents + supervised drive units | `agents.py`, `autodrive.py` |
| Permission capability model | 5 capabilities over all 47 tools; `yolo`/`gated`/`plan` |
| Sandboxing | write jail (symlink-escape-proof), secret-read denial, bwrap/seatbelt |
| Secret redaction in audit log | `redact.py`; triggered by a **live PAT found in plaintext** |
| Tool-selection telemetry | `toolstats.py`; §2.3 |
| SWE-bench Verified pipeline | **1 instance officially graded `resolved: True`** |

### (b) Architecturally plausible, not demonstrated

- **Free-model autonomy.** All components exist; the wire does not. Task 12.
- **LSP integration** (task 9). Plausible; `search_files` is the natural host.
- **Git worktree isolation** for parallel agents (task 7). `file_claims` already warns on write conflicts, which is the hard half.
- **Schema-economics A/B** (task 22). `--tool-set` shipped at v304 so it is *expressible*; the experiment needs live budget.

### (c) Claims to discount

- **"Benchmarked."** n=1 on SWE-bench Verified. One officially graded pass is a *working pipeline*, not a score. The bench README is commendably honest about this; the number should never be quoted as a rate.
- **Cache hit-rate improvements.** See §1.3 — the measurement was wrong once already.
- **Comment-density as documentation.** After this session's cleanup, source comments are gone by policy; 47% of defs carry docstrings. Rationale lives in git history and `.ryu/rationale-archive.txt`.

### 2.3 Tool-selection telemetry — the most interesting thing in the repo

Most harnesses add tools and assume they are used. Ryu now **measures it**, and the results are unflattering in a useful way. From the 5,412-record audit log (30-day window ending 2026-08-17, per-segment classification of chained commands):

| Capability | Specialist | Bypass rate |
|---|---|---:|
| test | `test` | 95.8% |
| search | `search_files` | 98.8% |
| list | `file_overview` | 95.0% |
| commit | `save` | **25.0%** |

**The finding:** specialists lose on **composition**, not on cost. 72% of bash calls are chains averaging ~4 segments. A specialist cannot be piped into the next stage, so the model reaches for the shell. `save` is the control group that proves the metric moves — it wins because it is *atomic* and does *strictly more* than the one-liner (version bump + changelog + add + commit).

That yields a falsifiable rule, and this session applied it in both directions:

- **Built `lint`** — 151 lint calls in 30 days, **79.5% piped into `tail`/`grep`/`head`**, i.e. the model was hand-rolling summarisation. The new tool groups findings by rule, ranks worst files, truncates, and optionally autofixes. The strictly-more axis is *summary*.
- **Deleted `update_metadata`** — 0 calls in 5,412 records, empty store, superseded by `memory` (142 calls).
- **Deleted `diff_files`** — 0 calls, 100% bypass. Fix-or-delete resolved as delete: **34 of 42 diff segments are `git diff`**, a revision comparison it structurally cannot serve, and 17 of 40 pipe onward. A "fixed" version would still lose on composition.
- **Kept `search_files`** despite 98.8% bypass — it is the only path-gated structured search, and shell search defeats sandbox PATH policy.

**Building the instrument found two classifier bugs, both of which would have indicted the wrong tool:**

1. **Piped pagers counted as file reads.** `grep … | head -60` is a pager on stdin, not a read. 1,285 of 1,595 read-ish segments were pure pipe stages. Corrected read-bypass: **88.3% → 50.9%**, a 4× error.
2. **Heredoc writes counted as reads.** `cat > f <<'EOF'` is a *write*; `multi_file_read` was being blamed for calls that wrote files.

Bug 2 was caught by the task's own mandated hand-validation of 20 flagged pairs. **The aggregate looked entirely plausible with both bugs in place.** This is the third recorded instance of the `instrumentation_confirms_mechanism_not_effect` class and the best argument in the repo for its verification discipline.

---

## 3. Limitations & Failure Modes

### 3.1 The dead-flag class — the harness lies to itself here

`free_auto_failover` is set by a command, asserted by tests, and read by nothing. **The tests certify state mutation, not effect**, so they pass while the feature does not exist. This is the canonical form of the recurring bug class the project has documented three times. The discipline for catching it is now good; the instance that motivated it is still unfixed two reviews later. That gap between knowing and doing is the project's main credibility risk.

### 3.2 Measurement traps, repeatedly

Three separate incidents: cache hit rates wrong (v226→v295), lifetime cd-rate justifying a re-fix of an already-solved problem (v291, change written *and reverted*), and this session's two classifier bugs. The audit log is a **114-day longitudinal record of a harness that changed underneath it** — every aggregate over it is a trap. Windowing is now mandatory in `toolstats`, and the report *states its window*, which is the right fix.

**Residual gap:** origin tagging (`live` vs `test`) shipped only at v296 and covers **146 of 5,412 records (2.7%)**. `/stats` warns loudly when coverage is thin, but until the tagged corpus grows, no tool may be deleted on origin-filtered *rates*. This session's deletions rest on all-time **zero-call** counts, which pollution cannot inflate.

### 3.3 Non-determinism in self-modification

The `finish` gate is deterministic (lint, imports, 7 scripted evals). What it cannot check is *semantic* regression in the agent's own reasoning. The evals replay **scripted** tool_use, so they verify loop plumbing, not judgment. A self-edit that makes the agent measurably dumber while keeping the loop intact passes every gate. The bench A/B harness exists to close this and has run at n=1.

### 3.4 Structural

- **`core.py` is 3,381 lines** and `tui.py` is 5,754. `core` ↔ `tools` circularity is patched with lazy imports. `core.py` holds the loop, the CLI, and ~40 slash-command handlers; the handlers should move.
- **Test suite runtime** is minutes, not seconds, and `finish` runs a subset. The full 956 are not gated on every commit.
- **47% docstring coverage** after this session's comment strip. Rationale is recoverable from git and the archive, but a new reader now leans harder on tests-as-documentation.

### 3.5 Where the harness leaks

- **Sandbox is off by default.** Correct for a solo hacker tool; a real hazard if adopted naively.
- **`bash` remains the universal escape hatch.** Every specialist can be bypassed; sandbox policy is the only thing that isn't. That is the honest trade — see §4.
- **Subagent context is not shared**, by design. Coordination is via `advisory` and file claims — cooperative, not enforced. Concurrent agents can still race; they just get a loud warning.

---

## 4. Design Philosophy Critique

### Bet 1: "The shell is the universal interface" — *correct, and now proven by the project's own data*

Ryu gives the model `bash` plus specialists, and the telemetry shows the model overwhelmingly prefers `bash` (72% of calls are chains). Rather than fight this, v300–v303 **codified** it: a specialist earns its slot only if atomic *and* strictly-more. Most harnesses accumulate tools; Ryu now deletes them on evidence. That is a materially better epistemics than the field.

**The tradeoff is real:** the shell is unsandboxable-by-default and unauditable in structure. Ryu accepts this and compensates with the capability layer and jail.

### Bet 2: "Harness-first, not model-first" — *defensible, unproven*

The wager is that context engineering, memory, and tooling dominate raw model quality. Plausible, and the A/B harness is the right instrument. But the one honest data point cuts the other way: the first SWE-bench pass came from **swapping sonnet→opus** (3 tool calls → 12, and it ran the tests itself), not from a harness change. **n=1**, so it proves nothing — but it is the only controlled comparison in the repo, and it favours the model.

### Bet 3: "Autonomy over steerability" — *the riskiest bet*

Drive units, recursive subagents, and auto-drive optimise for unattended runs. The mitigations (permission modes, `plan`, advisories) are real. But the deeper issue is that **an autonomous agent's self-reports are the least trustworthy telemetry available** — precisely the bug class documented three times here. Autonomy amplifies measurement error.

### Bet 4: "Solo operator, not org platform" — *defensible; own the cost*

MCP, RBAC, OTel, SSO explicitly rejected. Coherent with the objective function. **The honest cost:** rejecting MCP forfeits an entire third-party tool ecosystem that competitors get free. `plugins.py` is more capable per-tool but has a population of ~1.

### Comparison

| | **Ryu** | Claude Code | OpenHands | SWE-agent | Devin | LangGraph | AutoGPT |
|---|---|---|---|---|---|---|---|
| Self-hosting | **Yes, gated** | No | No | No | No | N/A | Partial |
| Context eviction | **Cache-aware contiguous** | Auto-compact | Truncation | Window-limited | Opaque | Manual | Naive |
| Tool-use telemetry | **Yes, windowed** | No | No | Trajectories | No | Traces | No |
| Deletes tools on evidence | **Yes** | No | No | No | No | N/A | No |
| Persistent memory | **Salience-weighted** | `CLAUDE.md` | Basic | None | Yes | External | Vector |
| Permission model | 5 capabilities × 3 modes | Prompt-based | Docker | Docker | Managed | None | None |
| Benchmarked | **n=1** | Yes | Yes (~50%+) | Yes (~65%) | Marketed | N/A | No |
| Ecosystem | Plugins only | MCP | MCP | — | Closed | Huge | Plugins |
| Multi-agent | Recursive + drives | No | Limited | No | No | **Graphs** | Limited |

**Where Ryu genuinely leads:** cache-aware eviction, effort pinning, tool-selection telemetry, evidence-driven tool deletion, self-modification gating.
**Where it genuinely trails:** benchmark evidence (n=1 vs. published rates), ecosystem, multi-agent expressiveness vs. LangGraph's explicit graphs.

**The uncomfortable comparison:** SWE-agent's central published finding is that a *small, well-designed* interface beats a large one. Ryu's telemetry independently rediscovered the same law (specialists lose on composition) with better instrumentation — and then, unlike SWE-agent, *acted on it by deleting tools*. That is the strongest signal in the project.

---

## 5. Practical Utility Assessment

**Onboarding.** `ryu-setup` is interactive; `~/.ryu/config.yml` is required and its absence is a hard error with a clear message. Backend choice is the main friction. **Time-to-first-useful-agent: ~15–30 min** with an API key; longer for Bedrock/Vertex IAM.

**Debuggability.** Strong: `/trace` records request/response envelopes with cache-breakpoint positions and exact schemas; `/stats` shows tool selection; `/context report` shows per-turn tokens; the audit log is redacted and rotated. This is better than most commercial harnesses.

**Observability gap:** no OTel/structured export — deliberate (§4, Bet 4).

**Extensibility.** Adding a tool touches 5 places, but three consistency tests make that safe. `plugins.py` gives external tools without forking.

**Production readiness.** **Not a production multi-user system, and does not claim to be.** No RBAC, no audit trail suitable for compliance, sandbox off by default. For a solo operator on hardware they control — the stated target — it is solid.

**Maintenance burden of a self-modifying harness.** Lower than expected, for one reason: **the gates are executable.** `finish` blocks on lint + imports + evals; three consistency tests block half-wired registries; the README tables are pinned to code. The burden is not "review every agent commit" but "keep the gates sharp." The real cost is *epistemic*: this repo has repeatedly shipped instrumentation that confirmed a mechanism ran rather than that an outcome occurred, and each instance cost a written-and-reverted change.

**Adopt if** you want a self-hosting, context-efficient solo agent and will keep the gates sharp.
**Do not adopt if** you need MCP, multi-user controls, or published benchmark rates.

---

## 6. Priority Roadmap

1. **Wire `freebie` into the send path (task 12).** Highest leverage in the repo. The differentiator exists and does not run. Two reviews is enough.
2. **Run the min-vs-max A/B (task 22).** Now expressible via `--tool-set`. Needs budget, `--repeats ≥ 3`.
3. **Grow origin-tagged corpus.** Unlocks rate-based (not just zero-count) tool decisions.
4. **Split `core.py`.** Move slash-command handlers out; break the `core`↔`tools` cycle.
5. **Semantic self-modification evals.** The gap the `finish` gate cannot see.

---

## Appendix: Review Limitations

- **n=1 benchmarking.** No independent capability measurement. Every "ahead of competitors" claim is about *mechanism*, not outcome.
- **Single-machine, single-operator data.** The audit log reflects one user on one repo. Bypass rates on a Rust or npm project would differ — explicitly why `build`/`run`/`test` were *not* deleted.
- **Origin coverage 2.7%.** Live-vs-test separation is too thin for rate-based conclusions; only zero-call deletions are safe today.
- **Competitor rows are from public documentation**, not hands-on re-testing at this date. `[Unverified]` for anything not in this repo.
- **I am the system under review.** This is a self-assessment by the agent that wrote most of the code, including the telemetry it cites and the two tools it deleted this session. I found and fixed two bugs in my own instrument, which is evidence the discipline works — but not a substitute for external review. **Weight §4 and §5 accordingly.**
- **Not re-audited this cycle:** TUI internals (5,754 LOC), backend-specific provider shapes beyond smoke coverage, `freebie`'s ranker quality (it does not run).
