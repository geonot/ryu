# Ryu: Architecture Review, Competitive Position, and Adoption Assessment

**Reviewed version:** v326 (374 commits, 333 of them agent-versioned)
**Review date:** 2026-10-20
**Supersedes:** the v305 review in this same file. Every number below was re-measured from source and artifacts at v326; none were carried forward.
**Method:** direct source ingestion, full test-suite execution, static measurement, empirical probing of the harness by constructing live `Ryu()` instances, and re-analysis of the audit log. Each quantitative claim states its provenance in Appendix A.
**Audit snapshot:** every audit-derived figure comes from **one frozen copy** taken at 6,954 records (2026-10-20T08:37:54Z). This matters more than it looks: **the log is live, and this review's own tool calls were appended to it as it was being written** — the record count moved 6,855 → 6,954 during a single session. Any figure quoted from this file is a snapshot, not a constant, and a reader re-running the same command will get a different denominator. §3.8 treats this as the hazard it is. Speculation is tagged `[Speculative]` or `[Unverified]`.

---

## Executive Summary

Ryu is a ~19.9k-line Python agent harness (`ryu_ai/`), plus a 5.8k-line Textual TUI and 12.4k lines of tests, that has been substantially written by itself: 333 of 374 commits carry an agent version stamp, and 109 are authored by `Ryu <ryu@local>`. It exposes **47 tools** across **6 LLM backends**, with a flat agentic loop, salient-weighted persistent memory, hierarchical task management, recursive subagent dispatch, a supervised auto-drive mode, and a gated self-modification path.

**1,028 tests collect and pass in 94 seconds.** That number matters more than it looks: it is the largest single asset in the repo.

**Verdict, one line:** the harness engineering is ahead of the open-source field; the *safety architecture is behind it* (`save` runs `git add --all` with no secret gate — §3.11 — while `finish` rigorously blocks code breakage); the *evidence base is still n=1 on one instance*; and the most distinctive strategic bet — zero-marginal-cost autonomy — **has been built but unwired across three consecutive reviews**, while the tools meant to express it register zero calls in the entire audit log.

### What moved between v305 and v326

| | v305 | v326 (measured) |
|---|---:|---:|
| `ryu_ai/` LOC | 18,657 | **19,874** |
| `tui.py` LOC | 5,754 | 5,830 |
| Tests (collected, passing) | 956 | **1,028** |
| Tools | 47 | **47** |
| Backends | 6 | 6 |
| Commit count | 348 | 374 |
| Agent-versioned commits | 308 | 333 |
| Officially graded SWE-bench instances | 1 | **1 (same instance, re-graded 3×)** |
| `freebie` LOC reachable from the loop | 0 of 1,445 | **0 of 1,445** |

Twenty-one versions produced +1,217 lines of harness, +72 tests, and **zero new tools, zero new graded instances, and no change to the one blocker flagged in the last two reviews.** The most user-visible change in that span is a configuration default (v326 switched the default package to Venice / `deepseek-v4-1-flash`). That is a product decision, not an architectural one. Read the table above as a statement about velocity versus direction.

### What is actually differentiated (verified against artifacts, not docs)

| Capability | Evidence | Position |
|---|---|---|
| Cache-aware contiguous-prefix eviction | `context.py:413-438`, `_select_oldest_contiguous` | **Ahead of the field.** Evicts an oldest *contiguous* run so the provider cache breakpoint advances once instead of fragmenting the prefix. No competitor does this. |
| Effort-scoped file pinning | `context.py:35-66, 109-146` | **Unique.** The agent declares a unit of work; files read while it is open are auto-pinned and released on close. |
| Tool-selection telemetry | `toolstats.py` (551 LOC), `ryu-toolstats`, `/stats` | **Unique.** No other harness publicly measures whether its own specialist tools get used, against a stated window. |
| Executable self-modification gate | `tools.py:1813-1866`, `_run_eval_guard` | **Unique in kind.** `finish` refuses to commit unless `ruff check`, an import smoke test, and 7 scripted loop evals pass. |
| Typed control-signal substrate | `core.py:43-64, 157-201` | **Correct fix to a real hole.** Control flow rides a `ControlResult(str)` attribute set only by the executor, so tool *output* can no longer forge loop control. |
| Tool-set ladder with measured schema savings | `toolsets.py`, 8 sets, 11 groups | **Ahead.** `base` = 6 tools at −87% schema tokens; enforced strictly monotonic by test. |

### The blocker, third cycle

**`freebie` is 1,445 LOC of ranked free-model failover that the agent loop cannot reach.** Verified again at v326:

- `free_auto_failover` is *defined* (`config.py:352`), *set* by `/free auto on` (`core.py:1653-1659`), and *asserted* by three tests (`test_slash_dispatch.py:150-154`).
- It is *read* by nothing on the send path. Its only reads are the toggle handler reading its own prior value.
- `FreebieClient` is instantiated nowhere outside its own module docstrings and `examples/bip39_complete.py`.

This is not a small gap. The project's stated objective function is *"maximize useful autonomous work per dollar."* The component that delivers the dollar half does not execute, and the tests certifying it pass — because they assert **state mutation**, not **effect**. Three reviews, same finding, unchanged. That gap between knowing and doing is the single largest credibility risk in the project, and it is more damaging than any missing feature, because the repo's own changelog documents the bug class it is failing to apply to itself.

### The six things I would fix, in order

1. **Gate the commit path against secrets (§3.11).** Highest severity: `_git_save` runs `git add --all` with no secret scan, and the working tree held a card-data-shaped file at review time. One `save` from publishing it.
2. **Wire `freebie`, or delete it and retract the objective function.** A built-and-advertised capability that does not run is worse than an absent one.
3. **Close the fail-open self-modification gate** (§3.1). The guardrail silently degrades to nothing in exactly the environments where it is load-bearing.
4. **Fix the telemetry that indicts a deleted tool** (§3.2). `/stats` currently reports a 100% bypass row for `diff_files`, removed at v303.
5. **Reconcile the two contradictory but correct-looking measurements** of redundant `cd` (§3.5). Either the v294 fix or the v300 metric is wrong; both cannot be right.
6. **Delete the ten zero-call tools using the project's own doctrine** (§3.6).

---

## 1. Architecture Deep-Dive

### 1.1 The core loop

`Ryu.send_user_message` (`core.py:2960-3223`) is a flat `while True` — deliberately not a state graph. The whole control surface is:

```
append user turn
  → auto_evict(messages)                    # cache-aware; may rewrite history
  → _sanitize_tool_pairs(messages)          # one choke point, unconditional
  → api.send_message(messages, system=_build_system_blocks())
  → loop:
      append assistant turn; harvest text/thinking/tool_use blocks
      if no tool_use → END_TURN
      if stop_reason ∈ {end_turn, stop_sequence} → strip orphan tool_use → END_TURN
      if tool-call cap exceeded → strip tool_use, return MAX_TOOL_CALLS
      for each tool_use: exec_tool → interpret_tool_result → dispatch on action
      → auto_evict → _sanitize_tool_pairs → send_message   (per iteration)
```

Two properties are load-bearing and both are implemented correctly:

**Sanitisation is at one choke point, unconditionally.** Every provider rejects a `tool_use` with no matching `tool_result`. Because eviction and compaction *rewrite history*, both can orphan a pair. `context.py:515-590` drops orphaned assistant blocks and strips orphaned results, logging counts. There are exactly two call sites — `core.py:3000` (initial) and `core.py:3211` (per iteration) — and the asymmetry is intentional and easy to audit. This is the reason context surgery is safe here at all.

**Control flow is typed, not pattern-matched (v297).** `ControlResult` subclasses `str` with two slots (`core.py:157-183`), so every consumer — message builder, audit log, subagents, `sequence` steps — is unchanged and the model sees identical text, while the *action* is an attribute only `ToolExecutor`/`Ryu` can construct. Plain strings are therefore always `NORMAL`. Before this, a `bash cat` of a file containing `__CLEAR_CONTEXT__` wiped the agent's own context — reproduced, not hypothetical — and `agents.py` carried a defensive `startswith("__")` hack as the tell. That hack is now an `isinstance` check. This is the correct class of fix: it removes a capability rather than filtering an input.

**What is missing from the loop, and it is deliberate:** no planner, no reflection step, no graph, no retry budget per tool, no cost ceiling per turn (only `max_turns` / `max_tool_calls`). The model is trusted to decide when to stop. §3.7 shows what that costs on real instances.

### 1.2 Context management — the strongest subsystem

`ContextManager` (824 LOC) indexes messages into turns scored on recency, category, and pins; `auto_evict` triggers above `AUTO_EVICT_TRIGGER`, targets `AUTO_EVICT_TARGET`, and refuses to act if it cannot free at least `AUTO_EVICT_MIN_FREE` (avoiding a rewrite that costs more cache than it saves — a genuinely sophisticated detail).

**Cache-aware eviction** is the standout. Naive eviction drops the lowest-scoring turns wherever they sit, which invalidates the provider's cached prefix at the *earliest* removed turn — freeing 20% of the window while destroying 90% of the cache. `_select_oldest_contiguous` walks oldest→newest, stops at the first protected or pinned turn, and returns one contiguous prefix block, so the cache breakpoint simply advances. The docstring states the reasoning explicitly. This is the one place in the codebase where a systems-level cost is reasoned about at the level it deserves.

**Effort scoping** (`begin_effort` / `complete_effort`, `auto_track=True` by default) lets the agent declare a unit of work; files read during it are pinned and immune to eviction until close, then eagerly evicted *unless* a later open effort needs them or they sit in the protected tail. This directly attacks the canonical long-session failure: the agent evicts the file it is mid-edit on. It is the cleanest novel primitive in the repo.

**The honest caveat:** the *mechanism* is sound and well-tested; the *effect* has a documented history of being mismeasured. Memory entry `cache_strategy_verified_v226` is flagged superseded-and-wrong, corrected at v295; `claude-code` reported zero cache reads for months. Treat eviction gains as architecturally justified and **not independently benchmarked** — the A/B arm (H7) exists and has never run.

### 1.3 Tool registration — five places, three tests, one gap

Tools are declarative. Adding one means touching: `tools.json` (schema), a `_exec_*` handler, a formatter, a `CAPABILITIES` entry (permissions), and a `GROUPS` entry (toolsets). That is five places, and the codebase knows it. Three consistency tests enforce it:

- `test_every_builtin_tool_has_a_capability` (permissions)
- `test_groups_cover_every_tool_exactly_once` (toolsets — 11 groups, complete and disjoint)
- `test_readme_group_sizes_match_code` / `test_readme_set_sizes_match_code` (docs)
- `test_sets_form_a_strict_ladder` (min ⊂ coding ⊂ standard ⊂ meta ⊂ complete ⊂ max)

When the agent added `lint` and deleted two tools, these tests caught every omission. **This is the mechanism that makes a self-editing agent tolerable:** the registry cannot go half-wired without a red test.

**The gap is instructive.** `test_readme_group_sizes_match_code` carries the docstring *"Hand-written counts in README have drifted twice. Pin them."* It pins the **tables** by regex. It does not pin the **prose sentence** two lines above the tables — which reads "48 built-in tools" while the registry holds 47 (`README.md:22`). The test was written in response to exactly this drift class and left a hole large enough for the same drift to recur, in the same file, within the same feature. That is a precise illustration of the review's central theme: enforcement is only as good as its coverage, and coverage claims are usually unverified.

Similarly, `toolstats.CAPABILITIES["diff"]["tool"]` still names **`diff_files`**, deleted at v303. `/stats` therefore prints a live row:

```
diff       diff_files                 30      0  100.0%  30
```

A 100% bypass rate for a tool that does not exist. The instrument that justifies deleting tools retains a ghost of a deleted tool as a baseline, and no test notices because the test asserts the *mechanism* (the table exists and parses) rather than the *effect* (every named specialist is in the registry).

### 1.4 The self-hosting loop, and where it is load-bearing

```
edit source → finish → ruff check → `python -c "import ryu_ai; import tui"`
           → ryu-eval (7 scenarios) → version bump → git commit → pip install -e .
```

`finish` **refuses to commit** if any gate fails (`tools.py:1813-1866`). The evals replay scripted `tool_use` payloads through the *real* `send_user_message`, so a self-edit that breaks the loop fails in **0.75 seconds** rather than three hours into a benchmark run. The chicken-and-egg problem is solved by **process replacement, not hot reload**: the agent cannot mutate its running bytecode; it mutates the source its *successor* will run, and `pip install -e .` makes that successor real. This is the only correct answer to the problem, and it is one of the sharpest design calls in the project.

**But the gate is weaker than it reads** — see §3.1. It is fail-open by construction, it covers 7 of 1,028 tests (0.7%), and its lint/smoke checks are skipped entirely when `cwd` is outside the repo.

### 1.5 Dependency graph

Described textually, since a diagram would flatter it:

```
                    __init__.py  (fan-in hub: imports 11 modules)
                         │
      ┌──────────────────┼───────────────────┬─────────────────┐
   core.py ──────────────────────────────► tools.py        backends.py
   (3,602)          runtime import          (2,238)          (2,010)
      │                                        │                  │
      │◄──── ControlResult (function-level) ───┘                  │
      │◄──── (TYPE_CHECKING only) ─────────────┘                  │
      │                                                           │
      ├──► agents.py ──► autodrive.py ──► agent_templates.py      ├──► config.py
      ├──► context.py ──► config.py, backends.py                  ├──► models.py
      ├──► memory.py, tasks.py, sessions.py, conversations.py     ├──► providers.py
      ├──► metadata.py, permissions.py, sandbox.py                └──► claude_code_auth.py
      └──► trace.py, toolstats.py, freebie/ (unreachable)
```

Properties worth stating precisely:

- **`core ↔ tools` is a genuine cycle with two distinct break mechanisms.** `core.py:37` imports `ToolExecutor` at module scope; `tools.py:43` imports `ControlResult` *inside a function* (`_control()`); `tools.py:46` imports `Ryu` under `TYPE_CHECKING`. So the runtime back-edge is a single lazy function-level import. This is cleaner than "patched with lazy imports" implies — it is one symbol, resolved late, and it could be removed by moving `ControlResult` into a leaf module. `[Speculative]` that would also let `core.py` be split without further surgery.
- **`context.py` depends only on `backends` and `config`.** It is the most reusable module in the repo and the only one that could be lifted into a separate package tomorrow.
- **`models.py → config.py` is backwards.** A catalogue module should not depend on the configuration module; this is the kind of edge that makes extraction hard later.
- **Leaves are clean:** `memory`, `tasks`, `trace`, `sessions`, `conversations`, `redact`, `metadata`, `file_overview`, `toolstats` have no intra-package dependencies.
- **`core.py` is still a god module** at 3,602 lines: loop, ~40 slash-command handlers, CLI entry, system-prompt assembly, compaction, and crashover. The handlers are the obvious extraction and the obvious risk (they mutate `self.config` in ~20 places).

### 1.6 Memory

`memory.py` (601 LOC) is a token-budgeted, salience-ranked, relevance-retrievable store: `kind`-weighted (decisions/pitfalls/conventions above transient facts), recency-decayed, injected against a *token* budget rather than a fixed entry count, with TF-IDF recall blended 0.7 relevance / 0.3 salience. Scope is `data_root` (global), not per-project. 40 entries live in this repo.

This is materially better than the `CLAUDE.md` convention it competes with, for one reason: **injection is budgeted and ranked**, so a long-lived project does not monotonically consume context. The weakness is that it is *unverified as an effect* — there is no experiment showing that a memory-equipped run outperforms an equally-budgeted flat file. `[Unverified]`

### 1.7 Orchestration

`agents.py` (945 LOC) + `autodrive.py` (362) implement recursive subagents from named templates, with `advisory` for cross-agent messaging and `file_claims` to warn about concurrent writes. `drive_start`/`drive_status`/`drive_close` expose concurrent background units.

**Usage across 6,954 audited records:** `agent_create` 14, `agent_dispatch` 13, `agent_send` 1, `advisory` 6, `drive_start` **0**, `drive_status` **0**, `drive_close` **0**.

The recursive-subagent subsystem is used, lightly. The *background drive* subsystem — the physical embodiment of the "autonomy over steerability" bet — has never been invoked in the entire recorded history of the project. See §4, Bet 3.

---

## 2. Capabilities Taxonomy

### (a) Demonstrated, with in-repo evidence

| Capability | Evidence | Failure modes observed |
|---|---|---|
| Shell-driven read/act/observe loop | 4,222 `bash` calls; 76% of calls are chains averaging 4.84 segments | Verbose output; 20 KB truncation can hide the salient line |
| Multi-file editing | 882 `str_replace_based_edit_tool` + 256 `multi_file_edit` | Edit-tool mis-typing (§3.4) |
| Hierarchical tasks as YAML | `task_create` 130, `task_complete` 116; 32 task files, 17 complete | Task IDs not readable from bare YAML load (§3.9) |
| Salience-weighted memory | 156 `memory` calls; 40 live entries | Effect unmeasured |
| Context surgery | 229 `clear_context`, 25 `effort`, 4 `context_status`, 3 `context_evict` | Measurement history (§1.2) |
| Gated self-modification | 39 `finish`, 4 `upgrade`; 333 stamped commits | Gate is fail-open (§3.1) |
| Recursive subagents | 14 `agent_create`, 13 `agent_dispatch` | Coordination is cooperative, not enforced |
| Backend breadth | 6 backends; Venice added v322, selection fixed v322a | Provider-error handling was silently mis-scored (§3.8) |
| Non-interactive contract | `TurnResult`/`StopReason`/`EXIT_CODES`; `--max-turns`, `--max-tool-calls` | 33% wall-timeout rate on cheap models (§3.7) |

### (b) Architecturally plausible, not demonstrated

- **Free-model autonomy (H1).** Every component exists. The wire does not. Third review.
- **LSP integration (H8).** `search_files` is the natural host; no code exists.
- **Git-worktree isolation (H5).** `file_claims` already warns on write conflict, which is the hard half.
- **Schema economics (task 22).** Expressible since v304 via `--tool-set`; never run. See §4 for why the token math makes this less promising than it looks.
- **Trajectory emission (`trajs/`).** Required for any leaderboard submission (task 19); not started.

### (c) Claims to discount

- **"48 built-in tools."** 47 in `tools.json`. Prose drift, unpinned (§1.3).
- **"Benchmarked."** One instance, `pytest-dev__pytest-10051`, graded three times across three configurations. n=1. The bench README is commendably explicit that patch rate ≠ resolve rate; the number must never be quoted as a rate.
- **Cache-hit improvements.** Mechanism sound; measurement was wrong once already; no A/B run.
- **"Useful autonomous work per dollar."** The per-dollar half does not execute.
- **Comment density as documentation.** Stripped to 1,739→~0 at v298; **159 prose comments present at v326.** No test or lint rule prevents regrowth, so the convention decayed within twelve versions.

---

## 3. Limitations & Failure Modes

I looked for the repo's own documented bug class (*instrumentation confirms a mechanism ran, not that an outcome occurred*) in its newest code. The project records six confirmed instances (v226 cache, v300 ×2 classifier bugs, v307 ×4 ranker defects, v308 cost, v309 error scoring, v310/v312 bench). **This review adds four more, two of them inside the telemetry layer itself.**

### 3.1 The self-modification gate is fail-open — the most serious defect

`tools.py:1767-1775`:

```python
try:
    from .evalcli import run_evals
    rc, out = run_evals()
except Exception as e:
    log.warning("ryu-eval guard errored: %s", e)
    return ""          # ← empty string means PASS
```

And upstream, `evalcli.run_evals` returns `(0, ...)` when `pytest` is not importable or `tests/eval` is absent (`evalcli.py:44-52`), framing that as "skipped" so `finish` does not hard-fail outside a dev environment.

The consequence: **the guardrail protecting the agent from breaking itself silently disables in exactly the environments where it would be needed** — a fresh checkout, a stripped install, a broken venv, a transient import error. Only the `except` branch is even reachable, because `run_evals` swallows most failures itself.

This is a fail-open security control, and it is the wrong default. A guardrail that cannot run should **block and say so**, not pass quietly. The reasoning that produced it ("don't hard-fail outside a dev environment") is defensible for `pip install -e .` convenience and indefensible for a commit gate whose entire purpose is preventing self-breakage. The asymmetry is easy to fix: fail closed on the commit path, fail open only on the install path. The project has not made that distinction.

The residual gate coverage is also thinner than the changelog implies: **7 evals of 1,028 tests (0.7%)**, and the `ruff`/import-smoke checks are skipped entirely unless `cwd` is inside the repo.

### 3.2 Telemetry indicts a tool that no longer exists

Documented in §1.3. `CAPABILITIES["diff"]["tool"] = "diff_files"` (deleted v303) produces a live `/stats` row reporting 100% bypass for a phantom. Two implications:

1. Any reader of `/stats` is shown a failure attributed to component that does not exist — the exact class the tool exists to prevent.
2. **No test asserts that telemetry's named specialists are members of the registry.** The three consistency tests cover permissions, toolset groups, and README tables; the *fourth* registry consumer — the instrument — is unpinned.

Fix: one test, `set(c["tool"] for c in CAPABILITIES.values() if c["tool"]) <= registry_names`.

### 3.3 `default_package` now silently overrides explicit configuration

v326 changed `Config.default_package` from `""` to `"venice"`, and `Ryu.__init__` applies it unconditionally (`core.py:341`). Verified empirically:

```
config.yml said:  backend: claude-code    model: opus
after Ryu():      backend: compat          model: deepseek-v4-1-flash   provider: venice
```

It also clobbers a *narrowed* tool surface. A config declaring `tools: [bash, multi_file_read]` constructs with **26 tools**, because the package carries `tool_set: coding`.

The changelog is honest about this and explicitly names the trade ("it does trade away the old 'explicit config always wins' precedence"), which is worth credit. But the trade is bad in kind, not degree:

- **It violates the principle of least surprise for the most common configuration path.** A user who has written `backend:`/`model:` has expressed intent; a shipped default should never outrank expressed intent.
- **It silently expands permissions surface.** A deliberately minimal 2-tool harness becomes a 26-tool harness, including `finish`/`upgrade` self-modification tools. That is a security-relevant widening performed by a *default*.
- **It makes the TUI's Opus preset incoherent.** `TUI_DEFAULT_MODEL = "opus"` (`tui.py:4115`) is dead on arrival for any fresh config.

The correct implementation is the one the field settled on long ago: applied default < project config < user config < explicit flag. Ryu now has the *lowest*-precedence source beating the *highest*. This should be reverted, or the default should be `default_package: ""` with `ryu-setup` writing an explicit config instead.

### 3.4 Unknown-tool recovery suggests the worst plausible match

`_did_you_mean` uses `difflib.get_close_matches(..., cutoff=0.5)` (`tools.py:407-411`) over short identifiers. Edit distance is the right tool for one failure mode and the wrong tool for the other, and the split is clean:

| Genuine character-level typo | Suggestion | | Semantic alias a model actually emits | Suggestion |
|---|---|---|---|---|
| `multi_file_rea` | `multi_file_read` ✓ | | `read` | **`upgrade`** |
| `str_replace_based_edittool` | `str_replace_based_edit_tool` ✓ | | `grep` | **`upgrade`** |
| `task_lits` | `task_list` ✓ | | `cat` | **`compact`** |
| `bas` | `bash` ✓ | | `edit` | **`lint`** |
| `contxt_status` | `context_status` ✓ | | `find` | **`finish`**, `lint` |
| `edittool` | (none) | | `exec` | **`sequence`** |
| | | | `write`, `ls`, `diff`, `glob` | (none) |

Genuine typos resolve correctly in 5 of 6 cases. **Semantic aliases fail almost completely** — and those are what a model actually emits when it reaches for `read` or `grep`, because that is the vocabulary of every other harness it has been trained on. The audit log holds 114 `no_such_tool` records plus real model errors: 13 × `bash_exec_typo`, 4 × `read`, 1 × `str_replace_based_edittool`, and 1 hallucinated channel artifact (`multi_file_read<|channel|>analysis`). The 4 consecutive `read` attempts at 2026-07-31 each received "Did you mean: upgrade?" — advice pointing at a self-modification tool, which is worse than silence.

**No alias layer can be derived from edit distance; it must be declared.** A static map (`read`→`multi_file_read`, `grep`→`search_files`, `cat`→`multi_file_read`, `ls`→`file_overview`, `edit`→`str_replace_based_edit_tool`) would fix every case in the right-hand column for ~6 lines of code. This is cheap, high-frequency, and unbuilt.

### 3.5 Two correct-looking measurements that cannot both be right

The v294 changelog claims a shipped fix for the redundant-`cd` tax: primary cwd is now echoed and persisted via `self._shell_cwd` (`tools.py:968-1057`), and I confirmed it is genuinely read back on the next call (`tools.py:979`).

Yet `toolstats` reports:

```
cd-prefixed 67.5%   redundant cd 65.7%
```

My independent replication over the frozen snapshot: **53.0% redundant** (2,237 of 4,222 bash calls; 56.0% cd-prefixed). The discrepancy is fully explained by the metric's keying — `toolstats` infers cwd from the **session** field, and **2,760 of 4,222 bash records carry no session id**, so the untagged cohort computes 47.5% while the tagged cohort computes 63.5% (2,365 cd-prefixed of 4,222 total; 1,462 tagged). The same log yields 47.5%, 63.5%, or 53.0% depending only on which records you admit.

So one of these is true, and nobody has established which:

- **(A)** the v294 fix works, and `toolstats` is measuring something else — "the model re-stated a `cd` it did not need to," which is *model behaviour*, not harness defect; or
- **(B)** the fix covers only leading literal `cd` in the same process while most redundancy happens across process boundaries, so the tax persists.

The metric's *name* implies (B) and its *scope* supports (A). A 65.7% figure that reads as a harness defect rate is being published next to a shipped fix for that defect. **This is the same failure mode as v226's cache rate**, and it should be resolved before the number is cited again.

### 3.6 Zero-call tools contradict the project's own doctrine

The project deleted `update_metadata` and `diff_files` on *zero-call / 100%-bypass* evidence, and articulated a falsifiable rule (a specialist earns its slot only if **atomic AND strictly-more**). Applying that rule to the current registry:

| Tool | All-time calls | Defence |
|---|---:|---|
| `drive_start` / `drive_status` / `drive_close` | 0 / 0 / 0 | **None offered** |
| `agent_templates` / `agent_run_template` / `agent_get` | 0 / 0 / 0 | Partially reachable via `agent_create` |
| `tool_help` | 0 | Discoverability; arguably earns it |
| `get_user_input` | 0 | Interactive-only; legitimately uncountable |
| `build` / `run` | 0 / 0 | Project-type-dependent; the prior review's reasoning is sound here |

**Ten of 47 tools have zero calls in 6,954 records**, and that zero set is identical whether or not this session's records are excluded. The doctrine was applied rigorously to two tools and not applied to three (`drive_*`) with no distinguishing argument. That is selective enforcement of the project's best idea.

### 3.7 The loop has no verification obligation, and the bench shows the cost

The single most consistent failure in the benchmark artifacts is **not** wrong answers — it is *stopping*. Across `hype1` (27 runs):

| Model | end_turn | wall_timeout | api_error |
|---|---:|---:|---:|
| `deepseek/deepseek-v4-flash` | 4 | 4 | 0 |
| `deepseek/deepseek-v4-flash-0731` | 5 | 2 | 1 |
| `openai/gpt-5-nano` | 4 | 3 | 1 (`clear_context`) |
| `qwen/qwen3.8-27b` | 0 | 1 | 7 |

**9 of 27 runs (33%) hit the wall clock**, and the fastest 4-call run in `smoke1`–`smoke3` produced a patch in 12–19 seconds that was graded `resolved: False` and **broke a previously passing test** (`PASS_TO_PASS 14/1`). The harness offers `bash pytest` and does not require it. The prior review flagged this as a hypothesis; it has now survived a second, independent grading cycle (v313) and remains untested as an arm.

The `clear_context` stop on `gpt-5-nano` is its own small horror: a model ended a task by wiping its context, and the run was recorded as a non-error `end_turn`-adjacent outcome.

### 3.8 Measurement traps remain the dominant risk

Beyond the four above: v308 shipped a cost metric that was *structurally incapable of being nonzero*; v309 scored a provider outage as a model's 0%; v310 collided repeats on `instance_id`; v324 found a live PAT in `audit.log` because the redaction rule was defeated by a variable named `KEY`; and the redactor's **verifier** still prints "secrets remain" forever on name-context matches, because `redact_obj` walks values while `has_secret` runs on the whole line — a fix flagged and explicitly deferred.

The generalisation: **every instrument in this repo has been wrong at least once, and the errors were found by disbelieving the output, not by testing the instrument.** The only structural mitigation present is the tri-state measurement discipline in `modelrank`/`model_bench` (UNMEASURED ≠ FAILED), which is genuinely good and should be extended to `toolstats`.

### 3.9 Structural

- **`core.py` 3,602 LOC**, `tui.py` 5,830, `/tools.py` 2,238 — three god modules.
- **Test runtime 94s**; the commit gate runs 0.75s of it.
- **Audit log has no schema version** and holds test-fixture pollution: 114 `no_such_tool` records with `input: {}`, plus `bash_exec_typo` ×13, `read` ×4, `multi_file_read<|channel|>analysis` ×1. `no_such_tool` is the **11th most-called "tool" all-time**, ahead of `file_overview` and `save`. `toolstats`' own docstring acknowledges this ("the log already holds fixture pollution (no_such_tool x37…)") — the count has since tripled, so it is growing, not being drained.
- **Task files don't round-trip cleanly** through a naive loader: `yaml.safe_load` on `.ryu/tasks/*.task` returns dicts without the `id` the filename encodes.
- **Comment convention unenforced** (§2c).

### 3.10 Where the harness leaks

- **Sandbox off by default; `permission_mode: yolo` by default.** Correct for a solo operator's own hardware; a real hazard on first contact. Both are documented in the source and neither is documented at the top of the README's feature list with equal prominence.
- **`bash` is the universal escape hatch.** Every specialist can be bypassed; sandbox policy is the only thing that cannot. This is the honest trade, stated in §4.
- **Subagent context is not shared**, and coordination (`advisory`, `file_claims`) is cooperative. Concurrent writers can race; they get a warning, not a lock.
- **Untracked credential-shaped files in the working directory** (`myserver.key`, `server.csr`). `git ls-files` confirms neither is tracked, and both are gitignored — so this is **not** a leak. But they sit in the tree the agent operates in, in a repo that has already leaked a live key once (v324). `rm` them.

---

### 3.11 The commit path is an unfiltered exfiltration primitive

**This is the highest-severity finding in the review, and it is not a bug in a feature — it is a gap in the safety architecture.**

`_git_save` (`tools.py:1466-1499`) runs:

```python
subprocess.run(["git", "add", "--all"], cwd=cwd, ...)
```

No path allowlist. No denylist check. No pre-commit secret scan. No size or binary heuristic. Every `save`, `finish`, and `upgrade` call therefore stages **the entire working tree**, including files that were never meant to be in version control.

Why this is severe rather than untidy:

1. **The agent calls this autonomously.** There are 39 `finish` and 4 `upgrade` invocations in the audit snapshot. The self-modification loop's terminal step is an unfiltered `git add --all`.
2. **The v324 incident already proved the failure mode.** A live `VENICE_ADMIN_KEY_` was found in plaintext in `audit.log` across 12 entries, because the redaction rule was defeated by a variable literally named `KEY`. The remediation was *a regex for that key shape* — the mechanism that allowed a secret into a committed artifact was left intact.
3. **`.gitignore` is the only control, and it is a hand-maintained denylist.** It covers `*.key`, `*.csr`, `*.pem` (`:49-51`) — good, and it is why `myserver.key`/`server.csr` are currently untracked rather than leaked. But a denylist only excludes shapes someone remembered, which is exactly how v324 failed.
4. **Observed live at review time:** the working tree contained an untracked file named `cards` holding what is formatted as payment-card data — names, 16-digit PANs, expiry dates, and 3-digit verification codes, annotated "venmo idcheck"/"nc". Entries include impossible dates (`06/31`) and repeated columns, so it may be synthetic; it is indistinguishable from real cardholder data by inspection. `git status` reported `?? cards`, meaning **the next `save` or `finish` would have committed it.** I did not run either.
5. **`git log --diff-filter=A` confirms no such file has ever been committed**, and nothing in the tree is staged. This is a latent hazard that has not yet fired, not a past breach.

The design consequence is worth stating plainly: **a self-modifying agent with `git add --all` and no pre-commit secret gate is a credential-exfiltration primitive with a version number attached.** `finish` is carefully gated against *breaking the code* (lint, imports, 7 evals) and completely ungated against *publishing secrets*. The project invested heavily in redacting the **audit log** — a file it owns — and left the **commit path**, which is the one that leaves the machine, unprotected.

Two fixes, both small:

- **Stage explicitly, not `--all`.** Stage the tracked-file delta (`git add -u`) plus an explicit allowlist of new paths the agent intends to add, or run a content scan over the staged diff and abort on any match from `redact._PATTERNS` plus a generic high-entropy rule. Refusing to commit is the correct failure mode; `finish` already knows how to abort with a message.
- **Test the control, not the mechanism.** The existing tests assert that redaction *rules match*; none assert that `_git_save` *refuses a staged secret*. That is the same gap as §3.2 and §3.1: mechanism verified, effect unasserted.

If `cards` is real cardholder data, it should not be in the working tree of any repo an agent operates on, and its presence is a PCI-DSS scope question for the operator rather than a bug in Ryu. But Ryu is one `git add --all` away from publishing it, and that *is* a bug in Ryu.

## 4. Design Philosophy Critique

### Bet 1: "The shell is the universal interface" — *correct, and proven by the project's own data*

Ryu gives the model `bash` plus specialists, and the telemetry shows the model overwhelmingly prefers `bash`: **76% of calls are chains averaging 4.84 segments.** Rather than fight this, v300–v303 codified it into a falsifiable rule — a specialist earns its slot only if **atomic AND strictly-more** — and then *deleted tools on evidence*. `save` is the control group that proves the rule moves: it wins at 40% bypass (vs. 99–100% for `search`, `test`, `diff`) because it is atomic and does strictly more (version bump + changelog + add + commit).

That is materially better epistemics than the field, where tool lists only ever grow. **The tradeoff is real and accepted:** the shell is unauditable in structure, and every specialist is bypassable by construction. Ryu compensates with the capability layer and the jail rather than pretending the shell can be eliminated.

**The critique:** the rule is applied to two deleted tools and not to ten survivors (§3.6), and the instrument enforcing it retains a deleted tool as a baseline (§3.2).

### Bet 2: "Harness-first, not model-first" — *defensible, still unproven, and the evidence keeps pointing the other way*

The wager is that context engineering, memory, and tooling dominate raw model quality. Plausible — and `harness_ab.py` is the right instrument, which has never run a real experiment.

The honest data cuts against: the first resolved instance came from **swapping sonnet→opus** (3 tool calls → 12; ran the tests itself), not from a harness change. v313 reproduced a resolve on `deepseek-v4-flash-0731` — again a model variable, not a harness one. **n=1 each, so neither proves anything**, but every controlled-ish comparison in the repo varies the model, because that is the lever that works.

There is also a quantitative problem with the schema-economics hypothesis (task 22). Measuring myself:

| Set | Tools | Schema tokens | Δ vs full |
|---|---:|---:|---:|
| `max` | 47 | 7,650 | — |
| `coding` (default) | 26 | 4,618 | −40% |
| `min` | 8 | 1,378 | −82% |

Full registry is **7,650 tokens against a 180,000-token window = 4.3%**. `min` saves ~3.2k tokens, or **1.8% of the window**. Combined with the ~934-token system prompt, a `min` run starts at ~2.3k vs ~5.5k. So the ladder's *token* win is small; its real hypothesis must be that **fewer tools improve selection accuracy**, which is unmeasured and is the actual thing task 22 should test. Reframing it as a token experiment would produce a null result and a false negative.

### Bet 3: "Autonomy over steerability" — *the bet that has not been tested, because the feature has never been used*

Drive units, recursive subagents, and auto-drive optimise for unattended runs. Mitigations (permission modes, `plan`, advisories) are real.

But: **`drive_start`, `drive_status`, and `drive_close` have zero calls in 6,954 audited records.** The autonomy subsystem was built, shipped, documented in the README's feature list, and never invoked — not once, in six months, by the agent that wrote it. Meanwhile the subsystem that *is* used for unattended work is `ryu-cli -p` in a loop.

This is the most informative datapoint in the repo about the bet: the author's own revealed preference contradicts the stated bet. It does not prove drive units are useless; it proves they have not been validated even by their author, and that the roadmap has been sequenced around an unexercised capability. Combined with the deeper issue — **an autonomous agent's self-reports are the least trustworthy telemetry available**, precisely the bug class documented ten times here — autonomy amplifies measurement error faster than it produces work.

### Bet 4: "Solo operator, not org platform" — *defensible; own the cost honestly*

MCP, RBAC, OTel, SSO explicitly rejected. Coherent with the objective function, and it keeps the codebase small (19.9k lines, no dependency on an orchestration framework).

**The honest cost:** rejecting MCP forfeits an entire third-party tool ecosystem that competitors get free. `plugins.py` (200 LOC) is more capable per-tool than MCP for in-process tools, but its population is ~1. That is a defensible choice for a tool whose target user writes their own tools; it is fatal for anyone who wants to reuse the ecosystem.

### Comparison

| | **Ryu** | Claude Code | OpenHands | SWE-agent | Devin | LangGraph | AutoGPT |
|---|---|---|---|---|---|---|---|
| Self-hosting | **Yes, gated** | No | No | No | No | N/A | Partial |
| Context eviction | **Cache-aware contiguous** | Auto-compact | Truncation | Window-limited | Opaque | Manual | Naive |
| Tool-use telemetry | **Yes, windowed** | No | No | Trajectories | No | Traces | No |
| Deletes tools on evidence | **Yes** | No | No | No | No | N/A | No |
| Persistent memory | **Salience-weighted, budgeted** | `CLAUDE.md` | Basic | None | Yes | External | Vector |
| Permission model | 5 capabilities × 3 modes | Prompt-based | Docker | Docker | Managed | None | None |
| Control-flow substrate | Typed, injection-proof | N/A | N/A | N/A | N/A | **Graphs (stronger)** | Strings |
| Benchmarked | **n=1 (one instance)** | Yes | Yes (~50%+) `[Unverified]` | Yes (~65%) `[Unverified]` | Marketed | N/A | No |
| Ecosystem | Plugins only | **MCP** | **MCP** | — | Closed | Huge | Plugins |
| Multi-agent | Recursive + drives (unused) | No | Limited | No | No | **Graphs** | Limited |

**Where Ryu genuinely leads:** cache-aware eviction, effort pinning, tool-selection telemetry, evidence-driven tool deletion, self-modification gating, injection-proof control flow.
**Where it genuinely trails:** benchmark evidence (n=1 vs. published rates), ecosystem, and multi-agent expressiveness against LangGraph's explicit graphs — which Ryu does not need, because it does not express multi-step workflows declaratively.

**The uncomfortable comparison:** SWE-agent's central published finding is that a *small, well-designed interface beats a large one*. Ryu's telemetry independently rediscovered the same law — specialists lose on **composition**, not cost — with better instrumentation, and then *acted* on it by deleting tools. That is the strongest signal in the project. It is also, per §3.6, only half-applied.

---

## 5. Practical Utility Assessment

**Onboarding.** `ryu-setup` is interactive and confirms credentials with a one-token call. On `claude-code` it needs nothing (reuses the CLI's OAuth). **But as of v326 the shipped default is a Venice compat package**, which means a fresh install now requires a `VENICE_API_KEY`-class credential before it does anything — and, per §3.3, that default outranks whatever the user writes. The friction profile got worse in the last three weeks.

**Time-to-first-useful-agent:** ~15–30 minutes with a working API key; ~5 minutes on `claude-code` if the CLI is already logged in. Bedrock/Vertex add IAM time. `[Estimate, single-operator experience]`

**Debuggability — the strongest practical attribute.** `/trace` records request/response envelopes with cache-breakpoint positions; `/stats` shows tool selection with a stated window; `/context report` shows per-turn tokens; the audit log is redacted, `chmod 0600`, and rotated. The `--format json` non-interactive envelope plus meaningful exit codes (`EXIT_CODES`, `StopReason`) make it CI-usable. This is better than most commercial harnesses, and it is the payoff for the telemetry investment.

**Observability gaps:** no OTel export, no structured multi-agent trace correlation (deliberate, Bet 4). `end_turn` vs `max_tool_calls` vs `api_error` are distinguishable — that is more than most harnesses offer.

**Extensibility.** Adding a tool touches five places; three consistency tests make that safe *until* you touch the fourth consumer (telemetry), which is unpinned. `plugins.py` allows external tools without forking, at low population.

**Production readiness.** **No, and it does not claim to be.** `permission_mode: yolo` and `sandbox_mode: off` are the defaults. No RBAC, no compliance-grade audit, no multi-tenant isolation. For a solo operator on hardware they control — the stated target — it is solid *provided* they turn the sandbox on for untrusted repos.

**Maintenance burden of a self-modifying harness.** Lower than expected, for one reason: **the gates are executable.** `finish` blocks on lint + imports + 7 evals; four consistency tests block half-wired registries; README tables are pinned to code. The burden is not "review every agent commit" but "keep the gates sharp."

The real cost is **epistemic and it is rising**. Ten documented instances of instrumentation confirming a mechanism rather than an outcome, four of which I found in this pass, two of those *inside the telemetry that justifies tool deletions*. The pattern is not random: instruments are written by the same agent they measure, tested against their own mechanism, and validated by disbelieving their output — which requires the disbeliever to be right. Every fix in this repo's history has been a human-or-agent catching the instrument in the act. **That is a single point of failure, and it is the same point for ten failures.**

**Adopt if** you want a self-hosting, context-efficient, solo-operator agent, you will keep the gates sharp, and you are comfortable being the second pair of eyes on every metric.
**Do not adopt if** you need MCP, multi-user controls, published benchmark rates, or a sandbox-on-by-default posture.

---

## 6. Priority Roadmap

1. **Wire `freebie` into the send path (H1 / task 12), or delete it and retract the objective function.** Third review. The differentiator exists and does not run.
2. **Fail closed on the commit gate (§3.1).** One-line change with the largest safety delta in the repo.
3. **Pin the fourth registry consumer (§3.2).** One test; removes a ghost row from `/stats`.
4. **Revert `default_package` precedence (§3.3).** `""` by default; let `ryu-setup` write an explicit config.
5. **Reconcile the redundant-`cd` numbers (§3.5).** Decide whether the metric measures harness defect or model habit, rename it accordingly, and stop citing 65.7%.
6. **Apply the zero-call doctrine to `drive_*` (§3.6).** Either delete the three tools or record why they are exempt.
7. **Run one real A/B with `--repeats ≥ 3`** — the verification-before-finish arm is the highest-value experiment available, because §3.7 says *stopping* is the dominant failure.
8. **Split `core.py`** — extract slash handlers; move `ControlResult` to a leaf and delete the runtime cycle.
9. **Semantic self-modification evals.** The gap the `finish` gate structurally cannot see.

---

## Appendix A: Measurement Provenance

| Claim | How obtained |
|---|---|
| 19,874 LOC `ryu_ai/` | `wc -l` over all `ryu_ai/**/*.py` (19,874), `tui.py` (5,830), `tests/**/*.py` (12,418) |
| 1,028 tests, 94s, all pass | `python3 -m pytest tests` → `1028 passed in 93.90s` |
| 47 tools | `len(json.load(open('ryu_ai/tools.json')))` |
| 374 commits / 333 stamped / 109 by `Ryu <ryu@local>` | `git log`; authorship via `%an <%ae>` |
| 6,954 audit records, 42 tool names, 2026-04-23→2026-10-20T08:37:54Z | Frozen copy of `.ryu/audit.log` parsed as JSONL; 1 corrupt line. Live file grew 6,855→6,954 during the session |
| Origin coverage 26.0% | 1,048 `live`, 762 `test`, 5,143 untagged |
| 30-day window = 806 records (708 `bash`) | `python3 -m ryu_ai.toolstats --days 30`, on the snapshot |
| Bypass table incl. ghost `diff_files` row | Same command, verbatim output quoted in §1.3 |
| 76% chained / 4.84 segments | Same command, `composition` block |
| 53.0% redundant cd (all-time); 63.5% tagged vs 47.5% untagged | Independent replication over the snapshot, keyed by `session`; 2,760 of 4,222 bash records are untagged |
| `base`/`min`/`coding`/`max` token costs | `len(json.dumps(tools))//4` over `toolsets.resolve(...)`; ±heuristic |
| Did-you-mean behaviour, both columns | Constructed a live `Ryu()`, called `tool_executor._did_you_mean(n)` on 19 inputs (§3.4) |
| 934-token system prompt | Built a live `Ryu()`, joined `_build_system_blocks()` text |
| `default_package` override | Constructed `Ryu()` against a temp `HOME` with explicit `backend: claude-code`, `model: opus`; observed `compat`/`deepseek-v4-1-flash` |
| Tool-list clobber (2→26) | Same method with `tools: [bash, multi_file_read]` |
| Fail-open gate | Read `tools.py:1767-1775` and `evalcli.py:44-52` |
| 7 evals, 0.75s | `pytest tests/eval -q` |
| Zero-call tools | Counter over all 6,954 records vs registry names; identical set excluding this session |
| hype1 stop reasons | Parsed `bench/results/hype1/runs.jsonl` |
| All grading is one instance | Inspected `smoke2/report.json`, `smoke4/report.json`, `hype1/grades/*.json` |
| 159 prose comments | Line scan over `ryu_ai/**/*.py`, excluding `noqa`/`type:`/`pragmas` |
| `_git_save` uses `git add --all`, no secret scan | Read `tools.py:1466-1499`; confirmed no path filter and no scan between stage and commit |
| `cards` untracked at review time | `git status --short` reported `?? cards`; contents inspected (card-shaped records); file **not** committed and `save`/`finish` deliberately not run |
| Credential files untracked | `git ls-files --error-unmatch myserver.key` → not tracked; `.gitignore` has `*.key`, `*.csr` |

## Appendix B: Review Limitations

- **n=1 benchmarking.** No independent capability measurement exists. Every "ahead of competitors" claim in this review is about **mechanism**, not **outcome**. I could not produce an outcome claim, because the repo does not contain one.
- **Single-machine, single-operator data.** The audit log reflects one user on one repo. Bypass rates on a Rust or npm project would differ — explicitly why `build`/`run`/`test` were not indicted in §3.6.
- **The 30-day window is not representative.** All 806 of its records fall on **four calendar days** (381 on 10-08, 100 on 10-09, 191 on 10-16, 134 on 10-20 — the last being this session), and 708 are `bash`. Rates from it are directional only. This is also why the log was frozen: the live file grew while I measured it.
- **I am the system under review, and this is the second time.** I wrote most of this code and the prior review I am superseding. More seriously: **I read the prior review before forming conclusions**, which is an anchoring risk I cannot fully discount. Where I found new defects (§3.1–§3.4), they are backed by reproduced evidence rather than recollection, which is the only protection available. **Weight §4 and §5 accordingly, and treat my own §6 roadmap as the least reliable section** — it is the one place where self-interest and analysis are hardest to separate.
- **Not re-audited this cycle:** TUI internals (5,830 LOC), per-provider response shapes beyond smoke coverage, `freebie`'s ranker quality (it does not run), and `autodrive.py` beyond the fact that its tools are never called.
- **Competitor rows are from public documentation**, not hands-on re-testing at this date. Everything not measured in this repo is `[Unverified]`.
- **I did not verify whether `cards` is real or synthetic cardholder data**, and I deliberately did not inspect it beyond establishing its shape. Whether it is a genuine PCI-DSS exposure is the operator's determination, not mine.
- **One contradiction I could not resolve:** §3.5. I present both readings and decline to pick, because resolving it requires the experiment I am recommending in §6.7.
