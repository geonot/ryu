# Ryu: Architecture Review, Competitive Position, and Adoption Assessment

**Reviewed version:** v345 (393 commits; 128 authored by `Ryu <ryu@local>`; 350 carrying `[N]` version stamps)
**Review date:** 2026-10-28 (source snapshot)
**Supersedes:** the v326 review of this file. Every figure below was re-measured at v345. Where a v326 finding is now fixed, it says so and cites the commit that fixed it.
**Method:** direct source ingestion, static measurement, empirical probing by constructing live `Ryu()` instances against synthetic `HOME` directories, and re-mining the full audit log (8,700 records: `audit.log.1` 8,164 + `audit.log` 536). Speculation is tagged `[Speculative]` or `[Unverified]`.
**What I did not do:** I did not run the full test suite to completion (it exceeded a 600s timeout — see §5.5), and I made **zero live model calls**. All behavioral claims come from code reading, harness self-report, or the persisted audit log.

---

## Executive Summary

Ryu is a ~20.6k-line Python agent harness (`ryu_ai/`, 51 files) with a 5,841-line TUI (`tui.py`) and 14,501 lines of tests, 1,168 collected tests, 49 tools, and a genuinely unusual property: it **measures and commits its own code through the same tool interface it gives the model**. It is substantially self-authored — 128 of 393 commits are by `Ryu`, and 350 carry agent-assigned version stamps.

**The headline change since v326 is real and material.** The three-cycle blocker — `freebie`, 1,445 LOC of ranked free-model failover that the loop could not reach — **is wired**. `core.py:678` routes every send through `_send_message`, which fails over on transient errors and empty completions, and it is deliberately backend-agnostic (a Venice primary can fail over). That is the largest credibility repair in the project's history, and the fix is honest: `test_free_failover.py` explicitly asserts *effect, not state*, and the test docstring calls out that the old tests "checked `config.free_auto_failover is True`, never that a failing request actually failed over."

**But the review found a new, severe defect in the same family as the old one.** `default_package: "venice"` silently overrides an *explicitly configured* backend and model when the configuration is supplied in the **user** config file. I proved this empirically: a `~/.ryu/config.yml` containing `backend: anthropic` / `model: claude-opus-4-6` produces a live `Ryu` instance running `venice/deepseek-v4-1-flash`. The guard that is supposed to prevent this (`config.explicit`) is populated in the *project* config loop (`config.py:485`) and **not** in the *user* config loop. The agent is silently substituted onto a different model than the operator asked for, with no warning. See §3.2.

**Verdict, one line:** the harness engineering remains ahead of the open-source field on context management and self-measurement; the free-tier autonomy story is now *actually implemented* rather than merely built; but the configuration layer has a silent-substitution bug that violates operator intent, the self-modification guardrail is fail-open, and the evidence base is still **n=1 on a single SWE-bench instance across four runs**.

### What moved between v326 and v345

| | v326 | v345 (measured) |
|---|---:|---:|
| `ryu_ai/` LOC | 19,874 | **20,636** |
| Tests collected | 1,028 | **1,168** |
| Tools (`tools.json`) | 47 | **49** |
| Commits | 374 | **393** |
| `Ryu`-authored commits | 109 | **128** |
| Officially graded SWE-bench instances | 1 (re-graded 3×) | **1 (4 smoke runs, same instance)** |
| `freebie` reachable from the loop | **0 of 1,445 LOC** | **Wired** (`core.py:678-800`) |
| Loop evals behind the `finish` gate | 7 | 7 (unchanged) |
| `permission_mode` default | `yolo` | `yolo` (unchanged) |

The version delta is +762 LOC of harness, +140 tests, +2 tools, and **one blocker closed**. That is the best direction-of-travel record of any span in this project's history. It is also still **one graded instance**.

### What is actually differentiated (verified against source, not docs)

| Capability | Evidence | Position |
|---|---|---|
| Cache-aware contiguous-prefix eviction | `context.py:413-438` `_select_oldest_contiguous` | **Ahead of the field.** Evicts an oldest *contiguous run* so the provider cache breakpoint advances once instead of fragmenting the prefix. The docstring states the rationale correctly. No mainstream competitor does this. |
| Effort-scoped file pinning | `context.py:35-66` `EffortBlock` | **Unique.** Declare a unit of work; files read while it is open are auto-pinned, released on close unless still depended on. |
| Tool-selection telemetry | `toolstats.py` (551 LOC), `/stats` | **Unique.** The harness measures whether its own specialist tools get used. I used it as a primary evidence source for §3.4. |
| Executable self-modification gate | `tools.py:1817-1844` | **Unique in kind.** `finish` refuses to commit unless `ruff`, an import smoke test, and 7 loop evals pass. |
| Typed control-signal substrate | `core.py:43-64`, `ControlResult(str)` | **Correct fix to a real hole.** Control flow rides a `str` subclass set only by the executor, so tool *output* cannot forge loop control. |
| Tool-set ladder, measured | `toolsets.py`: BASE **6**, MIN **8**, KIT **17**, CODING **28**, STANDARD **34**, ORCHESTRATOR **36** of 49 | **Ahead.** `max` → `base` is **−88%** schema tokens. Groups expand to individual names in exactly one place (`expand()`), so "a set's capabilities are its tools' capabilities" holds by construction. |
| Backend collapse | v330: 6 backends → 2 classes / 2 dialects / 5 profiles | **Correct simplification.** Deleted Bedrock and the provider axis rather than maintaining them. |

### The three things I would fix first

1. **Fix the `explicit`-set bug (§3.2).** An operator's configured model is being silently replaced. This is the most dangerous class of bug an agent harness can have, because the operator cannot see it and the agent cannot report it. One line: add `cfg.explicit.add(k)` to the user-config loop at `config.py:465-469`.
2. **Make the self-modification gate fail *closed* (§3.1).** `evalcli.run_evals` returns `rc=0, "skipped"` when `tests/eval` is absent or pytest is missing. Outside a repo checkout the guardrail is a no-op — precisely where a self-edit is most likely to be unreviewed.
3. **Add a content gate to `save` (§3.3).** `_git_save` runs `git add --all` with no `has_secret` check. `has_secret` exists (`redact.py:112`) and is called by **exactly one** non-test caller: a standalone script. `.gitignore` now covers `*.key`/`*.csr` (a v326 fix), which mitigates the specific incident but not the class.

---

## 1. Architecture Deep-Dive

### 1.1 The core loop

The loop is flat and single-threaded per turn, and its shape is the conventional one: send → parse tool calls → execute → append results → repeat. What distinguishes it is that **all sends funnel through one choke point**.

`Ryu._send_message` (`core.py:684-727`) is the only path to the model. It:
1. calls `self.api.send_message(...)` — the primary backend;
2. on exception, checks `_free_failover_available() and _is_transient_error(exc)` and, if both hold, delegates to `_free_failover`;
3. on success but an *empty* completion, also delegates to `_free_failover`. An empty completion is treated as a failure, which is the right call for an autonomous loop — an empty turn would otherwise silently end the drive.

`send_message` is then exposed as a **backend-shaped alias** so a `Ryu` instance can stand in for its own backend during auto-drive driver turns (`core.py:729-745`). That is a small piece of design that pays off: failover covers the orchestration paths, not just interactivity.

Control flow does **not** ride on string matching of tool output. `ControlResult(str)` (`core.py:43-64`) is a `str` subclass carrying a `ToolSignal`/`StopReason` attribute set only by the executor. `interpret_tool_result` reads the attribute, with `_legacy_signal_from_text` as a compatibility shim. This closes what would otherwise be a prompt-injection hole: tool output containing `__TASK_DONE__` can no longer terminate a task. **This is correct and I found no bypass.**

Failure point: the loop has **no verification obligation**. Nothing requires the agent to check that its edit did what it claimed. §3.5 quantifies the cost.

### 1.2 Context management — still the strongest subsystem

Four mechanisms, all real:

- **Salience scoring + `PROTECTED_TAIL`.** Recent turns are protected; older turns are scored and evicted.
- **Contiguous prefix eviction** (`_select_oldest_contiguous`, `context.py:413-438`). Walks oldest→newest, stops at the first protected or high-scoring turn, so the evicted region is one prefix block and the surviving suffix stays byte-identical. This preserves the provider's prompt-cache hit rate across an eviction. **This is the single most sophisticated piece of engineering in the repo.**
- **Effort scoping** (`EffortBlock`). Open an effort, every file read is pinned; close it, pins release and the effort's exclusive reads are eagerly evicted — but only if nothing later still depends on them.
- **Compaction** (`compact`) as the last resort, plus explicit `context_evict` with `auto`/`aggressive`/`ultra` targets (0.55/0.40/0.30 of available).

**Config inconsistency:** defaults are `max_context_token_count=180_000`, `max_response_token_count=16_000`, `max_compaction_token_count=8_000` (`config.py:316-318`). These sum to **204,000**, which exceeds a 200k window. The tool guidance tells the agent to compact when `context + response + compaction > max_context`, so the compaction trip-point is 204k against an assumed 200k ceiling. `[Unverified]` — I did not confirm which model window this was calibrated against, but the arithmetic does not close for a 200k model.

### 1.3 Tool registration — five places, one test, one remaining gap

A tool exists only when it appears in **all** of:

1. `ryu_ai/tools.json` — the schema the model sees (49 entries);
2. `ToolExecutor.HANDLERS` in `tools.py` — the callable;
3. `toolsets.GROUPS` — one of 11 groups, for set expansion;
4. optionally `toolsets.ALIASES` — 27 aliases;
5. `permissions.TOOL_CAPABILITIES` — `read`/`write`/`exec`/`spawn`, for gating.

`_check_registry` (`tools.py:160-173`) diffs declared vs handled and warns on both directions. I observed it fire live: `tool registry mismatch: handler 'get_user_input' has no matching tools.json definition`. That warning is a **false positive when `allow_user_input=False`** — `core.py:300-301` filters the tool out of `config.tools` but leaves the handler registered, so the consistency check reports a mismatch that is actually intended state. Minor, but it trains the operator to ignore a warning that exists to catch real drift.

The gap: the check validates two of the five places. A tool present in `tools.json` and `HANDLERS` but absent from every `GROUPS` entry is invisible to set-based configs and **nothing warns**. `[Speculative]` on impact — I did not find an instance in the current tree.

### 1.4 The self-hosting loop, and where it is load-bearing

Self-modification runs through the same `save`/`finish` tools the model uses on any repo:

```
model → finish(message)
      → [if cwd is the ryu repo]:
          ruff check .          —— blocks on style/lint
          python -c "import ryu_ai; import tui"   —— blocks on import breakage
          run_evals()           —— 7 loop scenarios, offline, ~seconds
      → _tag_pre_upgrade()       —— rollback tag
      → _git_save()              —— VERSION++ , git add --all , commit
      → pip install -e .         —— blocks-and-reports on failure
```

`_tag_pre_upgrade` + the rollback hint in the failure message (`tools.py:1802`) is a genuinely good pattern: a failed self-install hands the operator a copy-pasteable `git reset --hard <tag>`.

**The dependency graph, textually:**

```
core.Ryu
 ├─ config.Config ── packages / profiles / tool_set
 ├─ backends.create_backend ── dialects.{openai,anthropic}
 │     └─ (failover, on transient) → freebie.FreebieClient
 │                                     ├─ freebie.ranker  (probe + score)
 │                                     └─ freebie.store   (persisted ranking)
 ├─ context.ContextManager ── EffortBlock, salience, contiguous evict
 ├─ memory.MemoryStore ── key/summary/data, salience, consolidate
 ├─ tasks.TaskManager ── hierarchical YAML
 ├─ agents.* ── SubAgent / DriveUnit / AdvisoryBoard / FileClaimRegistry
 │     └─ autodrive.AutoDriver → (uses Ryu.send_message recursively)
 └─ tools.ToolExecutor
       ├─ permissions.PermissionManager  (yolo|gated|plan)
       ├─ sandbox.SandboxPolicy          (off|jail|docker)
       ├─ plugins.load_plugins
       ├─ toolstats (telemetry) ←→ .ryu/audit.log
       └─ evalcli.run_evals  ← tests/eval (the self-mod gate)
```

The load-bearing edge for self-hosting is `tools.ToolExecutor → evalcli → tests/eval`. **That edge is the entire safety story for self-modification, and it is conditional** (§3.1).

### 1.5 Memory (changed materially since v326)

v328 rewrote memory to key/summary/data with **no prompt injection**. Verified: `grep` for prompt-injection of memory in `ir.py`/`core.py` returns nothing. Memory is now *pull-only* — the agent finds memories via `memory_list`/`memory_get`/`memory` search.

This is architecturally cleaner (no context bloat, no stale-memory poisoning of every turn) and it is **also why `memory_get` registers zero calls** in 8,700 audit records (§3.4). Pull-only memory plus a model that does not habitually pull equals memory that is written and never read. `memory` (write/search) has 165 calls; `memory_get` has 0. That asymmetry is the tell.

### 1.6 Orchestration

`agents.py` (948 LOC) provides `SubAgent`, `DriveUnit`, `AdvisoryBoard`, and `FileClaimRegistry` (write-path claims to prevent two agents clobbering one file). `autodrive.py` (366 LOC) runs planner/driver/worker roles through `run_auto_drive`.

**Critical observation:** `agent_dispatch` has **13** audit calls, `agent_create` **14**, and `drive_start`/`drive_status`/`drive_close` have **zero** across all 8,700 records. The orchestration machinery is exercised, but the auto-drive surface — the thing the `driver_prompt.txt`, `worker_prompt.txt`, and `planner_prompt.txt` templates exist to serve — has never been invoked by the agent. `docs/ROADMAP.md` item 4 concedes this: the free-tier overnight soak "has never been done."

---

## 2. Capabilities Taxonomy

### (a) Demonstrated, with in-repo evidence

| Capability | Evidence |
|---|---|
| Multi-file edit with batched reads | 302 `multi_file_edit` + 238 `multi_file_read` calls |
| Hierarchical task management | 133 creates, 120 completions, 41 updates, 18 gets |
| Persistent keyed memory (write + search) | 165 `memory` calls; `MemoryStore` with salience + `consolidate` |
| Free-model failover on transient failure | `core.py:684-800`; `test_free_failover.py` asserts effect |
| Self-commit with lint + import + eval gate | 39 `finish`, 63 `save`, 4 `upgrade` |
| Recursive subagent dispatch | 13 `agent_dispatch`, 14 `agent_create` |
| Deterministic loop regression suite | 7 evals, offline, `ryu-eval` CLI |
| Tool-set ladder with measurable savings | `expand()`; base = 6 tools = −88% |
| Secret redaction at write time | `redact.py`, 15+ provider patterns, wired into audit writes |

### (b) Architecturally plausible, not demonstrated

| Capability | Why unimplemented in practice |
|---|---|
| Zero-marginal-cost autonomous runs | Code now exists end-to-end; **never executed overnight.** ROADMAP item 4. |
| Auto-drive (planner/driver/worker) | All three `drive_*` tools: 0 calls. `run_auto_drive` reachable but unused. |
| Parallel/non-blocking agent fan-out | ROADMAP item 5: `agent_dispatch` waits for the slowest agent. |
| Compaction under real pressure | 3 `compact` calls; no eval covers eviction under load (ROADMAP item 2). |
| Adversarial robustness | No red-team suite in `tests/`. |
| Cross-model portability of behavior | 2 backends / 2 dialects, but all behavioral evidence is from one model family. |

### (c) Claims to discount

- **"49 tools."** Accurate as a count of *declarations*. Eleven are never called (§3.4). The effective tool surface is **~38**, and the *used* surface is smaller still.
- **SWE-bench performance.** Four runs, one instance, one resolved. `report.json` states `total_instances: 500, submitted_instances: 1`. This is a smoke test, and `swebench_run.py`'s own summary JSON carries the honest disclaimer *"patch_rate is NOT resolve rate."* Any external claim of benchmark capability should be rejected until n ≥ 50.
- **"Autonomous."** With `permission_mode: "yolo"` default and zero drive-tool usage, "autonomous" currently describes an unattended interactive session, not a self-directed agent.

---

## 3. Limitations & Failure Modes

### 3.1 The self-modification gate is fail-open — still the most serious structural defect

`evalcli.run_evals` (`evalcli.py:38-62`):

```python
eval_dir = find_eval_dir()
if eval_dir is None:
    return 0, "ryu-eval: tests/eval not found (not a repo checkout) — skipped"
try:
    import pytest
except ImportError:
    return 0, "ryu-eval: pytest not installed — skipped"
```

Both "not a repo checkout" and "pytest missing" return **rc=0**, i.e. pass. `_run_eval_guard` (`tools.py:1762-1779`) returns `""` on pass and on exception ("guard errored"). So:

- installed from PyPI (no `tests/`) → **no eval gate, `finish` commits**;
- pytest absent → **no eval gate**;
- `run_evals` raises for any reason → **no eval gate**.

The guardrail is designed to "only bind where the suite exists," which is a defensible *deployment* choice and an indefensible *safety* choice, because the environments with no test suite are exactly the ones where nobody is reviewing the agent's diffs. The lint gate and the import-smoke gate are unconditional by comparison, which makes the asymmetry arbitrary rather than intentional.

**Fix:** distinguish "skipped because not applicable" from "skipped because guard unavailable," and require an explicit `RYU_ALLOW_UNGATED_SELF_EDIT=1` to proceed in the latter case.

### 3.2 `default_package` silently overrides **user**-config backend/model — NEW, SEVERE

`core.py:340-352`:

```python
user_chose = bool(self.config.explicit & {"backend", "model", "default_package"})
if self.config.default_package and not user_chose:
    ...apply venice package...
```

The comment above it says *"``default_package`` is a convenience default, not an override. It used to win over an explicit backend/model in config.yml."* That fix is applied to the **project** config only. In `Config.load`, `cfg.explicit.add(k)` appears at **line 485 only**, inside the project-config loop. The user-config loop (`config.py:463-469`) calls `setattr(cfg, k, v)` and **never records the key as explicit**.

**Empirically proven.** With `~/.ryu/config.yml`:

```yaml
backend: anthropic
model: claude-opus-4-6
anthropic_api_key: sk-ant-...
```

and an empty project directory, a live `Ryu(allow_user_input=False)` reports:

```
user config asked : anthropic / claude-opus-4-6
Ryu resolved to   : venice / deepseek-v4-1-flash | tool_set = coding
explicit          : set()
```

The operator's explicit model choice is discarded, replaced by the shipped default, **with no warning**. Consequences:

- every user-level config in the field that sets `backend`/`model` is silently overridden to Venice;
- the agent's behavior, cost profile, and capability change without the operator's knowledge;
- any A/B comparison run from user config compares the wrong thing — which may explain part of the tool-usage distribution in §3.4;
- it is *invisible* to the agent (it sees only the resolved config), so the agent cannot report it.

This is the same failure family as the v326 blocker — a mechanism that looks wired and is not — moved from feature code into config resolution, where it is harder to test and worse to hit. That the guard was written, documented, tested for project config, and omitted for user config is the exact defect the project's own `test_config_readers.py` was created to prevent.

### 3.3 `save` is an unfiltered commit primitive

`_git_save` (`tools.py:1470-1502`) does `git add --all` then commit. There is **no** `has_secret` check on staged content. `has_secret` exists at `redact.py:112` and has exactly one non-test caller: `scripts/redact_audit_log.py`.

Mitigation achieved since v326: `.gitignore` now covers `*.key`, `*.csr`, `*.pem`, `/.ryu/audit.log*`. That prevents the *specific* incident (a TLS key and a card-data-shaped file in the working tree). It does not address the class: any secret in a non-ignored file, or in a file whose extension is not covered, is committed by a single `save` call. Given the agent runs with `yolo` permissions by default and `save` has 63 calls, the blast radius is one bad turn.

**Fix:** stage into an index, run `has_secret` over the diff, and refuse on hit with the same fingerprint-preserving message `redact` already produces.

### 3.4 The tool-usage telemetry indicts the harness's own design

Full audit log, 8,700 records, by tool:

| Tool | Calls | Share |
|---|---:|---:|
| `bash` | 5,669 | **65.1%** |
| `str_replace_based_edit_tool` | 932 | 10.7% |
| `multi_file_edit` | 302 | 3.5% |
| `clear_context` | 291 | 3.3% |
| `multi_file_read` | 238 | 2.7% |
| **`no_such_tool`** | **182** | **2.1%** |
| `memory` | 165 | 1.9% |
| `search_files` | 164 | 1.9% |

Restricted to the **live** window (538 records, `origin: live`), `bash` is **409 calls = 76.0%**. It got *worse* on the live channel, not better.

Three findings here:

1. **"Bash-for-everything" survives v341.** v341 claims to have fixed this by generating tool-use guidance from the live tool set. The live ratio says otherwise: the model still reaches for the shell for reads, searches, and listings that have dedicated tools. Telemetry is measuring the pathology and the repo is not acting on the measurement — which is the exact failure mode `toolstats.py` was built to make impossible.

2. **182 `no_such_tool` calls (2.1%)** are failed tool-name resolutions. Alongside them: `bash_exec_typo` ×13, `read` ×4, `str_replace_based_edittool` ×1, and one entry recorded literally as **`multi_file_read<\|channel\|>analysis`**. That last one is a **leaked model special token** landing in the tool-name slot — direct evidence that the harness is not sanitizing assistant output before using it as a dispatch key. The `difflib` recovery (`tools.py:412-415`, cutoff 0.5) then guesses a replacement from a corrupted name. At cutoff 0.5 the guess space is wide; `[Speculative]` on whether it has ever selected a *destructive* tool in place of the intended one, but 182 unknown-tool events is a large sample to have never audited.

3. **Zero-call declared tools (11 of 49):** `agent_get`, `agent_run_template`, `agent_templates`, `build`, `drive_close`, `drive_start`, `drive_status`, `get_user_input`, `memory_get`, `run`, `tool_help`.

   `build` and `run` at zero is striking: the project has configured build/run commands (`config.py:358-359`) and shipped dedicated tools, and the agent used `bash` instead. `[Speculative]` — the bench tool histogram for `smoke4` shows `bash: 10`, consistent with the same substitution.

### 3.5 The loop has no verification obligation

The `finish` gate verifies *the project's* health (ruff, import, 7 evals). Nothing verifies that the agent's own claimed work is correct. The task-completion path (`_build_task_summary`) reports completion as a fact, seeded from the model's `result` string.

Evidence of cost: `clear_context` at 291 calls (3.3%) is the third-most-used tool in the entire log. A high `clear_context` rate is a symptom of context exhaustion, which in turn is a symptom of unverified exploration — reading broadly, not converging. `compact` is used only 3 times, suggesting the operator works around pressure manually rather than letting the harness handle it.

### 3.6 Measurement traps

- The audit log is **live and appended to by the review process itself** (v326 already documented this). My 8,700 figure is a snapshot at review time; a re-run gets a different denominator. Any percentage here is a snapshot.
- `patch_rate` is explicitly **not** resolve rate, and `swebench_run.py` says so in every summary it writes. Good hygiene — but `report.json`'s `total_instances: 500` next to `submitted_instances: 1` is easy to misread as "ran 500."
- `freebie`'s ranker (`ranker.py`, 699 LOC) contains probe-based scoring with adversarial checks (`_graduated_water_jug`, `_parses_json_with`, `_has_number`). If the probes are non-deterministic across runs, the ranked order is not reproducible, and the store persists it. `[Unverified]` — I did not inspect probe determinism.

### 3.7 Where the harness leaks

- **`multi_file_read<\|channel\|>analysis`** in the tool name — unsanitized model output used as a dispatch key (§3.4).
- **`get_user_input` registry warning** fires whenever `allow_user_input=False`, because the handler is registered and the tool definition is filtered. A warning that fires on intended state (§1.3).
- **Permission defaults fail open**: `permission_mode: "yolo"` (`config.py:344`), and an *unknown* mode string falls back to `yolo` with a warning (`permissions.py:190-193`). A typo in `permission_mode: gatd` yields full permissive execution. `sandbox_mode` defaults to `"off"` (`config.py:345`).
- **`redact` corrupts config text (found by writing this review).** The `env_secret` pattern is `\b([A-Z0-9_]*(?:SECRET|PASSWORD|PASSWD|TOKEN|API[_-]?KEY|ACCESS[_-]?KEY|CREDENTIAL)[A-Z0-9_]*)(\s*[:=]\s*)(...)`. Because `TOKEN` matches as a *substring*, `max_context_token_count=180_000` is rewritten to `max_context_token_count=<redacted:env_secret>`. Verified directly: `redact('max_context_token_count=180_000')` → redacted. Consequence: **the audit log cannot faithfully record this project's own context-management config**, and `has_secret()` returns true on any document that quotes those defaults — as mine did, four times. This is a fail-safe direction (over-redaction, never under), so it is a usability defect, not a security one, but it silently degrades the primary observability artifact exactly where a reader would look to debug context limits. Fix: anchor the key with `\b` on both sides **and** exclude a `_count`/`_limit` suffix, or require the key to be a whole config key rather than a substring match.

### 3.8 Structural

- `core.py` is **3,888 lines** — 19% of the package in one file, holding the loop, config resolution, slash-command dispatch, free-failover, and the TUI bridge. This is the single biggest obstacle to onboarding and to targeted testing.
- Five-place tool registration (§1.3) with a two-place validator.
- No dependency injection: `Ryu` reaches for `Path.cwd()`, `HOME`, and network at construction, which is why probing it required synthetic `HOME` dirs rather than a fixture.

---

## 4. Design Philosophy Critique

### Bet 1: "Code is the universal interface" — *correct, and the data supports it*

The agent's only levers are tools, and the harness's own operations (save, finish, test, lint) are *the same tools*. This collapses "build the feature" and "build the thing that builds the feature" into one surface. It is why 128 Ryu-authored commits exist at all, and it is why `finish` can gate self-modification without a bespoke mechanism.

The counter-evidence is `bash` at 76%: a universal interface that is *too* universal lets the agent bypass every specialist affordance. The design needs the universal lever (for escape) plus a *tax* on using it when a specialist exists. The repo has the telemetry to implement that tax and has not.

### Bet 2: "Harness-first, not model-first" — *defensible, still unproven*

The repo's implicit claim is that harness engineering, not model choice, determines agent quality. The differentiating features (contiguous eviction, effort pinning, tool ladder, telemetry) are all harness-side and all model-agnostic. That is a coherent position.

But the evidence is n=1. One instance, four runs, one model family. The v326 review already noted "the evidence keeps pointing the other way," and v345 has not moved it. **Harness-first is a bet you win by measuring across models, and the project has not paid for that measurement.**

### Bet 3: "Autonomy over steerability" — *built, now wired, still never exercised*

v345 fixed the wiring. The `drive_*` tools still show **zero calls**, the overnight $0 soak still has not run, and `permission_mode` still defaults to `yolo` while `sandbox_mode` defaults to `off`. So the system is configured for maximum autonomy with minimum containment, and the autonomy features are unexercised. That is the worst quadrant to be in: the risk is enabled, the reward is untested.

### Bet 4: "Solo operator, not org platform" — *defensible; own the cost*

No multi-tenant isolation, no RBAC, no audit trail suitable for compliance (`audit.log` is gitignored and locally rotated). For a solo operator this is proportionate. It also means `FileClaimRegistry` is the only concurrency control, and it is in-process only. Any team should read this as: single-user tool, not shared infrastructure.

### Comparison

| | Ryu | OpenHands | SWE-agent | LangGraph | Devin |
|---|---|---|---|---|---|
| Context eviction sophistication | **highest** (contiguous prefix) | high | moderate | N/A (bring your own) | unknown |
| Self-modification gate | **unique** (lint+import+evals) | none | none | N/A | none public |
| Tool-usage self-telemetry | **unique** | none public | none | none | none |
| Benchmark evidence | **n=1** | strong | strong | N/A | vendor-reported |
| Permission model | 3 modes, yolo default | gated default | gated | N/A | gated |
| Multi-agent | in-process only | container-isolated | no | yes (graph) | hosted |
| Onboarding | single `pip install -e .` | docker compose | docker | library | SaaS |

Ryu's honest position: it is **not** a competitor to OpenHands on capability evidence, and it is **ahead of all of them on the specific engineering problems of long-context, self-modifying agent harnesses.** Those are different claims, and the project's marketing should stop blending them.

---

## 5. Practical Utility Assessment

### 5.1 Onboarding

`pip install -e .` + `/setup` (interactive wizard, `setup_wizard.py` 232 LOC) + `/init` (project scan, `project_init.py` 625 LOC). The `/init` path generates tool-use guidance from the live tool set — a good idea, undermined by §3.4's outcome.

**Friction I hit as a reviewer:** `Ryu(headless=True)` does not exist (it is `allow_user_input=False`); `load_config` does not exist (it is `Config.load`); construction requires network-shaped config validation (it raises on a missing API key before you can inspect the resolved config). Each of these cost a round-trip. `[Opinion]` The library surface is not designed for programmatic use — there is no documented "construct without side effects" path. Anyone embedding Ryu will write the same synthetic-`HOME` harness I did.

**Time to first useful agent:** ~15 minutes for a working chat agent with one API key; ~1 hour to a useful *coding* agent (needs `/init`, a `test_command`, and a tool set choice). Reasonable.

### 5.2 Debuggability & observability

**Genuinely strong, and best-in-class for open harnesses:**
- `.ryu/audit.log` — every tool call, write-time-redacted, rotated;
- `.ryu/trace/` — append-only JSONL session traces (`trace.py`, no-throw, thread-safe);
- `ryu-toolstats` — windowed tool-usage analysis with bypass rows;
- `ryu-eval` — 7 scenario regression suite;
- `/stats`, `/cost`, `/credits`.

The weakness: `audit.log` mixes `origin: test`, `origin: live`, and `origin: null` (5,143 records) in one file. **59% of the log has no origin tag**, so any aggregate statistic is contaminated by fixtures and one-off scripts. That is why I reported live-only numbers separately — and any team should do the same or they will be measuring their test suite.

### 5.3 Extensibility

`plugins.py` (200 LOC) loads `ToolPlugin` definitions with handler wrapping and schema validation. Tool sets are data (`tool_set` + `tool_sets` overrides). Backends are 2 classes + 2 dialects + profiles-as-data. **This is the most extensible layer in the system**, and v330's collapse from 6 backends to 2/2/5 is the right kind of simplification: fewer axes, more data.

Caveat: a plugin tool must still be added to a `GROUPS` entry to be reachable from any prebuilt set, and nothing warns if you forget (§1.3).

### 5.4 Production readiness

**Not ready**, on four counts:
1. `permission_mode: "yolo"` + `sandbox_mode: "off"` defaults, with fail-open fallback on an unknown mode (§3.7);
2. `save` has no secret content gate (§3.3);
3. single-user, in-process concurrency only;
4. no benchmark evidence beyond n=1.

It *is* ready for supervised use by a single developer on a single repo, which is what it was built for. That distinction should be stated plainly rather than left to the operator to infer.

### 5.5 Maintenance burden of a self-modifying harness

**I could not verify the test suite's pass rate.** `pytest tests` exceeded a 600s timeout; `--collect-only` reports 1,168 tests in 0.6s. The v326 review claimed 1,028 passing in 94s, so v345's suite is either ~15% slower per test or contains new slow/network-touching tests. `[Unverified]` — resolving this is the single highest-value thing the next reviewer can do, because a self-modifying harness whose suite cannot be run to completion in one shot has lost its primary safety net.

**The structural maintenance risk:** each self-modification is validated by 7 evals covering bash roundtrip, bash error, multi-file read, task lifecycle, memory roundtrip, subagent dispatch, and unknown-tool grace. Nothing covers eviction under pressure, streaming, or failover *mid-tool-loop* — and mid-loop failover is precisely the path v338-343 just added (ROADMAP item 2 says the same). The gate is real but its coverage has not kept pace with the code it gates.

---

## 6. Priority Roadmap

| # | Fix | Severity |
|---|---|---|
| 1 | Add `cfg.explicit.add(k)` to the **user**-config loop; regression test that a user-config `backend`/`model` survives `Ryu()` construction | **Critical** — silent model substitution |
| 2 | Make `_run_eval_guard` fail *closed* when the suite is unavailable or errors (§3.1) | **High** — guardrail is a no-op where it matters |
| 3 | `has_secret` gate over the staged diff in `_git_save` (§3.3) | **High** |
| 4 | Sanitize tool names before dispatch; log the raw name that produced `no_such_tool` (§3.4) | **High** — 182 events, one leaked special token |
| 5 | Default `permission_mode` to `gated`; make an unknown mode **error**, not fall back to `yolo` | **High** |
| 6 | Rate-limit `bash` in favor of specialists when a set includes the specialist; measure the effect with `ryu-toolstats` (§3.4) | **Medium** — 76% is a design failure |
| 7 | Run the overnight $0 free-tier soak (ROADMAP 4); publish the log | **Medium** — the only claim that matters |
| 8 | Add evals for eviction-under-pressure, streaming, and mid-loop failover (ROADMAP 2) | **Medium** |
| 9 | Extend `_check_registry` to validate `GROUPS` membership; stop warning on intended `get_user_input` filtering | **Low** |
| 10 | Split `core.py` (3,888 LOC) — extract config resolution and slash dispatch | **Low**, high leverage |
| 11 | Tag audit records with origin for 100% of writes; make `live`-only the default for `ryu-toolstats` | **Low** |
| 11b | Stop `redact`'s `env_secret` pattern from matching `*_token_count=` keys (§3.7) | **Low** |
| 12 | Reconcile `180k + 16k + 8k = 204k` against the intended window | **Low** |

---

## Appendix A: Measurement Provenance

| Figure | Command / source |
|---|---|
| 393 commits, 128 Ryu, 350 `[N]` stamps | `git rev-list --count HEAD`; `git log --format='%an'`; `git log --format='%s' \| grep -cE '\[[0-9]+\]'` |
| 20,636 LOC `ryu_ai/` | `find ryu_ai -name '*.py' \| xargs wc -l` |
| 5,841 LOC `tui.py`; 14,501 LOC tests | `wc -l tui.py`; `find tests -name '*.py' \| xargs wc -l` |
| 1,168 tests | `pytest tests --collect-only` → "1168 tests collected in 0.60s" |
| Suite pass rate | **NOT MEASURED** — `pytest tests` exceeded 600s |
| 49 tools | `len(json.load(open('ryu_ai/tools.json')))` |
| Set sizes 6/8/17/28/34/36 | `toolsets.expand(T.BASE)` etc. |
| 8,700 audit records | `wc -l .ryu/audit.log{,.1}` → 536 + 8,164 |
| Tool histogram, 76% live bash | JSON-parse of all records; `origin == 'live'` subset = 538 |
| 11 zero-call tools | `{tools.json names} − {audit tool names}` |
| §3.2 override | Synthetic `HOME=/tmp/exper2/home` with `backend: anthropic`, `model: claude-opus-4-6`; `Ryu(allow_user_input=False)` → `venice/deepseek-v4-1-flash` |
| 7 evals | `grep -c '^def test_' tests/eval/test_loop_evals.py` |
| 17 redact patterns; `*_token_count` over-redaction | `len(ryu_ai.redact._PATTERNS)`; `redact('max_context_token_count=180_000')` → `<redacted:env_secret>` |
| n=1 SWE-bench | `bench/results/{smoke1..4}/instances.jsonl` = 1 each; `report.json` `submitted_instances: 1` |

## Appendix B: Review Limitations

1. **Suite pass rate unverified.** The most important gap. 1,168 tests were collected; the run timed out. A self-modifying harness's test suite is its primary safety net, and I did not confirm it is green.
2. **No live model calls.** Every behavioral inference is from source, harness self-report, or persisted logs. Model-specific pathologies (e.g. whether a given model can use `memory_get` at all) cannot be distinguished from harness design failures.
3. **Audit log is not a controlled experiment.** `origin: null` covers 59% of records; the operator's own sessions, the v326 review session, and fixtures are commingled. The 76% live-bash figure rests on 538 records — enough to be alarming, not enough to be a benchmark.
4. **`[Unverified]` items I did not chase:** determinism of `freebie.ranker` probes; whether `difflib` cutoff 0.5 has ever recovered an unknown tool to a destructive one; whether any tool is missing from `GROUPS`; which model window the 180k/16k/8k defaults were calibrated against.
5. **The v326 → v345 diff was sampled, not exhausted.** I verified the three headline items (freebie wiring, gitignore, `explicit` guard) and the claims in `docs/ROADMAP.md`. +762 LOC across 19 versions was not read line-by-line.
6. **Competitive comparison is from general knowledge**, not re-measured documentation. The OpenHands/SWE-agent/LangGraph column is directional, not audited this session.
7. **I am reading a repo that is being written by the agent under review.** The audit log grew while I measured it, and `CHANGELOG.md` is modified in the working tree. This review is a snapshot of a moving target — which is itself a finding (§3.6).
8. **Injected steering.** A `/free refresh` command arrived mid-session. I did not execute it (it would mutate the persisted free-model store and make network calls irrelevant to the review). Its *resolution* is nonetheless evidence that the freebie subsystem is reachable, which I verified statically instead.
