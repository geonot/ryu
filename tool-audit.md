# Tool Space Audit: Measured Usage, Schema Economics, and Adaptive Loading

**Version:** v283 · **Dataset:** `.ryu/audit.log`, 4,335 entries, 2026-04-23 → 2026-08-15 (114 days)
**Method:** Every tool call Ryu has ever made. `_audit_log` (`tools.py:332-346`) fires on **all** dispatch paths — success, logical error, exception, permission denial, sandbox denial, unknown-tool — so this is a complete census, not a sample.
**Token counts:** real `tiktoken` `cl100k_base`, not chars/4.

---

## Executive Summary

The question was: *does Ryu use a few tools, most tools, or just the top 6?* The measured answer:

**Ryu uses 6 tools for 84% of all work, 36 of 48 tools ever, and 12 tools never — but the usage distribution is not the interesting finding. Three other things are.**

1. **51.7% of all tool calls are `bash`** — and inside `bash`, the agent is *re-implementing tools it already has*. 94% of test runs go through `bash pytest` instead of the `test` tool; 80% of searches go through `bash grep` instead of `search_files`. The tool space isn't just diluted, it's **being bypassed**.
2. **Lazy loading does not pay for itself at current cache economics.** A 12-tool core saves ~5,297 tokens/turn, worth **$0.16 per 100 turns** when schemas sit in the cached prefix. One schema-miss round-trip costs **$0.025 + 6.4s p50 latency**. Breakeven is 6.3 misses/100 turns; the measured rate for a 12-tool core is **~2 misses per session** and 69% of sessions would take at least one. **The token saving is real; the dollar saving is roughly zero and the latency cost is negative.** This overturns H2's framing as written.
3. **The review's own token figure was wrong.** `tools.json` is **7,570 tiktoken tokens** of schema (9,107 for the raw file including whitespace; 6,487 minified) — not the 9,855 I published from chars/4. **A 23–34% overstatement.** Corrected below and in `review.md`.

**Two incidental findings of higher severity than anything above:**

- **`audit.log` stores secrets in plaintext, forever, with zero redaction.** It contains a live GitHub PAT (`github_pat_11BL…`, 4 occurrences) captured from a `bash` command. 4.8MB, unbounded growth, gitignored but world-readable on disk.
- **Prompt cache reports 0 reads across 792 real API calls.** The `cache_control` machinery is correctly implemented; the `claude-code` backend never reports `cache_read_input_tokens` back. So **the project's cache-hit metric has been structurally blind**, and the memory entry asserting "cache verified correct end-to-end" verified the *construction* of the request, not the *effect*. Same bug class as the `free_auto_failover` dead flag.

---

## 1. The Measured Distribution

### 1.1 Head-tail concentration

| Rank | Tool | Calls | Share | Cumulative |
|---|---|---:|---:|---:|
| 1 | `bash` | 2,216 | 51.1% | 51.1% |
| 2 | `str_replace_based_edit_tool` | 696 | 16.1% | 67.2% |
| 3 | `multi_file_read` | 211 | 4.9% | 72.0% |
| 4 | `multi_file_edit` | 180 | 4.2% | 76.2% |
| 5 | `search_files` | 155 | 3.6% | 79.8% |
| 6 | `clear_context` | 152 | 3.5% | 83.3% |
| 7 | `memory` | 121 | 2.8% | 86.1% |
| 8 | `task_create` | 105 | 2.4% | 88.5% |
| 9 | `task_complete` | 102 | 2.4% | 90.8% |
| 10 | `file_overview` | 59 | 1.4% | 92.2% |

```
top-1   →  51.8%
top-3   →  72.9%
top-6   →  84.2%
top-10  →  93.2%
top-20  →  98.6%
```

**22 tools cover 99% of calls. 48 ship on every turn. 26 tools (54%) exist for <1% of traffic.**

This is a textbook Zipf distribution, which is the expected shape and is *not by itself* an argument for pruning — see §4, where the tail's value is defended.

### 1.2 Breadth vs. volume — the metric that actually matters for loading

Call-share is the wrong statistic for a loading decision. A tool called once per session in *every* session is more load-bearing than a tool called 200 times in one session. Segmenting into 35 sessions (30-min idle gap, ≥5 calls):

| Tool | % of sessions | vs. call-share rank |
|---|---:|---|
| `bash` | 94% | 1 (=) |
| `str_replace_based_edit_tool` | 83% | 2 (=) |
| `multi_file_edit` | 71% | **4 → 3** |
| `file_overview` | 66% | **10 → 4** ⬆ |
| `multi_file_read` | 63% | 3 → 5 |
| `clear_context` | 60% | 6 (=) |
| `save` | 49% | **15 → 7** ⬆⬆ |
| `finish` | 40% | **13 → 10** ⬆ |
| `search_files` | 29% | **5 → 13** ⬇⬇ |

**`save` and `file_overview` are far more important than call-volume suggests** (low frequency, high ubiquity — used once or twice in half of all sessions). **`search_files` is the opposite**: high volume concentrated in a few sessions.

> **Design consequence:** any core set selected by call-volume would rank `search_files` 5th and `save` 15th. That is backwards. **Core-set membership must be selected by session-breadth, not call-count.**

**Distinct tools per session: median 8, mean 8.8, max 24, min 1.** A typical session touches **17% of the tool space**.

### 1.3 Never used (12 tools, 1,603 tokens = 21% of schema budget)

Critically, these split into three *different* causes, and only one is a real problem:

| Tool | Tokens | Why unused | Verdict |
|---|---:|---|---|
| `drive_start` | 226 | Autonomy feature; sessions were human-supervised | **Latent** — H1 makes it central |
| `drive_status` | 166 | ditto | **Latent** |
| `drive_close` | 109 | ditto | **Latent** |
| `update_metadata` | 223 | Superseded by `memory` (121 calls) | **Redundant** ⚠ |
| `diff_files` | 177 | Superseded by `bash git diff` | **Redundant** ⚠ |
| `tool_help` | 120 | Never needed — schemas already resident | **Circular** (see §5) |
| `agent_run_template` | 137 | `agent_create`+`dispatch` used instead | Overlap |
| `agent_templates` | 117 | ditto | Overlap |
| `agent_get` | 83 | Introspection rarely wanted | Genuine tail |
| `get_user_input` | 70 | Agent avoids asking | **Suspicious** (see §6) |
| `build` | 86 | **Python has no build step** | **Environmental — keep** |
| `run` | 89 | No long-running entrypoint here | **Environmental — keep** |

**`build`/`run` unused is a property of *this repo*, not of the tools.** On a Rust or npm project (`config.py:78-90` defines presets for both) they would be top-10. Pruning them from the audit's evidence would be overfitting to a single environment — this is the central trap of usage-driven tool design and it applies to every number in this document.

### 1.4 Tools called that don't exist

| Called | n | Cause |
|---|---:|---|
| `no_such_tool` | 34 | **Test fixture leakage** into the live store |
| `bash_exec_typo` | 13 | **Test fixture leakage** |
| `read` | 4 | **Genuine model error** — Claude Code's native tool name |
| `multi_file_read<\|channel\|>analysis` | 1 | **Harmony channel token leaked into the tool name** |

Two of these are the recorded `data_root` pitfall confirmed in production data: `tests/test_tui_process_message.py:197` and `tests/eval/test_loop_evals.py:186` wrote into the real `.ryu/audit.log`. **Any usage analytics feature must exclude test-origin writes or it will train on its own test suite.**

The `read` errors are the informative ones: the model reached for **Claude Code's** tool vocabulary. Ryu's `multi_file_read` is a non-standard name, and the model's prior fights it — a real cost of naming divergence.

---

## 2. The Finding That Matters Most: `bash` Is Eating the Tool Space

Classifying all 2,220 `bash` invocations by intent:

| Intent | n | % of bash |
|---|---:|---:|
| **SEARCH** (`grep`/`rg`) | 553 | 24.9% |
| trivial (`echo`, `pwd`, `which`) | 460 | 20.7% |
| **WRITE/mutate fs** (`>`, `mkdir`, `rm`, `mv`) | 350 | 15.8% |
| **TEST** (`pytest`) | 313 | 14.1% |
| `cd` | 292 | 13.2% |
| **READ file** (`cat`/`head`/`sed -n`) | 80 | 3.6% |
| `python`/`pip` | 77 | 3.5% |
| LIST fs (`ls`/`find`) | 35 | 1.6% |
| `git` | 25 | 1.1% |

Cross-referencing against the dedicated tool that already exists for each job:

| Job | via `bash` | via dedicated tool | **bash share** |
|---|---:|---:|---:|
| Run tests | 314 | `test` 19 | **94%** |
| Search code | 638 | `search_files` 155 | **80%** |
| List/inspect FS | 45 | `file_overview` 59 | 43% |
| Read file | 91 | `multi_file_read` 211 | 30% |
| Commit | 10 | `save` 29 | 26% |

**The agent overwhelmingly prefers `bash` even where a purpose-built, cheaper, structured tool exists.** `bash`'s schema is 88 tokens; `search_files` is 266. The agent is choosing the 88-token generalist over the 266-token specialist ~80% of the time.

### Why this happens — and why it is mostly rational

1. **Composability.** `grep -l x | head -20` is one call; `search_files` returns a fixed shape and can't pipe into the next step. The measured bigram `bash → bash` (1,604×, the single most common transition by 4×) is the agent *chaining shell steps* — something no structured tool offers.
2. **Priors.** The model has seen millions of `grep`/`pytest` invocations in training and comparatively nothing of `search_files`. **Bespoke tool names fight the model's prior; shell syntax rides it.**
3. **No round-trip penalty for expressiveness.** Shell lets it batch: `sed -n '1,50p' a.py; grep -n foo b.py` in one call.

### The strategic implication (this is the real thesis of the audit)

> **Adding tools does not add capability if `bash` already covers the job. It adds schema cost, decision surface, and dilution — and the agent routes around it anyway.**

The corollary cuts against the naive reading of §1: **the answer is not "prune the tail to save tokens."** It is:

- A specialist tool must be **strictly better than the shell equivalent** on some axis the model can perceive (fewer round-trips, structured output it can't get from text, safety it can't achieve in shell) — or it will not be used, no matter how many tokens its schema costs.
- `search_files` at 266 tokens with a 29% session-breadth and 80% bypass rate is **the clearest candidate for either deletion or redesign** in the entire tool space. It costs 3× `bash` and loses to it 4:1.
- `test`/`build`/`run` (269 tokens combined) are thin wrappers over configured shell commands with a 94% bypass rate. **[Position]** These should collapse into one `project_cmd(kind=build|test|run|lint)` tool, or be deleted in favor of teaching the config to the agent in the system prompt.

**Counter-argument, stated fairly:** `bash` bypass is not free. It defeats the permission model's granularity (everything is `exec`, the highest capability class), defeats sandbox path policy (which gates *file tools* by path — a `bash` write is only caught by bwrap, if present), and produces unstructured output that can't be evicted intelligently. There is a legitimate case for making specialists *win* rather than deleting them. **That case requires making them better, not merely available.**

---

## 3. Schema Economics — Why Lazy Loading Is Not Obviously Worth It

### 3.1 Corrected measurement

| Measure | Tokens |
|---|---:|
| Sum of 48 individual tool schemas (tiktoken) | **7,570** |
| Raw `tools.json` file incl. whitespace | 9,107 |
| Minified JSON | 6,487 |
| **What `review.md` claimed (chars/4)** | ~~9,855~~ |

**The published figure overstated by 23–34%.** The wire cost depends on serialization the backend chooses; **7,570** is the honest number for schema content. `review.md` §1.2 and H2 are corrected.

### 3.2 Static core-set simulation, replayed against all 35 real sessions

A "miss" = a distinct tool used in a session that isn't in the static core; each costs ≥1 extra round-trip to discover and load.

| Core N | Core tokens | Saved/turn | Sessions w/ ≥1 miss | Total misses |
|---:|---:|---:|---:|---:|
| 6 | 1,012 | 6,558 | 86% | 165 |
| 10 | 2,033 | 5,537 | 77% | 100 |
| **12** | **2,273** | **5,297** | **69%** | **72** |
| 15 | 2,894 | 4,676 | 46% | 46 |
| 20 | 3,923 | 3,647 | 37% | 29 |
| 24 | 4,361 | 3,209 | 26% | 18 |
| 30 | 5,017 | 2,553 | 17% | 7 |

H2's target (<3,000 tokens) lands at **core≈15**, which still leaves **46% of sessions taking at least one miss**.

### 3.3 The economics that kill the naive version

Schemas live in the **stable cached prefix** — that is the entire point of `_with_tools_cache_breakpoint` (`backends.py:1347-1354`). Cached tokens bill at $0.30/Mtok, not $3.00.

```
Full 48-tool block, cached, 100 turns   : $0.2271
12-tool core,       cached, 100 turns   : $0.0682
                          SAVING        : $0.1589   ← per 100 turns

One schema-miss round-trip (~60k cached ctx + ~400 out tok) : $0.0251
                          BREAKEVEN     : 6.3 misses / 100 turns
```

**Measured miss rate for a 12-tool core: ~2 per session.** For sessions of median 81 calls, that is ~2.5 misses/100 turns — *under* breakeven, so lazy loading wins on dollars, **but only by ~$0.09 per 100 turns.** That is noise.

**And the latency term is unambiguous and bad:** each miss adds a full API round-trip at **p50 6.4s / mean 10.7s** (measured, 792 calls). Two misses per session = **~13s of pure added wall-clock**, permanently, to save nine cents.

> **[Position] Lazy loading justified purely as a token/cost optimization is a bad trade at current prices.** The token count drops 70%, the dollar cost barely moves, and the operator waits longer. §6 argues it is still worth doing — for **completely different reasons**.

### 3.4 The caveat that could flip this — and the H1 interaction

Three conditions change the verdict:

1. **No prompt caching** → schemas bill at full input rate on every turn. Full block = $2.27/100 turns; 12-core = $0.68. **Saving becomes $1.59/100 turns — 10× better.** This is exactly the situation on **OpenRouter free models and local models**, which mostly do *not* support Anthropic-style `cache_control`. `backends.py:255` explicitly notes these providers don't honor cache markers.
2. **Weak models degrade with schema bloat.** A 7,570-token, 48-option decision surface is a *quality* problem for a 30B free model, not just a cost problem. **[Unverified — needs the A/B in §7.]**
3. **The measured 0% cache-hit rate** (§5) means Ryu may be paying *full* input price today, in which case §3.3's economics are already the pessimistic case and the real saving is 10× larger.

> **This is the strongest argument for H2, and it is an H1 argument, not a cost argument:** lazy schemas matter most precisely where prompt caching is unavailable and model capacity is smallest — the free/local tier that H1 targets. **H2 should be re-justified as a prerequisite for H1's models being usable at all**, and its success metric should be *task success rate on a 30B free model*, not tokens saved.

---

## 4. Design Options and Tradeoffs

Seven options, each with the case against stated.

### Option A — Do nothing (48 tools always resident)
- **For:** zero misses, zero latency, zero complexity; whole space always available; caching makes it cheap on paid backends.
- **Against:** 7,570-token floor grows unboundedly (+27% during the review cycle alone); 54% of it serves <1% of calls; dilutes decision surface for weak models.
- **Verdict:** correct *today for cached paid backends*, untenable for H1's free/local tier and for tool-space growth.

### Option B — Static core + progressive disclosure (H2 as written)
- **For:** simple, deterministic, cacheable (a static core is a *stable prefix* — critical, see below); 70% floor reduction.
- **Against:** 46–69% of sessions take a miss; +6.4s each; requires the model to know what it doesn't know (§5).
- **Verdict:** the safe default, but must be selected by **session-breadth** (§1.2) and needs §5's discovery fix to work.

### Option C — Usage-adaptive core (learned per project)
- **For:** fits the environment (Rust project promotes `build`; this repo wouldn't). The data already exists in `audit.log`.
- **Against — and this is disqualifying if done naively:** an adaptive core set is a **cache-prefix mutation**. Changing the tool block invalidates the entire cached prefix downstream. Ryu's single best architectural property is cache-aware contiguous eviction; a tool set that changes mid-session **actively fights it**. Also self-reinforcing: rarely-used tools get evicted → never discovered → never used.
- **Verdict:** viable **only if recomputed at session start and frozen for the session.** Never mid-session.

### Option D — Semantic/task-conditioned loading (retrieve tools by intent)
- **For:** highest ceiling; loads `agent_*` for orchestration tasks, `task_*` for planning.
- **Against:** needs an embedding step before turn 1 (latency + a model dep); misclassification is invisible and unrecoverable (the agent doesn't know the tool existed); non-deterministic → breaks the eval harness's replay guarantee.
- **Verdict:** **[Speculative]** Attractive, high-risk. Not before Option B is instrumented.

### Option E — Tiered schema detail (names always, full schema on demand)
- **For:** the model needs ~10 tokens to know a tool *exists*, ~250 to know how to *call* it. A 48-entry name+one-line index costs ~600 tokens and **eliminates the discovery problem entirely** (§5). Full schema fetched only when invoked.
- **Against:** still one round-trip to expand; risks malformed first calls if the model guesses arguments from the summary.
- **Verdict:** **strictly dominates Option B on the failure mode that matters.** This is the recommendation (§6).

### Option F — Merge/collapse redundant tools
- **For:** attacks dilution at the source rather than hiding it. Concrete merges below.
- **Against:** loses argument-level validation; a mega-tool with a `kind` discriminator has a worse schema-to-capability ratio than it looks.
- **Verdict:** do the obvious ones, don't over-rotate.

### Option G — Delete losers outright
- **For:** the only option that reduces *decision* surface, not just token surface.
- **Against:** overfits to one repo (§1.3 `build`/`run`); breaks the H1 latent set (`drive_*`).
- **Verdict:** apply only where a tool is both (a) bypassed in favor of a general tool and (b) offers no safety/structure benefit.

---

## 5. The Discovery Problem — Why Naive Lazy Loading Silently Fails

This is the deepest issue and it is barely acknowledged in H2 as written.

**If a tool's schema isn't loaded, the model doesn't know it exists. It doesn't emit a miss — it emits `bash`.**

A "miss" in §3.2's simulation assumes the agent *asks* for the missing tool. Real behavior, evidenced directly in this dataset:

- `tool_help` exists precisely for progressive disclosure. It has been called **zero times in 4,335 calls.** The one tool designed to solve the discovery problem is the single most-ignored tool in the space.
- When the model wanted a tool it didn't have (`read`, 4×), it did **not** search for the right name — it guessed a Claude Code name and got an error.
- With 80% of searches going through `bash grep` *while `search_files` is fully loaded and visible*, the base rate of falling back to shell is already high. **Hiding the schema makes fallback the certain outcome, not a possible one.**

> **The failure is silent and self-concealing.** The agent completes the task via `bash`, the trace shows no miss, no error is logged, and the metrics look perfect. Measured "miss rate" would *understate* the true cost, possibly by a lot. This is the same bug class as `free_auto_failover` and the cache-read blindness: **the instrumentation confirms the mechanism ran, not that the outcome was good.**

**Therefore: any lazy-loading scheme must keep a complete, cheap index of tool *existence* resident at all times (Option E).** Hiding *arguments* is safe. Hiding *existence* is not.

---

## 6. Recommendations

### R-T1. Fix the audit log before building analytics on it *(highest severity, unrelated to tooling)*
Redact secrets at write time in `_audit_log` (`tools.py:332`): pattern-match `github_pat_`, `sk-ant-`, `sk-or-`, `AKIA`, `Bearer`, `-----BEGIN.*KEY-----` in both `input` and `result_preview`. Add rotation (4.8MB, unbounded). Tag entries with session ID + `origin=test|live` so test fixtures stop polluting the corpus (§1.4). **A live GitHub PAT is on disk in plaintext right now.**

### R-T2. Make the tool index always-resident; make schemas lazy *(Option E)*
- Always resident: 48 × (name + ≤12-word purpose) ≈ **600 tokens**.
- Full schemas: ~12–15 by session-breadth (`bash`, `str_replace_based_edit_tool`, `multi_file_edit`, `multi_file_read`, `file_overview`, `search_files`, `clear_context`, `save`, `finish`, `memory`, `task_create`, `task_complete`, `test`, `sequence`, `effort`).
- Rest: expand on first reference, **auto-injected** — the model names a tool from the index and the harness supplies the schema and executes in the *same* turn where possible, rather than requiring an explicit `tool_help` call the agent has never once made.
- **Target: ~2,900 tokens resident (−62%) with existence-discovery preserved.**
- **Freeze the resident set for the session** to protect the cache prefix (§4-C).

### R-T3. Re-justify H2 against quality on weak models, not tokens
Success metric becomes **task completion rate on a 30B-class free model** with full vs. lazy schemas, plus cost on *uncached* backends where the saving is 10×. Tokens saved is a vanity metric at $0.30/Mtok cached. **Explicitly links H2 to H1.**

### R-T4. Fix the specialists that lose to `bash`, or delete them
- `search_files` (266 tok, 80% bypassed): add what shell can't do — ranked/semantic results, symbol-aware matching, structured hits with context — or **delete it and let `bash grep` win.** Status quo is the worst outcome: paying 266 tokens for a tool used 20% of the time.
- Collapse `build`/`run`/`test` (269 tok, 94% bypassed) → one `project_cmd(kind=...)`.
- Retire `update_metadata` (223 tok, 0 calls) into `memory`, and `diff_files` (177 tok, 0 calls) in favor of `bash git diff`.
- **Estimated: −600 tokens and −4 decision options, with zero capability loss.**

### R-T5. Instrument tool *selection*, not just tool execution
Current tracing answers "what ran." It cannot answer the questions that matter:
- **Bypass rate:** how often did the agent use `bash` for a job a specialist owns? (Computable *today* from `audit.log` — §2. Make it a first-class `/stats` metric.)
- **Miss-to-bash conversion:** after R-T2, how often does a non-resident tool get substituted by shell instead of requested? (**The silent failure of §5. This is the single most important number to start collecting.**)
- **Tool regret:** tools whose calls are immediately followed by a `bash` doing the same job = the specialist failed.

### R-T6. Fix the cache-visibility blind spot
`claude-code` backend reports no `cache_read_input_tokens`, so hit-rate has read 0% across 792 calls while `/stats` presents it as fact. Either surface the field or mark it explicitly unavailable. **Ryu cannot claim best-in-class cache-aware eviction while being unable to measure whether the cache is working.** Fold into H3's dead-flag audit.

---

## 7. Cutting-Edge Ideas

Ordered by (my judgment of) value × feasibility. Speculation flagged.

### I1. Shell-first tool design — invert the abstraction ⭐ *most promising*
The data says the agent wants a shell. **Stop competing with `bash`; augment it.** Let specialists be *invocable from within a pipeline* rather than as alternatives to it — e.g. expose `ryu-search`/`ryu-overview` as real binaries on `PATH` inside the sandbox, so the agent writes `ryu-search 'foo' | head -20`. This composes (the thing shell wins on, §2), rides the model's prior (no new tool-call syntax), costs **zero schema tokens**, and *still* returns structured output. **[Speculative but cheap to test]** — pilot with one tool, measure adoption vs. the current `search_files`.

### I2. Learned tool-loading policy from the agent's own corpus
4,335 labeled examples already exist. Train a trivial predictor — *given the first N calls of a session, which tools will be needed?* — to select the frozen session core (Option C, safely). Even a bigram model beats static frequency: `task_create → task_create` (71×) and `search_files → search_files` (76×) show strong self-affinity, so **one use of a tool predicts more uses of it.** Preload the neighborhood, not the global top-K. This is H7's "self-instrumentation" applied to the harness itself.

### I3. Schema compression by usage-weighted detail
Not all-or-nothing. Give `bash` (88 tok, 51% of calls) a rich schema; give tail tools a one-line signature. **Allocate schema tokens proportional to information gain, not uniformly.** Current allocation is inverted: `apply_patch` costs 241 tokens for 2 calls (120 tok/call) while `bash` costs 88 for 2,224 (0.04 tok/call).

### I4. Negative-space tracking — the tools that *should* exist
Mine `bash` commands for recurring patterns with no dedicated tool. From this corpus: 292 bare `cd` calls (statelessness workaround — **`bash` has no persistent cwd, so the agent re-establishes it constantly**) and 460 trivial `echo`/`pwd` calls (~21% of all bash, largely scaffolding). **A persistent shell session would eliminate a large share of 750+ calls.** That is a bigger win than any schema optimization in this document, and it was invisible until the tool space was audited by *intent* rather than by name.

### I5. Confusion-matrix eval for tool selection
Extend the eval harness (H3) with scenarios having a known-correct tool, and assert *choice*, not just execution. Guards against a self-modification degrading tool descriptions — currently **nothing** tests that the agent picks the right tool, only that tools work when called.

### I6. Speculative schema prefetch
On detecting an intent signature (e.g. `task_*` usage → planning mode), prefetch the co-occurring cluster in the background before it's needed. Hides the 6.4s miss latency. **[Speculative]** — only worth it if R-T2's measured miss rate proves material.

### I7. Cross-project tool telemetry (opt-in, local)
Aggregate `audit.log` across projects to distinguish *environmental* non-use (`build` on Python) from *universal* non-use (`update_metadata` everywhere). **Directly fixes §1.3's overfitting problem** — the largest methodological weakness in this audit. Strictly local; shipping telemetry is org-tool behavior and rejected under §6.1 of `review.md`.

---

## 8. Audit Limitations

1. **n=1 environment.** One repo (Python, self-hosting, single operator). `build`/`run` non-use is environmental. **Every distributional claim here is conditioned on this repo** and would shift on a Rust/npm/monorepo project. I7 is the fix.
2. **Single-operator, single-model bias.** Nearly all traffic is `claude-code`/`claude-sonnet-4-6`. Tool preference is **model-specific** — the `read` errors prove the model's prior leaks in. A GPT- or Llama-class model would likely produce a different distribution, which matters enormously for H1's free/local tier.
3. **Selection effect from tool availability.** Usage measures *what was reachable and salient*, not what was *wanted*. §5's argument applies reflexively to this dataset: `bash` dominance may partly reflect specialists being poorly described, not genuinely worse.
4. **Sessions are inferred**, not recorded — 30-min idle gaps. `audit.log` has no session ID (R-T1 fixes). Session-level statistics (§1.2, §3.2) carry unquantified error.
5. **Miss-cost model is arithmetic, not measured.** $0.025/miss assumes ~60k cached context and ~400 output tokens. No lazy-loading system was actually run. Breakeven is order-of-magnitude, not precise.
6. **The 0% cache-read finding is diagnosed but not root-caused.** I established the machinery is correct and the field is absent for `claude-code`; I did **not** confirm whether caching is genuinely occurring and unreported, or not occurring. **If the latter, §3.3's economics are wrong by ~10× and lazy loading is straightforwardly worth it.** This is the highest-value open question in the document.
7. **114 days of data, but heavily skewed to recent months** (`api_call` traces only exist from ~Aug). Early entries lack trace correlation.
8. **I did not measure quality impact of schema size at all.** The claim that 48 options degrade weak-model decisions is the central justification for R-T3 and is **[Unverified]**. It needs the A/B before H2 is scoped.
