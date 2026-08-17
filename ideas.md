# Ryu: Breakthrough Differentiation Ideas

**Objective function (inherited from review.md §6.2):** maximize useful autonomous work per dollar and per operator-hour, on hardware the operator controls, with no vendor able to revoke it.

**Selection filter for this document:** an idea qualifies only if (a) no incumbent harness does it, (b) Ryu's existing assets make it cheap to build, and (c) it *brings out more of the model* — i.e., it raises realized capability per token, not just convenience. Ideas that are merely "features competitors have" are excluded; that list already exists in review.md §6.

The deepest insight underlying everything below: **every other harness treats the model as a fixed constant and the harness as a fixed constant. Ryu is positioned to make both adaptive** — because it already instruments itself (4,335-call telemetry), already evals itself (`ryu-eval`), already modifies itself (`finish` gate), and already runs at $0 marginal cost (`freebie`). Nobody else has all four primitives in one place.

---

## Tier 1 — Exploit the $0 position (structurally unavailable to funded competitors)

### N1. Free variance harvesting — best-of-N at zero marginal cost

**The insight:** best-of-N sampling reliably improves output quality (well-established: pass@k ≫ pass@1), but every metered harness prices it out — N=5 quintuples the bill, so Claude Code, Cursor, and Devin all run N=1. **On Ryu's free-model waterfall, N=5 costs the same as N=1: $0.** The only cost is latency, and free models can be sampled *in parallel across providers*, so wall-clock cost is ~max not sum.

**Mechanism:**
- For designated "fork points" (a failing test to fix, a function to write, a patch to produce), dispatch the same worker prompt to N free models simultaneously (`FreebieClient` already has the ranked pool and parallel probe infrastructure in `ranker.py`).
- Select the winner by **objective verification first** (does the patch apply, do the tests pass — Ryu has `apply_patch --dry_run` and the `test` tool), judge-model ranking only as tiebreak. Never select by self-report (see mechanism-vs-effect pitfall).
- H5's worktree isolation is the natural substrate: each candidate lands in its own worktree; the winner merges.

**Why it's a moat:** a vendor whose revenue is metered tokens will never ship "burn 5× tokens per step." Ryu's economics *invert the incentive* — variance is free, so harvest it. This turns the free tier's main weakness (individual model quality) into a strength (ensemble quality). Five mediocre models with a real verifier beat one mediocre model, and plausibly approach one strong model on verifiable tasks.

**Dependencies:** H1 (waterfall wired), H5 (worktrees), verification-first selection. **[Speculative element: the quality gain on real tasks is unmeasured — make bench/ measure best-of-1 vs best-of-5 on free models as the first experiment. The bench harness from v285 exists precisely for this.]**

### N2. Difficulty-routed cascade — frontier model as escalation path, not default

**The insight:** most agent turns are easy (read a file, run tests, mechanical edits) and some are hard (root-cause a bug, design an API). Every harness routes *all* turns to one model. Route per-turn: free/local model by default, escalate to a paid frontier model only when the turn is hard or the cheap model demonstrably failed.

**Mechanism:**
- Escalation triggers that are **observable, not self-reported**: edit-tool failure loops (same `str_replace` miss twice), test-failure repetition (same assertion failing across N attempts), protocol violations (malformed tool calls), plan-step overrun. All of these are already visible in the loop; several are already counted in `/stats`.
- De-escalation after the hard step completes — the frontier model resolves the blockage, the cheap model resumes the mechanical follow-through.
- Router policy is *learned from Ryu's own telemetry*: H7's work-per-dollar tracking becomes the training signal. Which turn-features predicted escalation? The harness that logs everything can answer this; harnesses without telemetry cannot.

**Why it's a moat:** same incentive incompatibility as N1 — a metered vendor wants you on the expensive model for every turn. The pitch is concrete: *"frontier-model results at 10–20% of frontier-model spend."* **[Unverified ratio; measurable with bench/ A/B.]**

**The novel part** is not cascading (routers exist) — it's **cascading on ground-truth failure signals inside an agentic loop** rather than on a classifier's guess about prompt difficulty. Ryu's loop *knows* when the model is stuck because it watches the tools fail.

### N3. Dream mode — harvesting idle compute for compounding self-improvement

**The insight:** an operator's machine and free-tier quota sit idle ~16 h/day. Ryu uniquely combines (a) `drive_start` unattended autonomy, (b) $0 inference, (c) eval-gated self-modification (`finish`), and (d) a persistent memory/task store. Compose them: **a standing background queue of self-improvement work that runs while the operator sleeps and is safe because every change must pass the ruff+smoke+eval gate.**

**What runs in the queue (all derived from real usage, not make-work):**
1. **Failure mining:** scan the session log for turns where tools errored, edits looped, or the operator corrected the agent; distill each into (i) a candidate `ryu-eval` scenario and (ii) a candidate memory/pitfall entry. The eval corpus (currently 7 scenarios — review.md flags this as thin) grows itself from real failures. This directly attacks the mechanism-vs-effect bug class: real failures become effect assertions.
2. **Skill distillation (see N7):** compress successful multi-turn trajectories into single tools.
3. **Free-model re-ranking with real outcomes:** replace the synthetic 3-question probe battery with scores from actual overnight task completions (H7's stated goal, made continuous).
4. **Codebase digestion for the *operator's* projects:** pre-compute `file_overview` maps, dependency summaries, and memory entries for repos the operator works in, so daytime sessions start warm.

**Safety envelope:** sandbox `jail` mode + permissions `gated`-with-allowlist + the `finish` gate + git (everything revertible). Post an `advisory` so morning sessions understand overnight churn. **The rule: dream mode may propose commits only through `finish`; anything failing the gate becomes a task for the operator instead.**

**Why it's a moat:** hosted agents (Devin, Copilot Workspace) sell background compute — that's their *whole product*, metered. Ryu gives the same compounding loop on hardware you own at $0. Nobody can revoke it. This is the single most "surpass the incumbents" idea on this list because it converts time — the one resource the solo operator has more of than an org — into capability.

---

## Tier 2 — The harness that learns each model (nobody does this)

### N4. Per-model harness profiles — elastic scaffolding

**The insight:** every existing harness is model-agnostic: same system prompt, same tool surface, same verbosity for GPT-5 and a 30B free model. But H2's own data shows the decision surface that a frontier model shrugs off (48 schemas, 7.5k tokens) *degrades* a 30B model. Generalize H2 from a static optimization into a **per-model capability profile** that reshapes the harness:

- **Tool surface:** frontier model gets all 48 resident; 30B model gets the ~12-tool core + name index (H2's design), because it can't navigate 48 options.
- **Scaffolding strictness:** weak models get mandatory plan-before-act templates, forced post-edit verification steps, shorter leashes (lower `max_tool_calls` between check-ins); strong models get the loose loop they use well.
- **Prompt dialect:** per-model system-prompt variants — measured, not vibes: some models follow XML-ish structure, some follow numbered rules, some need examples. Store what works as `memory` entries keyed by model family, injected only when that model is active.
- **Result diets:** per-model tool-result truncation (a weak model drowns in a 400-line `bash` dump that a frontier model skims).

**Where profiles come from:** measured, three sources — (1) the ranker's probe results, (2) live session telemetry (bash-bypass rate, edit-failure rate, retry rate *per model*), (3) bench/ A/B runs. Profiles are YAML in `.ryu/model_profiles/`, versioned, and — this is the Ryu move — **improvable by dream mode (N3): the harness runs the experiments on itself and commits profile updates through the eval gate.**

**Why it matters:** "bringing out the best of the models" is literally this idea. The same 30B model inside a shaped harness completes tasks it fails in a generic one. The harness stops being a constant and becomes the *adaptation layer* between task and model. Cache constraint respected: profile selection happens at session start, keeping the prefix stable (the v226/H2 lesson).

### N5. Vital-signs monitor — detect model degradation live and intervene

**The insight:** sessions degrade — context bloat, drift, an overwhelmed model — and today the *operator* notices, usually late. Ryu already computes every needed signal; nobody aggregates them into a live health score with automatic interventions.

**Signals (all already observable in the loop):** tool-choice bypass rate (bash-instead-of-search — measured at 80% for one tool in tool-audit), edit-failure rate, retry/malformed-call rate, repeated-command loops, context utilization vs. eviction pressure, turns-since-last-verified-progress (tests passed, task completed, commit made).

**Interventions, escalating:** inject a course-correction nudge → force `compact`/`context_evict` → checkpoint + context rebuild from tasks/memory (a "clean-slate resume," which Ryu can do because state lives outside the conversation) → model escalation (N2) → pause the drive and page the operator.

**Why it's novel:** harnesses today have *no proprioception* — they cannot feel themselves failing. The Driver/Worker split in `drive_start` is already a primitive supervisor; this hardens it from "an LLM reads the transcript and vibes" into "a supervisor with quantitative vitals." The key discipline, per the mechanism-vs-effect pitfall: **every vital must be an outcome signal (tests passed) not an activity signal (tools called).**

---

## Tier 3 — Compounding knowledge loops

### N6. Injection-utility feedback — measure whether injected context earned its tokens

**The insight:** Ryu auto-injects memory, metadata, advisories, and tool schemas every turn, budgeted by *salience* — a prediction of usefulness. Nobody (Ryu included, and no competitor) measures **realized** usefulness: was the injected memory ever referenced? Did the model act consistently with the injected convention? Did the resident schema get called?

**Mechanism:** tag each injected block; post-hoc scan of the turn's output and tool calls for evidence of use (cheap heuristics first: key mention, convention adherence, tool invocation; a free-model judge for the fuzzy cases — again $0). Feed realized-utility back into salience scores. Chronic dead weight loses budget; consistently-used entries gain pinning pressure. Ship the operator-facing `/stats` view: *"tokens injected vs. tokens used, by source."*

**Why it matters:** this closes the last open loop in Ryu's best subsystem. Context engineering today is feed-forward everywhere; this makes it feedback. It's also the honest-instrumentation philosophy (N8) applied to the context manager itself. Direct payoff on free/local models where every wasted resident token costs 10× (uncached) and dilutes a weak model's attention.

### N7. Trajectory → skill distillation — the agent compresses its own successes into tools

**The insight:** when the agent solves a gnarly task in 30 turns, that trajectory is currently *discarded* (at best a memory entry survives). Voyager showed skill libraries work in toy worlds; no production coding harness has the loop because it requires exactly what Ryu uniquely has: **a plugin API the agent can write to (`plugins.py`), an eval gate that makes self-extension safe (`finish`), and telemetry to know which skills pay rent.**

**Mechanism:** after a successful multi-turn sequence (detected via task completion + tests passing), a dream-mode (N3) job asks: "is this generalizable?" If yes → write a plugin tool encapsulating the procedure (a parameterized script, not a transcript), plus a test, plus a `ryu-eval` scenario → pass the gate → registered. Next occurrence is 1 tool call instead of 30 turns. Telemetry retires skills that stop being used (the tool-audit machinery already counts per-tool usage).

**Guard rails:** skills are code-reviewed by a different model family before registration (decorrelated errors, free via N1's pool); the H2 name-index keeps the growing library from re-inflating the token floor — skills live behind lazy schemas by construction.

**Why it's a moat:** this is capability that *compounds per-operator, per-codebase* and is stored locally. A hosted harness can't accumulate your private skills without becoming a data-custody problem; Ryu's skills are files in your repo. It is also the purest expression of the self-hosting thesis: the harness that built itself now builds its own tool library from its own work.

### N8. Effect-assertion contract — "the harness that doesn't lie to itself" as a product feature

**The insight:** Ryu's most valuable *negative* discovery is the recurring bug class where instrumentation confirms mechanism, not effect (dead `free_auto_failover` flag; "verified" caching with 0 actual cache hits; predicted silent bash-fallback). Every agent harness in existence has this disease; none names it. Turn the cure into architecture:

- **Tool-level:** H6's `ToolResult` grows an optional `effect` field — a machine-checkable postcondition (file hash changed, test count went N→M, exit code, rows written). The loop can then distinguish "tool ran" from "tool worked," and vitals (N5), best-of-N selection (N1), and cascade escalation (N2) all key off *effects*, making the whole stack immune to self-report.
- **Config-level:** a `ryu-eval` meta-check that fails CI when a config flag has no reader outside config/tests (the dead-flag detector from task 11, promoted to a permanent gate).
- **Session-level:** dream mode's failure mining (N3) preferentially converts mechanism-effect gaps into eval scenarios.

**Why it matters:** this is the trust substrate every other idea stands on. Best-of-N with self-reported success selects confident failures; cascades on self-reported difficulty never escalate; skills distilled from "successes" that didn't happen poison the library. Grounding the entire harness in verified effects is what makes aggressive autonomy *safe to compound* — and it's a differentiator you can demonstrate: "our /stats can't show a 0%-hit cache as 'verified.' Can yours?"

---

## What NOT to build (re-affirmed, extended)

Per review.md §6.1: no MCP server, no RBAC/OTel/SSO, no hosted control plane. Additions in the same spirit:

- **No generic "multi-agent debate."** Debate without a verifier is correlated hallucination with extra steps. N1's best-of-N is strictly better because selection is by objective verification.
- **No learned router before telemetry exists.** N2 ships with hand-written observable triggers first; learn the policy only once H7's data flows. A router trained on nothing is a vibe with extra latency.
- **No skill library without retirement.** N7 without usage-based pruning becomes a junk drawer that re-inflates the token floor H2 fought to shrink.

## Sequencing against the existing roadmap

```
H1 (waterfall)  ──►  N1 best-of-N        (needs the pool wired)
H5 (worktrees)  ──►  N1 candidate isolation
H6 (ToolResult) ──►  N8 effect field      (natural home)
H7 (telemetry)  ──►  N2 router, N4 profiles, N6 utility loop, N7 retirement
drives + finish ──►  N3 dream mode        (buildable now; highest compounding)
```

**If forced to pick two:** **N3 (dream mode)** and **N4 (per-model profiles)**. N3 because it converts idle time into compounding capability using only existing primitives — it's mostly composition, not construction. N4 because it is the literal answer to "bring out the best of the models," and its experiments are exactly what N3's overnight cycles should run.

---

*Provenance: authored v286-era, grounded in review.md (v275–v283 revisions), tool-audit.md, bench/ (v285), and project memory. Quality-gain claims for N1/N2 are explicitly unmeasured — bench/ exists to measure them; run those A/Bs before investing past a prototype.*

---

# Tier 0 — Ideas mined from v305 telemetry (added 2026-08-17)

Everything above this line was authored v286-era from architecture. **This tier is
different: each idea below was derived from a measurement of Ryu's own 5,412-call
audit log, and each carries the number that motivated it plus a kill criterion.**
Where a number is a 60-day window it says so; per
`audit_log_is_longitudinal_not_snapshot`, no aggregate here is quoted lifetime.

## N9. Content-addressed read deduplication — the single largest measured waste

**THE MEASUREMENT (60d window):** read-tools returned **2,585,356 bytes**, of which
**2,434,156 (94%) were re-reads of a file already read in the same corpus** —
approximately **695,000 re-sent tokens**. `tui.py` alone was read 278 times.

**MECHANISM.** Keep a content hash per (path, conversation). On a read:
- unchanged since the last read *that is still resident in context* → return
  `"unchanged since turn N"` plus the line range, not the bytes;
- changed → return a **unified diff against the resident version**;
- prior read evicted → return full text (correctness beats savings).

The eviction check is what makes this safe, and **Ryu is the only harness that can
do it**, because `ContextManager` already indexes turns and knows exactly what is
still resident. Everyone else would be guessing.

**WHY IT RAISES CAPABILITY, not just efficiency.** Two effects, the second larger:
1. ~695k tokens/60d returned to the reasoning budget.
2. It **removes version ambiguity**. Today the model sees the same file five times
   at five ages and must infer which is current — a documented cause of stale-edit
   errors. A diff makes "what changed" explicit instead of inferred.

**COST.** Small: a hash map plus a diff, both already in-repo (`difflib`, and the
turn index). No new dependency.

**RISK.** A stub the model cannot resolve is worse than the bytes. Mitigation: stub
only while the original read is provably resident, and always include the line range.

**KILL CRITERION.** If, in an A/B, stubbing raises tool-error rate or re-read count
(model asking again because the stub was insufficient), revert to diff-only.

## N10. Speculative prefetch of read-only tools — agent branch prediction

**THE MEASUREMENT (60d):** next-tool top-1 predictability is **68.4%** over 3,980
transitions. Some successors are near-deterministic: `clear_context → bash` **97%**
(119/123), `multi_file_edit → bash` 67%, `bash → bash` 75%.

**MECHANISM.** While the model is generating the next message, speculatively execute
the predicted successor **iff its capability is `read`** — the permission taxonomy
already classifies all 47 tools, so "side-effect-free" is a lookup, not a judgment
call. Cache the result; serve it instantly on a hit, discard on a miss.

**WHY IT IS SAFE HERE AND NOWHERE ELSE.** Speculative execution in an agent is
reckless unless you can prove the speculated call cannot mutate state. Ryu's
capability model (`read|state|write|exec|spawn`) is exactly that proof, and it is
already enforced at a single choke point.

**PAYOFF.** Latency, not tokens — it attacks the tool-call latency cascade that
dominates wall-clock in long autonomous runs.

**KILL CRITERION.** If wasted speculative work exceeds latency saved (measurable
directly: hit rate × mean read latency vs. total speculative cost), kill it. Do not
speculate below ~60% predicted-successor confidence.

## N11. Coercing, self-correcting tool errors

**THE MEASUREMENT (60d):** 136 tool errors. Top shapes: unknown tool ×70 (mostly
eval fixtures), **command timeout ×22**, typo'd tool name ×13, **argument type
error ×6**. 10% of errors are followed by a >70%-similar retry of the same tool —
a full round trip spent re-sending an almost identical call.

**A first-party data point:** while writing this session's telemetry, *I* called
`memory` with `tags` as a comma-string instead of an array and burned a turn on the
bounce. The schema even documents that a string is "also accepted" — so the harness
rejected input its own documentation permits.

**MECHANISM.** For unambiguous cases, **coerce and tell**, do not bounce:
scalar→single-element array where the schema wants an array, string→int where it
parses, near-miss tool names resolved via the existing did-you-mean when there is
exactly one candidate above threshold. Return the result *plus* a one-line note that
the input was normalised, so the model learns the correct form without losing a turn.

**RISK.** Silent coercion hides genuine model confusion. Mitigation: never coerce
ambiguously; always state the coercion in the result; count coercions in `/stats` so
a rising rate indicts the schema rather than being absorbed invisibly.

**KILL CRITERION.** If coercion rate rises over time, the schema is wrong — fix the
schema instead. (This is the anti-pattern guard: coercion must not become a crutch
that masks a bad tool contract.)

## N12. Mine tool candidates from chain shapes, gate them with the task-20 rule

**THE MEASUREMENT (60d):** 1,133 distinct bash chain shapes; chains recurring ≥3×
account for **35% of all chained bash calls**. Top shapes: `cd|sed` ×156,
`cd|python|tail` ×67, `cd|timeout|tail` ×57, `cd|grep|head` ×24.

**MECHANISM.** `ryu-toolstats --propose`: cluster recurring chain shapes, and for
each emit a candidate tool spec — but **admit it only under the rule task 20
established**: *atomic, and strictly more than the shell equivalent on an axis the
model can perceive.* This closes a loop no other harness has: telemetry → tool
synthesis → telemetry, with an explicit admission test.

**WHY THE GATE MATTERS.** `lint` (v301) was admitted on exactly this evidence and
earns its slot by summarising. `diff_files` was deleted (v303) because its recurring
shape was `git diff`, which it structurally could not serve. The rule already has
one confirmed accept and one confirmed reject — it discriminates.

**KILL CRITERION.** Any proposed tool whose post-ship bypass rate exceeds ~50% after
30 days is deleted, no exceptions. Tools must survive on measured use, not intent.

## N13. Effect assertions for state-changing tools (strengthening N8)

**THE MEASUREMENT:** the `instrumentation_confirms_mechanism_not_effect` class now
has **five** recorded instances — three prior, plus the two classifier bugs found at
v300 while building the tool-selection instrument. The v300 pair is the sharpest
evidence yet, because *the aggregate looked entirely plausible with both bugs live*;
only the mandated hand-validation of 20 sampled pairs exposed them.

**MECHANISM.** `ControlResult` (v297) gave tool results a typed substrate. Extend it
with an optional `effect` field: a state-changing tool asserts *what should now be
true*, and the harness verifies it before the result reaches the model — `save`
asserts HEAD moved, `lint --fix` asserts the finding count fell, `memory set`
asserts a subsequent get returns the value.

**WHY NOW.** Before v297 this was unbuildable without re-parsing strings. The typed
substrate makes it a field, not a protocol.

**KILL CRITERION.** If effect assertions never fire in 30 days of real use, they are
ceremony — delete them. (Note the reflexivity: this idea must be held to its own
standard, or it becomes another mechanism that confirms itself.)

---

**If forced to pick one from this tier: N9.** It is the largest measured waste in the
system (94% of read bytes), it uses only primitives that already exist, and it is the
rare change that buys *both* token budget and correctness. N10 and N11 are cheap
latency/turn wins. N12 is the compounding one but should wait until the origin-tagged
corpus is thick enough to trust rates rather than zero-counts.

*Provenance: v305. All figures measured from `.ryu/audit.log` over a stated 60-day
window via `ryu_ai/toolstats.py`. Quality-gain claims are UNMEASURED hypotheses —
`bench/harness_ab.py` exists to test them; run the A/B before building past a
prototype.*
