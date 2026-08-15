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
