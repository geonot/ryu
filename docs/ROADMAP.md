# Roadmap — the durable record of open work

`.ryu/tasks/` is the DISPOSABLE copy: `/reset` wipes it, and it drifts. This file is the durable
record. Task IDs below are the current live ones; the "was" note gives the pre-v380 numbering.

Re-synced at v380 (2026-11-12) against the tree, not against the changelog. Six task files had
not been touched since 2026-08-14/18 — v304–v307 — and four carried items already shipped.

## Kept (worth building)

1. **`finish` post-install verification + rollback** — task `11-1` (was 11.2). After `pip install -e .`,
   import the *installed* package; on failure `git reset --hard` to the pre-upgrade tag that
   `_tag_pre_upgrade` already creates. Record the authoring model in the commit trailer.
   Verified at v380: the smoke currently runs BEFORE the install and against the source tree, so it
   cannot catch a broken install; on failure the commit stands and nothing rolls back. Makes
   self-modification safe.
2. **Eval guard coverage** — task `11-2` (was 11.3). There are only 7 loop evals. Add: eviction under
   pressure, streaming, and free-failover mid-tool-loop. NOTE: agent dispatch is already covered
   (`test_eval_subagent_dispatch`), so that item from the old draft is dropped.
3. **Effort auto-close** — task `11-3` (was 11.6). Efforts that are never closed keep files pinned
   forever; close them after N turns idle. `context.py` still has no staleness logic at v380.
4. **Worktree isolation** — task `7` (H5). The expensive half. `FileClaimRegistry` is still advisory;
   worktrees make it structural. Defers the last-write-wins hazard where the warning arrives after
   the write. Build when parallel agents are a real workflow, not speculatively.
5. **Live free-tier soak test** (was the DoD for task 12). An overnight drive with `free_auto_failover: true`
   and $0 spend, surviving a real 429 storm. The code paths are unit-tested; the actual run has never been done.

## Needs budget, not engineering

- **Paid model ranking, Part B** — task `41`. Part A shipped (v307, `ryu_ai/modelrank.py` + `/model rank`).
  Part B needs podman, SWE-bench and real spend; it has never been run on real instances. The ceiling
  effect on Part A (11/12 score cap=10.0) is exactly why Part B has to run.

## Dropped / deferred (with reasons)

- **Min-vs-max tool-set A/B + argument-level lazy loading** (22). RUN 2026-11-29, verdict: no significant
  difference, so lazy loading is closed won't-do and `min` is NOT made the default. nemotron-3.5-lightning:free,
  pytest-dev/pytest first 8 Verified instances, 15 turns, 5 generations per arm per instance (n=40/arm), composed
  from `--repeats 1` runs. Non-empty patch: max 14/40, min 12/40 by run log (p=0.81; other artifacts disagree, see
  memory). Resolved, graded only: max 4/24, min 1/16 (p=0.63); min's 5809 patch was never graded.
  Only discordant instances: 5631 (max 5/5 patch vs min 2/5) and 5809 (max 2/5 vs min 3/5). Bash share of
  tool calls: max 43.6%, min 49.4%. A 10pp effect needs ~350 generations/arm, ~10 days of free quota.
  Full matrix: memory `tool-surface-ab-result`.

- **SWE-bench trajs/** (19). RETIRED to this file. Only matters for a leaderboard submission, which
  `bench/LEADERBOARD.md` advises against — Verified is closed to non-academic submissions and the open
  split tests what Ryu is worst at. Reopen only if we take Path C (publish a report) or confirm Lite eligibility.
- **LSP integration** (9). UNBLOCKED at v380 — both recorded blockers (20, 21) are complete, so it was
  reading as blocked when it was merely open. Still low priority; build as ONE atomic structured-result
  tool justified against the 20-4 specialist rule, not four composable ones.
- **Global `MODEL_ALIASES` writes** (11.5). Now per-profile, and the registry is the intended writer.
  Test-isolation concern, not a production bug.

## Closed during triage

- 11.1 tiktoken is now a core dependency (v343), so accurate counting is the default and the char
  heuristic is the fallback. Re-verified v380 at `pyproject.toml:20`.
- 11.4 dead-flag guard (v340, `test_config_readers.py`, including a behavioural-reader test);
  `free_auto_failover` itself has been live on the send path since v338.
- 11.7 the venv in the repo root is documented and fenced in `.gitignore` (lines 2-3, 18-19).
- Task 12 is all shipped (v338–v343).
- Non-blocking dispatch (the cheap half of task 7) shipped v379–v380: `agent_create{task}`,
  `agent_dispatch{background:true}` + `agent_collect`.
