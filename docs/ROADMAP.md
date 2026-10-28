# Roadmap — carried forward from the pre-reset task list (v343)

`/reset` wipes `.ryu/tasks/`; this file is the durable record of what was kept and what was dropped.

## Kept (worth building)

1. **`finish` post-install verification + rollback** (was 11.2). After `pip install -e .`, import the
   *installed* package; on failure `git reset --hard` to the pre-upgrade tag that `_tag_pre_upgrade`
   already creates. Record the authoring model in the commit trailer. This makes self-modification safe.
2. **Eval guard coverage** (was 11.3). There are only 7 loop evals. Add: eviction under pressure, agent
   dispatch, streaming, and free-failover mid-tool-loop.
3. **Effort auto-close** (was 11.6). Efforts that are never closed keep files pinned forever; close them after N turns idle.
4. **Live free-tier soak test** (was the DoD for task 12). An overnight drive with `free_auto_failover: true` and $0
   spend, surviving a real 429 storm. The code paths are unit-tested; the actual run has never been done.
5. **Non-blocking dispatch** (the cheap half of task 7). `agent_dispatch` waits for the slowest agent, so it
   should stream results as each agent finishes. Worktree isolation is the expensive half; build it only if parallel
   agents become a real workflow.

## Dropped / deferred (with reasons)

- **Min-vs-max tool-set A/B** (22). Needs live model budget, and v341's generated tool guidance changed the
  baseline anyway. Rerun only after measuring bypass rates post-v341 with `ryu-toolstats`.
- **Paid model ranking, Part B** (23). Part A shipped (`/models rank`). Part B needs podman, SWE-bench and real spend; deferred.
- **LSP integration** (9). Low priority; it was blocked on the ToolResult/specialist-policy work.
- **SWE-bench trajs/** (19). Only matters for a leaderboard submission, which `bench/LEADERBOARD.md` advises against.
- **Global `MODEL_ALIASES` writes** (11.5). Now per-profile, and the registry is the intended writer. This is a test-isolation
  concern, not a production bug.

## Closed during triage

- 11.1 tiktoken is now a core dependency (v343). 11.4 dead-flag guard (v340, `test_config_readers.py`).
  11.7 the venv in the repo root is documented in `.gitignore`. 12 is all shipped (see v338–v343).
