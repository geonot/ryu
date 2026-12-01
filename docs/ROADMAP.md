# Roadmap — the durable record of open work

`.ryu/tasks/` is the DISPOSABLE copy: `/reset` wipes it, and it drifts. This file is the durable
record. Every live task is cited as the word task followed by its id in backticks, so one grep over
that form finds them all; pre-v380 numbering appears only as "was 11.x".

Re-synced at v495 (2026-11-30) against the tree, not against the changelog. The v380 sync had gone
stale: three of its five "Kept" items had shipped and one had no task file.

Re-synced at v577 (2026-12-01): every id cited here had been reused by an unrelated live task, and four
had no task file. Live work now cites fresh ids; closed items keep their prose without an id.

## Deferred / not tracked

Dropped from `.ryu/tasks/` at v591 by operator decision: each needs budget, hardware, an overnight
run or more session data, not code. Kept here as ideas only.

- **Worktree isolation** (H5). The expensive half. `FileClaimRegistry` is still advisory;
   worktrees make it structural. Defers the last-write-wins hazard where the warning arrives after
   the write. Build when parallel agents are a real workflow, not speculatively. Re-verified v494: no
   worktree code in `ryu_ai/`.
- **Live free-tier soak test** (was the DoD of the old automation milestone, "was 12"). An
   overnight drive with `free_auto_failover: true` and $0 spend, surviving a real 429 storm. The code paths
   are unit- and eval-tested; the live run has never been done. Untracked prose until v495, no task file until v577.
- **Paid model ranking, Part B** (needs budget). Part A shipped (v307, `ryu_ai/modelrank.py` + `/model rank`).
  Part B needs podman, SWE-bench and real spend; it has never been run on real instances. The ceiling
  effect on Part A (11/12 score cap=10.0) is exactly why Part B has to run.
- **Effectiveness baseline refresh.** Regenerate `bench/effectiveness-baseline.json` once ≥10 joined
  sessions exist post-v576 (`ryu-effectiveness --days 7 --json --save-baseline bench/effectiveness-baseline.json`).

## Dropped / deferred (with reasons)

- **Min-vs-max tool-set A/B + argument-level lazy loading** — CLOSED, no task. RUN 2026-11-29, verdict: no significant
  difference, so lazy loading is closed won't-do and `min` is NOT made the default. nemotron-3.5-lightning:free,
  pytest-dev/pytest first 8 Verified instances, 15 turns, 5 generations per arm per instance (n=40/arm), composed
  from `--repeats 1` runs. Non-empty patch: max 14/40, min 12/40 by run log (p=0.81; other artifacts disagree, see
  memory). Resolved, graded only: max 4/24, min 1/16 (p=0.63); min's 5809 patch was never graded.
  Only discordant instances: 5631 (max 5/5 patch vs min 2/5) and 5809 (max 2/5 vs min 3/5). Bash share of
  tool calls: max 43.6%, min 49.4%. A 10pp effect needs ~350 generations/arm, ~10 days of free quota.
  Full matrix: memory `tool-surface-ab-result`.
  Unqueued observation (v577, 7-day `ryu-effectiveness`): bash is 55.9% bypass and 60.8% of rounds are
  single-tool-call. No concrete change with a measurable before/after has been named, so no task.

- **SWE-bench trajs/** — RETIRED to this file, no task. Only matters for a leaderboard submission, which
  `bench/LEADERBOARD.md` advises against — Verified is closed to non-academic submissions and the open
  split tests what Ryu is worst at. Reopen only if we take Path C (publish a report) or confirm Lite eligibility.
- **Global `MODEL_ALIASES` writes** (was 11.5, no live task). Now per-profile, and the registry is the intended writer.
  Test-isolation concern, not a production bug.

## Closed

- Permission grants split (v603): `PermissionManager.tool_grants` holds tool-name approvals and
  `session_grants` holds bash-family argv prefixes only, so approving the `git` tool never approves `bash git …`.
  `persist()` merges `tool_grants` into `allow_tools`; a pre-v603 `permissions.yml` keeps its meaning
  (`test_grant_namespaces.py::test_pre_v603_policy_file_keeps_its_meaning`). Bash `git -c`/`--config-env`/alias
  overrides always prompt.
- Scoped staging (v606): `task_complete`/`finish` stage only the paths the calling job owner's tools wrote
  (`ToolExecutor._scope_writes`, via `sandbox.write_paths_of`), plus `.ryu/tasks` and VERSION/CHANGELOG; the rest
  is reported as "Left unstaged". Edits made through `bash` are not recorded, so they fall out of the commit:
  task `104` (snapshot diff at scope open).
- Jail secret masks (v604): `_bwrap_command` overlays `sandbox.secret_mask_paths()` (tmpfs over
  `SECRET_READ_DENY_DIRS`, `/dev/null` over `SECRET_READ_DENY_FILES`), so a jailed shell sees what the file tools see.
- Git tool hardening (v602, v607): neutral `-c` config and a stripped env so repo config cannot name a program;
  `diff --no-index` and out-of-repo paths refused; every arg, `rev:path` path half, `--opt=value` and `-Xvalue`
  is checked against the secret denylist (`git show HEAD:.netrc` in a `$HOME` dotfiles repo). `archive` and
  `cat-file` are not in the tool's subcommand enum.

- **LSP integration** — KILLED at v496, no task (`docs/LSP-DECISION.md`). `find_references` competes in the
  search class (31.5% bypass), not read, and this codebase's cross-file links are string-keyed (tool
  dispatch, `tools.json`, `toolsets.py`) or duck-typed, so an LSP answer looks complete while missing them.
  Reopen only if the reference-miss rate (edit, then within 3 turns a test failure naming an unedited call
  site of that symbol) reaches 1 in 20 multi-file edits. A build would also need a structured result type:
  the DoD's `ToolResult` does not exist (a since-closed pre-v380 task shipped `ControlResult(str)`, loop signals only).
- H3 self-modification safety (old milestone 11, closed) is all shipped:
  - `finish` verifies the INSTALLED package and rolls back on failure, `12c1c9d` [444];
  - eval guard 7 -> 11 scenarios (eviction, streaming, free-failover), `bcda999` [445] + `91885ae` [446];
  - effort auto-close (`ContextManager.sweep_efforts`, `effort_idle_turns`), `69a6d2d` [454].
- Was 11.1: tiktoken is now a core dependency (v343), so accurate counting is the default and the char
  heuristic is the fallback. Re-verified v380 at `pyproject.toml:20`.
- Was 11.4: dead-flag guard (v340, `test_config_readers.py`, including a behavioural-reader test);
  `free_auto_failover` itself has been live on the send path since v338.
- Was 11.7: the venv in the repo root is documented and fenced in `.gitignore` (lines 2-3, 18-19).
- The old automation milestone (was 12, closed) is all shipped (v338–v343) except the live soak (deferred, not tracked).
- Non-blocking dispatch (the cheap half of worktree isolation) shipped v379–v380: `agent_create{task}`,
  `agent_dispatch{background:true}` + `agent_collect`.
