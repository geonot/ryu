# Benchmarking Ryu

**Status as of v285: the full pipeline is built and verified end-to-end.** One
SWE-bench Verified instance has been generated *and officially graded* on this
machine. The result was `resolved: False` — see §4, which is the most useful
finding in this document.

```
bench/
  swebench_run.py    generate predictions (runs the agent, extracts patches)
  harness_ab.py      A/B harness configs against a pinned model
  model_bench.py     A/B MODELS against a pinned harness (the inverse)
  setup_podman.sh    container runtime for grading, without Docker
```

---

## 1. Quickstart

```bash
pip install datasets swebench

# 1. Generate predictions (no container needed)
python bench/swebench_run.py --limit 5 --repo pytest-dev/pytest --run-id r1

# 2. Provision a runtime for grading (one-time)
bash bench/setup_podman.sh
export DOCKER_HOST="unix://$XDG_RUNTIME_DIR/podman/podman.sock"

# 3. Grade with the OFFICIAL harness
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Verified \
    --predictions_path bench/results/r1/predictions.jsonl \
    --run_id r1 --max_workers 4 --cache_level env
```

---

## 2. Why generation and evaluation are separate

They have disjoint dependencies and disjoint failure modes. Generation needs a
model and an API key; evaluation needs containers and ~15–60GB of disk.
Conflating them means a container problem looks like an agent problem. Keeping
them separate also means **predictions are gradeable by anyone else**, including
against the official leaderboard harness, with no trust in our code.

`swebench_run.py` deliberately does not compute a score. It reports
**patch rate** (did the agent produce a diff), which is *not* resolve rate.
§4 shows exactly why conflating those two would have produced a fabricated result.

---

## 3. Container runtime: Podman, not Docker

This machine has no Docker and no dockerd. It does not need one.

SWE-bench's harness talks to the daemon through `docker-py`, and
`docker.from_env()` honours `$DOCKER_HOST` (verified by reading
`docker/client.py`). Podman exposes a Docker-compatible API socket. So the
**official, unmodified harness runs against rootless Podman**:

```bash
systemctl --user enable --now podman.socket
export DOCKER_HOST="unix://$XDG_RUNTIME_DIR/podman/podman.sock"
```

**Partially verified on this machine** (Arch, kernel `unprivileged_userns_clone=1`,
`max_user_namespaces=63343`, 8 cores, 15GB RAM, 164GB free):

- `docker.from_env()` → server version 6.1.0 ✅
- `containers.run(alpine, "echo ...")` → executes ✅
- `swebench.harness.run_evaluation` → completed a real instance in 55s ✅
  **with the eval image already local**
- `swebench.harness.run_evaluation` → **HANGS at 0/N when it must PULL** ❌

### The pull path is broken against Podman (found v311)

The v285 verification above exercised the *cached-image* path only, so the
pull path went untested and was wrongly recorded as "verified end-to-end".

Symptom: the harness prints `Running N instances...`, then sits at `✓=0, ✖=0`
forever. Per-instance `run_instance.log` files are created but stay 0 bytes.
No error is ever printed.

Isolated to `docker-py`, not to Podman, the socket, the network, or disk:

| check | result |
|---|---|
| `podman.socket` active, `$DOCKER_HOST` set | fine |
| `docker-py` `ping()` | `True` in 0.6s, server 6.1.0 |
| CLI `podman pull docker.io/swebench/sweb.eval.*` | **works** |
| `docker-py` `client.images.pull(<same image>)` | **hangs** |
| container storage / `rx_bytes` during hang | flat — nothing is happening |

**Workaround — pre-pull with the CLI, then grade.** With images local,
`docker-py` takes `images.get()` and never reaches the broken pull path:

```bash
# pytest-dev__pytest-10051  →  sweb.eval.x86_64.pytest-dev_1776_pytest-10051
#                    note:  __  becomes  _1776_
for i in 10051 10081 10356 5262; do
  podman pull docker.io/swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-$i:latest
done
```

Each image is ~1–2GB and the pull is slow; budget wall-clock accordingly.
`--modal true` (cloud grading) avoids local containers entirely, for money.

Gotcha encountered: installing `podman` alone produced
`libsubid.so.6: cannot open shared object file` (Arch partial upgrade).
Fixed with `sudo pacman -S shadow`. `setup_podman.sh` does not paper over this —
if it recurs, sync `shadow`.

**Disk:** the harness *pulls prebuilt* `swebench/sweb.eval.*` images rather than
building them, and removes them after each instance by default. Peak usage was
trivial. Use `--cache_level env` to retain environment layers across instances
of the same repo — that is the difference between ~1 minute and ~15 minutes per
instance on repeat runs. Pin `--repo` while iterating to touch one image.

**Modal alternative:** `run_evaluation --modal true` runs grading in the cloud
with no local containers at all. Useful if the local runtime path breaks; costs
money.

---

## 4a. First RESOLVED instance — and an unintended model A/B

After `-x` was given a step cap, an exit-code contract, and `claude-opus-5` as
the non-interactive default (v286), the same instance was re-run:

| | sonnet-4-6 (v285) | **opus-5 (v286)** |
|---|---|---|
| Tool calls | 3 | **12** |
| Ran the tests itself | ❌ no | ✅ yes (`bash pytest`) |
| Wall | 12s | 114s |
| Patch | mutated `reset()` | **added `clear()`, repointed caller** |
| **Graded** | ❌ `resolved: False`, broke a passing test | ✅ **`resolved: True`** |
| | | `FAIL_TO_PASS 1/1`, `PASS_TO_PASS 15/15` |

**This is a real, officially-graded SWE-bench Verified pass**, and the patch
matches the gold patch's approach (add a `clear()` method rather than change
`reset()`'s semantics).

Two things worth separating, because it is tempting to over-claim:

1. **The model changed AND the harness changed.** n=1, two variables. This is
   suggestive, not a measurement. It is exactly the confound `harness_ab.py`
   exists to remove — pin the model, vary one harness knob.
2. **The §4 hypothesis survived contact.** The sonnet run failed *after
   stopping in 3 calls without running the tests*; the opus run passed *after
   running them*. Whether that is model capability or verification behaviour
   is now a directly testable arm rather than speculation.

---

## 4. First graded result (v285) — why patch rate is a vanity metric

A single instance, `pytest-dev__pytest-10051`, fully generated and graded:

| Stage | Outcome |
|---|---|
| Agent run | 12s wall, 4 API calls, 3 tool calls |
| Patch produced | ✅ 1 file, 13 lines |
| Looks plausible? | ✅ yes |
| **Officially graded** | **❌ `resolved: False`** |

Ryu changed `LogCaptureHandler.reset()` to use `self.records.clear()`.
The gold patch instead **adds a new `clear()` method** and repoints the caller.
Grading detail:

```
FAIL_TO_PASS : success=0 failure=1   ← did not fix the target bug
PASS_TO_PASS : success=14 failure=1  ← BROKE a previously-passing test
```

**Three lessons, all of which would have been invisible without real grading:**

1. **Patch rate is a vanity metric.** This run was 100% patch rate and 0% resolve
   rate. Any harness reporting "the agent produced a diff" as success is
   reporting noise. `swebench_run.py` labels the field accordingly.
2. **The agent produced a regression, not just a miss.** It broke a passing test.
   That is worse than doing nothing and is only detectable via `PASS_TO_PASS`.
3. **The agent stopped early and confidently.** 3 tool calls, no test run before
   declaring done. `bash pytest` was available. **[Hypothesis]** the prompt says
   "when confident, stop" without requiring verification — a cheap experiment is
   an arm that mandates running the relevant tests before finishing. This is
   exactly what `harness_ab.py` exists to measure.

---

## 5. Harness A/B — the measurement that actually justifies this project

SWE-bench scores `model + harness` jointly and cannot say which half earned the
number. For a harness project that is the only question worth asking, so
`harness_ab.py` replays an identical instance set across harness configurations
with **the model pinned**, and reports paired deltas.

```bash
python bench/harness_ab.py \
    --arm baseline \
    --arm plan=--plan \
    --arm jail=--sandbox,jail \
    --limit 10 --repo pytest-dev/pytest --repeats 3
```

Verified working (smoke run, 2 instances × 2 arms):

```
arm             patch%   wall_s    api  tools   outTok  timeout
baseline          100%    23.45      6      5      957        0
plan                0%     22.4      6      5     1044        0
```

`--plan` correctly produced 0% — a read-only arm *must* produce no patches, so
this doubles as a self-test of the runner.

**`--repeats` is not optional for real conclusions.** It measures the
non-determinism floor. Any harness delta smaller than run-to-run variance on the
same arm is not a result, and the runner prints the flaky cells so that floor is
explicit rather than assumed.

**Roadmap arms this unblocks:**

| Roadmap item | Arm | Question it answers |
|---|---|---|
| H2 (lazy schemas) | full vs. index-only schemas | Does cutting the tool surface hurt task success? **The decisive H2 experiment.** |
| H1 ($0 agent) | free/local vs. paid model | Work-per-dollar at zero marginal cost |
| H7 (eviction A/B) | cache-aware vs. naive eviction | Does the best subsystem actually pay off |
| task 15 (tool cleanup) | with/without `search_files` | Does deleting a bypassed specialist cost anything |

---

## 5a. Model bench — which model to actually drive Ryu with

`harness_ab.py` pins the model and varies harness flags. `model_bench.py` is
the exact inverse: it pins the harness and varies `-m <model>`, so a delta is
attributable to the **model**.

```bash
python bench/model_bench.py \
  --model deepseek/deepseek-v4-flash \
  --model qwen/qwen3.8-27b \
  --repo django/django --limit 5 --repeats 2
```

This exists because the cheap probe battery in `ryu_ai/modelrank.py`
(`/model rank`) has a **ceiling**: 11 of 12 models scored 10.0/10 on it. That
battery separates BROKEN from WORKING, not GOOD from GREAT. No claim that
model A beats model B for agentic work can be sourced from it — only from
real task completion, which is what this runner measures.

Two deliberate choices:

1. **The headline is cost per solved instance, not score.** A model solving
   40% at $0.02 beats one solving 45% at $1.50 for agent economics, and only
   a denominator of *solved* expresses that.
2. **Measurement is tri-state.** A run lost to a 429, a 5xx, or a timeout is
   `UNMEASURED`, not a failure — it is excluded from the rate denominator and
   reported in its own column. Recording infrastructure failure as model
   incapability is how a ranking lies. A model whose every run 429s prints
   `NO GRADEABLE RUNS`, never a damning `0%`.

Grading is **not** done here. It emits per-model SWE-bench predictions files
for the same official harness §2 describes; `patch` counts a non-empty,
non-test-touching diff, which is a *necessary* condition, not a solve.

## 6. Known blockers on measurement quality

1. **Token and cost telemetry are broken on the `claude-code` backend.**
   Observed: `input_tokens: 1–3` on prompts of many thousands of tokens, and
   `cost: 0.0` on every call, across 792 historical API calls plus every run
   here. **Cost-per-instance and tokens-per-instance are therefore unusable on
   the default backend.** Wall-clock and call counts ARE reliable. Root-cause is
   task 14 — this is the same defect as the 0% cache-read reading, now confirmed
   to extend to the whole usage envelope.
2. **No turn/step cap.** `ryu-cli -x` runs the loop until the model stops. The
   only bound is the harness's wall-clock `--timeout`, which yields a
   `TimeoutExpired` kill rather than a graceful "step limit reached" result.
   Every published agent benchmark reports a step cap; Ryu cannot yet.
3. **No exit-code contract.** `-x` returns 0 regardless of outcome, so the
   runner infers success from patch presence rather than from the agent. H4
   (task 3) fixes this.
4. **`hints_text` is not used** (correct — it leaks solutions), but note some
   published numbers do use it. Compare like with like.

---

## 7. Cost and time planning

Measured on this machine, generation only:

| Slice | Instances | Est. wall (gen) | Notes |
|---|---:|---|---|
| smoke | 1–5 | 1–5 min | ~12–35s/instance observed on pytest |
| dev slice | 25 | ~20 min | one repo, keeps grading to one image |
| Verified (full) | 500 | 8–20 h | dominated by hard instances hitting timeout |

Grading adds ~1 min/instance on a warm image cache, more on first pull per repo.
**Recommendation: never run the full 500 until a 25-instance slice is stable.**
The full run's value is a headline number; the slice's value is a decision, and
only the second one is on the roadmap's critical path.

---

## 7a. Leaderboard submission

See **`bench/LEADERBOARD.md`**. Summary: SWE-bench Verified has been closed to
non-academic submissions since 2025-11-18 (requires an arXiv/technical report
*and* institutional affiliation), so Ryu cannot rank there today. Multimodal is
still open to everyone but tests what Ryu is worst at.

Any submission run must use `--ryu-arg=--no-network` to satisfy the
no-solution-browsing rule.

## 8. Honest positioning

Publishing a SWE-bench number is **not** the highest-value use of this
infrastructure, and `review.md` §6 H7 deliberately deprioritizes it. Ryu will
not beat Claude Code on SWE-bench, because on the same model the harness delta
is small compared to model choice, and Ryu's differentiators (context
engineering over long sessions, orchestration, zero-cost operation) are
**not what SWE-bench measures** — SWE-bench instances are short, single-repo,
single-shot tasks.

What this infrastructure is genuinely for:

1. **A regression guard on self-modification.** A 25-instance slice that must
   not degrade is worth more than a leaderboard entry.
2. **Settling roadmap questions with evidence** (§5) instead of argument.
3. **Honesty.** The first graded result was a failure that also caused a
   regression. That is more informative than any number we would have published.
