# Getting Ryu on the SWE-bench leaderboard

**Short answer: yes it's a real, well-defined process — but as of 2025-11-18 the
main leaderboard (Verified) is closed to projects like Ryu.** It now requires an
academic/research-lab affiliation *and* a peer-reviewed publication or arXiv
preprint. Ryu currently has neither.

There are still three legitimate paths. This document states the requirements
verbatim from the source, then evaluates each path honestly.

*Verified 2026-08-15 against `github.com/SWE-bench/experiments` @ HEAD
(`README.md`, `checklist.md`) and the live dataset splits.*

---

## 1. The blocker, quoted exactly

From `SWE-bench/experiments/README.md`:

> **[11/18/2025] SWE-bench Verified and Multilingual now only accepts
> submissions from academic teams and research institutions with open source
> methods and peer-reviewed publications.**
>
> * **Open Research Publication:** Submissions must include a link to an arXiv
>   preprint or technical report.
> * **Academic/Research Institution Affiliation:** At least one author must be
>   affiliated with an academic institution or established research lab (e.g.
>   universities, Google DeepMind, Meta FAIR, Microsoft Research, frontier labs)
>
> Would still be eligible: OpenHands, SWE-RL, FrogBoss, AutoCodeRover
> **No longer eligible: Augment Code, Solver AI, Honeycomb.sh**

**This gate is enforced, not decorative.** Every submission merged after the
policy date carries a paper and an institution:

| Submission | Affiliation | Report |
|---|---|---|
| `20251215_livesweagent_claude-opus-4-5` | UIUC | arXiv 2511.13646 |
| `20251205_sonar-foundation-agent` | SonarSource / AutoCodeRover | technical_report.pdf |
| `20251127_openhands_claude-opus-4-5` | OpenHands | published |

Ryu is, in the policy's own taxonomy, in the "no longer eligible" bucket
alongside Augment Code — a product/tool, not a research artifact. **Submitting
to Verified today would be closed with a link to the policy.**

---

## 2. Paths that are actually open

### Path A — SWE-bench Multimodal (open to everyone) ⭐ most viable

> "Anybody is still welcome to submit to the SWE-bench Multimodal leaderboard."

- **102 instances** (dev split verified loadable).
- Evaluation is **`sb-cli` only** — no local Docker/Podman grading.
- You do **not** submit `logs/`, `trajs/`, or predictions; just `metadata.yaml`
  + `README.md`.
- Still requires a technical report or blog post (see §3).

**Honest assessment:** this is the only leaderboard Ryu can enter today without
an institutional co-author. The catch is that Multimodal is JavaScript-heavy and
involves visual/UI tasks — **it is a poor fit for what Ryu is good at**, and a
weak score there is not evidence about Ryu's actual strengths. Worth doing only
if a leaderboard entry is itself the goal.

### Path B — SWE-bench Lite

The policy note names **Verified and Multilingual** specifically. `Lite`
(300 instances) appears in the same submission section but is *not* named in
the restriction. **[Unverified]** — the omission may be an oversight rather than
an intentional carve-out, and the most recent Lite submissions predate the
policy (latest: 2025-09-11). **Ask before investing**: open an issue on
`SWE-bench/experiments` and confirm Lite eligibility for a non-academic
open-source harness. Cost of asking: ~10 minutes. Cost of not asking: a full
300-instance run that gets closed on arrival.

### Path C — Publish the report, become eligible

The policy is not "no independent projects" — it is "no projects without
research output." A credible technical report + an arXiv preprint with one
academic co-author would make Ryu eligible for Verified.

**This is more tractable than it sounds, because Ryu has a genuinely novel
claim to publish** — and it is *not* "our agent scores X%":

> Cache-aware contiguous-prefix eviction (`context.py:396-471`) and
> effort-scoped file pinning, measured against naive eviction over long
> sessions on cost, cache-hit rate, and task success.

No competitor does contiguous-prefix eviction. That is a real, publishable
systems result, and `harness_ab.py` is already built to measure it. A paper
about *context management* that happens to include SWE-bench numbers is a much
stronger contribution than a leaderboard entry — and it satisfies the policy.

---

## 3. Requirements that apply to *every* path

Even on an open leaderboard, these are hard gates.

### A technical report is mandatory

> "For every submission **we expect a technical report or blog post describing
> your system**. […] if you do not provide a technical report, or the report is
> not of sufficient quality, we will not accept your submission."

Cited exemplars: the W&B o1 agent report, Anthropic's SWE-bench engineering
post, NVIDIA CORTEXA.

### The integrity checklist

- [ ] **pass@1** — one prediction per instance, no retries.
- [ ] **No test knowledge** — must not read `PASS_TO_PASS` / `FAIL_TO_PASS`.
- [ ] **No `hints_text`.**
- [ ] **No web-browsing to the solution** (or documented mitigations).

**Ryu's status on each, assessed against `bench/swebench_run.py`:**

| Requirement | Status | Evidence |
|---|---|---|
| pass@1 | ✅ compliant | one `run_instance` per id; `--repeats` exists only in `harness_ab.py`, which is a *research* tool and must never feed a submission |
| No test knowledge | ✅ compliant | prompt is built from `problem_statement` only; `test_patch` is used *solely* to revert agent edits to grading files |
| No `hints_text` | ✅ compliant | never read; already noted in `bench/README.md` §6 |
| No solution browsing | ✅ **fixed in v288** | `--no-network` (implies `--sandbox jail`) wraps bash in `bwrap --unshare-net`. **Verified by effect, not just mechanism:** `curl https://github.com` returns `200` unsandboxed and exit 6 / `CURLE_COULDNT_RESOLVE_HOST` under the flag. |

The web-browsing item was the one most likely to sink a submission, since
`bash` otherwise has unrestricted egress and could `curl` the upstream fix. Any
submission run must use:

```bash
python bench/swebench_run.py --limit 500 --ryu-arg=--no-network
```

and the README must state it. Trajectory spot-checks are still expected on top
of the technical control.

### Required artifacts (Lite/Verified/Multilingual)

```
evaluation/<split>/<YYYYMMDD>_<model>/
├── all_preds.jsonl     ← bench/results/<run>/predictions.jsonl (rename)
├── metadata.yaml       ← see checklist.md
├── README.md           ← get_results output + report link + authors
├── logs/<instance_id>/ ← patch.diff, report.json, test_output.txt
└── trajs/*.traj        ← reasoning traces, one per instance
```

`logs/` is produced automatically by `run_evaluation` — we already generate it
(`logs/run_evaluation/<run_id>/`).

**`trajs/` is the one thing Ryu cannot currently emit.** We record JSONL traces
and an audit log, but not per-instance reasoning traces in the expected shape.
That is a concrete, bounded piece of work.

---

## 4. What it would actually cost

| Step | Effort | Blocker? |
|---|---|---|
| Full 500-instance Verified run | 8–20h wall, mostly unattended | no |
| Grading all 500 | ~1 min/instance warm, +image pulls | no |
| Network-isolated runs (`--no-network`) | ✅ done (v288) | no |
| `trajs/` emitter | **new work** — task 19 | yes, for submission |
| Technical report | days–weeks | **yes** |
| Academic co-author (Verified only) | relationship-dependent | **yes** |

---

## 5. Recommendation

**Do not chase a leaderboard ranking right now.** Three reasons, in order of
weight:

1. **The main leaderboard is closed to us**, and the open one (Multimodal) tests
   the things Ryu is worst at. A bad Multimodal score is worse than no score.
2. **SWE-bench does not measure Ryu's differentiators.** Instances are short,
   single-repo, single-shot. Ryu's claims — long-session context engineering,
   orchestration, zero-marginal-cost operation — are invisible on this
   benchmark. Optimizing for it would actively distort the roadmap
   (`review.md` §6 already deprioritizes this as H7).
3. **The number would not be ours alone.** As the v285→v286 result showed
   (sonnet failed the same instance opus passed), SWE-bench scores
   `model + harness` jointly. A good score would mostly be Opus.

**Do this instead, in order:**

1. **Run a 25-instance slice as a regression guard.** Highest value per hour of
   anything in this document. Catches self-modification regressions.
2. **Use `harness_ab.py` to settle H1/H2** with the model pinned. This is
   evidence that a leaderboard number cannot give you.
3. **If a public number is wanted, write the context-engineering report first.**
   It is the genuinely novel contribution, it satisfies the publication
   requirement on its own merits, and it opens Path C rather than settling for
   Path A.
4. **Ask about Lite eligibility** — 10 minutes, removes an [Unverified].

The honest framing: *ranking on SWE-bench is a marketing outcome; the A/B
harness is an engineering one.* Ryu currently needs the second more.
